"""WebSocket voice gateway bridging physical ESP32-S3 hardware and phone voice clients into nanobot."""

from __future__ import annotations

import asyncio
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import wave
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable

import websockets
from loguru import logger
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.jarvis.desktop_profile import DesktopProfile
from nanobot.jarvis.fast_router import classify_intent_category, match_fast_path
from nanobot.security.permission_gate import PermissionGate
from nanobot.webui.websocket_logging import websockets_server_logger

TranscriptionsFn = Callable[[Path], Awaitable[str]]
SynthesizerFn = Callable[[str], Awaitable[bytes | None]]

_STT_LOCK = threading.Lock()

_WHISPER_HALLUCINATION_RE = re.compile(
    r"^(?:"
    r"thank\s+you(?:\s+(?:very\s+much|so\s+much|all|everyone))?(?:\s+for\s+watching)?|"
    r"thanks(?:\s+for\s+watching|\s+so\s+much|\s+a\s+lot)?|"
    r"please\s+(?:like\s+and\s+)?subscribe|"
    r"see\s+you\s+(?:next\s+time|soon|later)|"
    r"bye(?:-bye)?|goodbye|"
    r"you|oh|hm+|uh+|um+|"
    r"\[(?:blank_audio|silence|music|applause|laughter|inaudible|noise)\]|"
    r"\((?:music|silence|applause|laughter|inaudible|sighs?)\)|"
    r"subtitles\s+by\b.*|amara\.org.*"
    r")[\s.!?,…]*$",
    re.IGNORECASE,
)


def _filter_whisper_hallucination(text: str) -> str:
    clean = (text or "").strip()
    if not clean or _WHISPER_HALLUCINATION_RE.match(clean):
        return ""
    return clean


@dataclass
class ESP32BridgeConfig:
    host: str = "0.0.0.0"
    port: int = 8766
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2
    max_buffer_bytes: int = 16000 * 2 * 25  # 25s max audio buffer per utterance
    ws_ping_interval: float | None = 30.0
    ws_ping_timeout: float | None = 60.0
    ws_close_timeout: float = 5.0


def pcm16_duration_ms(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> float:
    """Calculate exact duration in milliseconds for raw PCM audio frames."""
    bytes_per_sec = max(1, sample_rate * channels * sample_width)
    return round((len(pcm_bytes) / bytes_per_sec) * 1000.0, 2)


def trim_leading_silence(pcm_bytes: bytes, *, threshold: int = 300, frame_samples: int = 160) -> bytes:
    """Drop leading quiet 16-bit PCM frames below peak amplitude threshold."""
    if not pcm_bytes or len(pcm_bytes) < 2:
        return pcm_bytes
    import array

    samples = array.array("h")
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples.frombytes(pcm_bytes[:usable])
    step = max(1, frame_samples)
    for idx in range(0, len(samples), step):
        chunk = samples[idx : idx + step]
        if chunk and max(abs(s) for s in chunk) >= threshold:
            return pcm_bytes[idx * 2 :]
    return b""


def pcm16_to_wav_bytes(pcm_bytes: bytes, *, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


async def default_local_tts(text: str) -> bytes | None:
    """Synthesize lightweight 16kHz mono PCM WAV reply on macOS or Windows when available."""
    clean = (text or "").strip()[:500]
    if not clean:
        return None

    sys_name = platform.system()
    if sys_name == "Windows":
        def _win_synth() -> bytes | None:
            with tempfile.TemporaryDirectory(prefix="jarvis_esp32_tts_") as td:
                wav = Path(td) / "reply.wav"
                ps = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); "
                    "$s.SetOutputToWaveFile($env:NANOBOT_TTS_WAV, $fmt); "
                    "$s.Speak($env:NANOBOT_TTS_TEXT); "
                    "$s.Dispose()"
                )
                env = os.environ.copy()
                env["NANOBOT_TTS_WAV"] = str(wav)
                env["NANOBOT_TTS_TEXT"] = clean
                subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, check=False, timeout=20, env=env)
                return wav.read_bytes() if wav.exists() and wav.stat().st_size > 44 else None

        return await asyncio.to_thread(_win_synth)

    say_bin = shutil.which("say") or "/usr/bin/say"
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    if not (Path(say_bin).exists() and Path(ffmpeg_bin).exists()):
        return None

    def _synth() -> bytes | None:
        with tempfile.TemporaryDirectory(prefix="jarvis_esp32_tts_") as td:
            root = Path(td)
            aiff = root / "reply.aiff"
            wav = root / "reply.wav"
            subprocess.run([say_bin, "-v", "Aman", "-r", "178", "-o", str(aiff), clean], capture_output=True, check=False, timeout=20)
            if not aiff.exists():
                return None
            subprocess.run(
                [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-f", "wav", str(wav)],
                capture_output=True,
                check=False,
                timeout=20,
            )
            return wav.read_bytes() if wav.exists() else None

    return await asyncio.to_thread(_synth)


async def default_local_stt(wav_path: Path) -> str:
    """Offline STT hook using JARVIS_STT_CMD, whisper-cli, or openai-whisper if installed."""
    custom_cmd = os.getenv("JARVIS_STT_CMD", "").strip()
    if custom_cmd:
        def _run_custom() -> str:
            parts = [*shlex.split(custom_cmd), str(wav_path)]
            with _STT_LOCK:
                try:
                    proc = subprocess.run(parts, capture_output=True, text=True, check=False, timeout=30)
                except (subprocess.TimeoutExpired, OSError):
                    return ""
            return proc.stdout.strip() if proc.returncode == 0 else ""

        return await asyncio.to_thread(_run_custom)

    whisper_cli = shutil.which("whisper-cli")
    model_path = os.getenv("JARVIS_WHISPER_MODEL", "").strip()
    if not model_path:
        for candidate in (
            Path("workspace/models/ggml-base.bin"),
            Path("workspace/models/ggml-small.bin"),
            Path("workspace/models/ggml-tiny.en.bin"),
            Path.home() / ".nanobot" / "models" / "ggml-base.bin",
        ):
            if candidate.is_file():
                model_path = str(candidate.resolve())
                break
    if whisper_cli and model_path and Path(model_path).is_file():
        whisper_prompt = os.getenv(
            "JARVIS_WHISPER_PROMPT",
            "Hey Jane, Syncy, Comet history, YouTube history, browser history, Safari, Chrome, WhatsApp, Gmail, Peekaboo, open, close, scroll, search, summarize, kholo, bhejo.",
        ).strip()

        def _run_cpp() -> str:
            with _STT_LOCK:
                try:
                    proc = subprocess.run(
                        [
                            whisper_cli,
                            "-m",
                            model_path,
                            "-f",
                            str(wav_path),
                            "--no-timestamps",
                            "-np",
                            "-sns",
                            "-nf",
                            "-nth",
                            "0.62",
                            "--prompt",
                            whisper_prompt,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=30,
                    )
                except (subprocess.TimeoutExpired, OSError):
                    return ""
            if proc.returncode != 0:
                return ""
            return _filter_whisper_hallucination(proc.stdout.strip())

        return await asyncio.to_thread(_run_cpp)

    return ""


class ESP32VoiceBridge:
    """Unified WebSocket bridge supporting JSON voice control frames and raw 16kHz PCM audio."""

    def __init__(
        self,
        bus: MessageBus,
        *,
        permission_gate: PermissionGate | None = None,
        transcribe_fn: TranscriptionsFn | None = None,
        tts_fn: SynthesizerFn | None = None,
        config: ESP32BridgeConfig | None = None,
        profile: DesktopProfile | None = None,
    ) -> None:
        self.bus = bus
        self.permission_gate = permission_gate
        self.transcribe_fn = transcribe_fn
        self.tts_fn = tts_fn or default_local_tts
        self.config = config or ESP32BridgeConfig()
        if profile is not None:
            self.profile = profile
        elif permission_gate is not None:
            self.profile = DesktopProfile.load(permission_gate.db_path.parent)
        else:
            self.profile = DesktopProfile()
        self._buffers: dict[str, bytearray] = defaultdict(bytearray)
        self._devices: dict[str, ServerConnection] = {}
        self._server: Server | None = None

    async def _http_health(self, _conn: ServerConnection, request: Any) -> Response | None:
        if getattr(request, "path", None) == "/health":
            body = json.dumps({"status": "ok", **self.bridge_health()}).encode("utf-8")
            return Response(200, "OK", Headers({"Content-Type": "application/json", "Content-Length": str(len(body))}), body)
        return None

    async def start(self) -> None:
        if self._server is not None:
            return
        self._server = await serve(
            self._handle_client,
            self.config.host,
            self.config.port,
            ping_interval=self.config.ws_ping_interval,
            ping_timeout=self.config.ws_ping_timeout,
            close_timeout=self.config.ws_close_timeout,
            process_request=self._http_health,
            logger=websockets_server_logger(),
        )
        logger.info("ESP32 Voice Bridge listening on ws://{}:{}", self.config.host, self.config.port)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self._devices.clear()
        self._buffers.clear()

    def connected_device_ids(self) -> list[str]:
        """Return currently connected WebSocket satellite device identifiers."""
        return sorted(self._devices.keys())

    def pending_buffer_bytes(self) -> int:
        """Return total buffered audio bytes across connected devices."""
        return sum(len(buf) for buf in self._buffers.values())

    def bridge_health(self) -> dict[str, Any]:
        """Return structured runtime health metrics for monitoring."""
        return {
            "listening": self._server is not None,
            "connected_devices": len(self._devices),
            "buffered_bytes": self.pending_buffer_bytes(),
            "sample_rate": self.config.sample_rate,
            "channels": self.config.channels,
        }

    async def send_reply(self, device_id: str, text: str, *, ticket_id: str | None = None) -> bool:
        ws = self._devices.get(device_id)
        if ws is None:
            return False
        wav_bytes = await self.tts_fn(text)
        payload: dict[str, Any] = {"type": "tts", "state": "sentence_start", "text": text}
        if ticket_id:
            payload["ticket_id"] = ticket_id
        try:
            await asyncio.wait_for(ws.send(json.dumps(payload, ensure_ascii=False)), timeout=10.0)
            if wav_bytes:
                # Strip 44-byte WAV header for raw PCM DAC playback on lightweight ESP32 clients
                raw_pcm = wav_bytes[44:] if wav_bytes[:4] == b"RIFF" and len(wav_bytes) > 44 else wav_bytes
                await asyncio.wait_for(ws.send(raw_pcm), timeout=15.0)
        except (websockets.ConnectionClosed, asyncio.TimeoutError, OSError):
            return False
        return True

    async def _handle_client(self, ws: ServerConnection) -> None:
        device_id = f"esp32_{id(ws)}"
        self._devices[device_id] = ws
        try:
            async for raw in ws:
                # Re-sync local device_id if a prior 'hello' frame re-keyed self._devices
                for registered_id, registered_ws in list(self._devices.items()):
                    if registered_ws is ws:
                        device_id = registered_id
                        break
                if isinstance(raw, (bytes, bytearray)):
                    buf = self._buffers[device_id]
                    if len(buf) + len(raw) <= self.config.max_buffer_bytes:
                        buf.extend(raw)
                    continue

                if not isinstance(raw, str):
                    continue
                reply = await self.handle_text_frame(device_id, raw)
                if reply is not None:
                    await ws.send(json.dumps(reply, ensure_ascii=False))
        except websockets.ConnectionClosed:
            pass
        finally:
            for registered_id in [k for k, v in list(self._devices.items()) if v is ws]:
                self._devices.pop(registered_id, None)
                self._buffers.pop(registered_id, None)

    async def handle_text_frame(self, device_id: str, raw_text: str) -> dict[str, Any] | None:
        text = raw_text.strip()
        if not text or text == "ping":
            return {"type": "pong"}

        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            # Plain text fallback (e.g., phone web client testing raw utterances)
            await self._publish_transcript(device_id, text)
            return {"type": "accepted", "text": text}

        if not isinstance(msg, dict):
            return {"type": "error", "error": "JSON payload must be an object"}

        msg_type = str(msg.get("type") or "").lower()
        if msg_type == "hello":
            declared_id = str(msg.get("device_id") or device_id).strip() or device_id
            if declared_id != device_id:
                if device_id in self._devices:
                    self._devices[declared_id] = self._devices.pop(device_id)
                if device_id in self._buffers:
                    self._buffers[declared_id] = self._buffers.pop(device_id)
            return {
                "type": "hello",
                "transport": "websocket",
                "session_id": declared_id,
                "audio_params": {
                    "format": "pcm",
                    "sample_rate": self.config.sample_rate,
                    "channels": self.config.channels,
                    "frame_duration": 60,
                },
            }

        if msg_type == "listen":
            state = str(msg.get("state") or "").lower()
            if state == "start":
                self._buffers[device_id].clear()
                return {"type": "listen_ack", "state": "recording"}
            if state == "stop":
                publish = not bool(msg.get("transcribe_only", False))
                transcript = await self._flush_audio_buffer(device_id, publish=publish)
                return {"type": "stt", "text": transcript}
            if state == "cancel":
                self._buffers.pop(device_id, None)
                return {"type": "listen_ack", "state": "cancelled"}

        if msg_type == "status":
            pending_count = len(self.permission_gate.list_pending()) if self.permission_gate is not None else 0
            return {
                **self.bridge_health(),
                "type": "status",
                "buffered_bytes": len(self._buffers.get(device_id, b"")),
                "pending_tickets": pending_count,
            }

        if msg_type == "list_tickets":
            pending = self.permission_gate.list_pending() if self.permission_gate is not None else []
            return {"type": "tickets", "count": len(pending), "pending": pending}

        if msg_type == "text_command":
            cmd_text = str(msg.get("text") or "").strip()
            if cmd_text:
                fast = await self._publish_transcript(device_id, cmd_text)
                return {"type": "accepted", "text": cmd_text, "fast_path": fast}

        if msg_type == "confirm_ticket" and self.permission_gate is not None:
            ticket_id = str(msg.get("ticket_id") or "").strip()
            approved = bool(msg.get("approved", True))
            resolved = self.permission_gate.resolve_ticket(
                ticket_id,
                verifier_source="esp32_button",
                approved=approved,
            )
            return {"type": "confirm_ack", "ticket_id": ticket_id, "resolved": resolved, "approved": approved}

        return {"type": "ignored", "received_type": msg_type}

    async def _flush_audio_buffer(self, device_id: str, *, publish: bool = True) -> str:
        pcm = bytes(self._buffers.pop(device_id, b""))
        if not pcm or self.transcribe_fn is None:
            return ""
        pcm = trim_leading_silence(pcm, threshold=1)
        dur_ms = pcm16_duration_ms(
            pcm,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            sample_width=self.config.sample_width,
        )
        if dur_ms < 80.0:
            return ""
        wav_bytes = pcm16_to_wav_bytes(
            pcm,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
            sample_width=self.config.sample_width,
        )
        with tempfile.TemporaryDirectory(prefix="jarvis_esp32_stt_") as td:
            wav_path = Path(td) / "utterance.wav"
            wav_path.write_bytes(wav_bytes)
            transcript = _filter_whisper_hallucination(await self.transcribe_fn(wav_path))
        if transcript and publish:
            await self._publish_transcript(device_id, transcript)
        return transcript

    async def _publish_transcript(self, device_id: str, transcript: str) -> str | None:
        fast = match_fast_path(transcript, profile=self.profile)
        meta: dict[str, Any] = {
            "voice_device_id": device_id,
            "is_voice_command": True,
            "intent_category": classify_intent_category(transcript),
        }
        if fast is not None:
            meta["fast_path"] = {"tool": fast.tool_name, "args": fast.args, "rule": fast.matched_rule}

        await self.bus.publish_inbound(
            InboundMessage(
                channel="websocket",
                sender_id=device_id,
                chat_id=f"esp32:{device_id}",
                content=transcript,
                metadata=meta,
                input_role="user",
            )
        )
        return fast.matched_rule if fast is not None else None
