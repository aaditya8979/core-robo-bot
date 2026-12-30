"""Local Mac/Windows microphone capture and speaker playback bridge client for JarvisCore."""

from __future__ import annotations

import array
import asyncio
import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import websockets

from nanobot.jarvis.esp32_bridge import _filter_whisper_hallucination, pcm16_to_wav_bytes
from nanobot.jarvis.jane_hud import parse_wake_utterance

_CHUNK_BYTES = 16000 * 2 // 10  # 100ms of 16kHz 16-bit mono PCM (3200 bytes)


def check_macos_tcc_readiness() -> dict[str, Any]:
    """Read-only macOS TCC / CLI readiness diagnostics (zero modal prompts triggered)."""
    info: dict[str, Any] = {
        "platform": platform.system(),
        "host_app": os.getenv("TERM_PROGRAM") or "Terminal",
        "ffmpeg": shutil.which("ffmpeg") or ("/opt/homebrew/bin/ffmpeg" if Path("/opt/homebrew/bin/ffmpeg").exists() else ""),
        "whisper_cli": shutil.which("whisper-cli") or "",
        "accessibility": None,
        "screen_recording": None,
        "microphone": "unknown",
    }
    if platform.system() != "Darwin":
        return info
    try:
        app_svc = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        app_svc.AXIsProcessTrusted.restype = ctypes.c_bool
        info["accessibility"] = bool(app_svc.AXIsProcessTrusted())
    except Exception:
        pass
    try:
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        info["screen_recording"] = bool(cg.CGPreflightScreenCaptureAccess())
    except Exception:
        pass
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        avf = ctypes.CDLL("/System/Library/Frameworks/AVFoundation.framework/AVFoundation")
        _ = avf
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.sel_registerName.restype = ctypes.c_void_p
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
        cls = objc.objc_getClass(b"AVCaptureDevice")
        sel = objc.sel_registerName(b"authorizationStatusForMediaType:")
        soun_cf = cf.CFStringCreateWithCString(None, b"soun", 0x08000100)
        msg_send = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        status_code = int(msg_send(cls, sel, soun_cf))
        info["microphone"] = {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}.get(
            status_code, str(status_code)
        )
    except Exception:
        pass
    return info


def format_terminal_hud(state: str, detail: str = "") -> str:
    """Render a high-contrast visible Terminal HUD status badge for Jane."""
    badges = {
        "standby": "\033[96m● STANDBY [Say 'Hey Jane']\033[0m",
        "awake": "\033[92m● LISTENING [Jane Awake]\033[0m",
        "transcribing": "\033[94m● TRANSCRIBING [Whisper]\033[0m",
        "thinking": "\033[93m● THINKING [Jane Brain]\033[0m",
        "speaking": "\033[95m● SPEAKING [Mac Audio]\033[0m",
    }
    tag = badges.get(state, f"● {state.upper()}")
    return f"[JANE HUD] {tag}" + (f" — {detail}" if detail else "")


def pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute root-mean-square amplitude of raw 16-bit signed little-endian PCM frames."""
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def mic_capture_command(mic_device: str = ":0", *, sample_rate: int = 16000) -> list[str]:
    """Return cross-platform ffmpeg command streaming 16kHz mono s16le PCM to stdout."""
    ffmpeg_bin = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    sys_name = platform.system()
    if sys_name == "Darwin":
        return [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "avfoundation",
            "-i",
            mic_device,
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    if sys_name == "Windows":
        target = mic_device if mic_device.startswith("audio=") else f"audio={mic_device}"
        return [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "dshow",
            "-i",
            target,
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-f",
            "s16le",
            "pipe:1",
        ]
    return [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "alsa",
        "-i",
        mic_device if mic_device != ":0" else "default",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]


async def play_pcm16_speaker(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bool:
    """Play raw PCM16 reply audio through the local computer speaker."""
    if not pcm_bytes:
        return False
    wav_bytes = pcm16_to_wav_bytes(
        pcm_bytes,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
    )

    def _play_sync() -> bool:
        with tempfile.TemporaryDirectory(prefix="jarvis_spk_") as td:
            wav_path = Path(td) / "reply.wav"
            wav_path.write_bytes(wav_bytes)
            sys_name = platform.system()
            if sys_name == "Darwin":
                afplay = shutil.which("afplay") or "/usr/bin/afplay"
                if Path(afplay).exists():
                    proc = subprocess.run([afplay, str(wav_path)], capture_output=True, check=False, timeout=45)
                    return proc.returncode == 0
            elif sys_name == "Windows":
                ps = f"(New-Object Media.SoundPlayer '{wav_path}').PlaySync()"
                proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, check=False, timeout=45)
                return proc.returncode == 0
            aplay = shutil.which("aplay") or shutil.which("paplay")
            if aplay:
                proc = subprocess.run([aplay, str(wav_path)], capture_output=True, check=False, timeout=45)
                return proc.returncode == 0
        return False

    return await asyncio.to_thread(_play_sync)


async def _record_push_to_talk(mic_device: str) -> bytes:
    """Record 16kHz PCM until user hits Enter; return raw bytes (empty on mic permission failure)."""
    cmd = mic_capture_command(mic_device)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    chunks: list[bytes] = []
    stop_evt = asyncio.Event()

    async def _read_pcm() -> None:
        assert proc.stdout is not None
        while not stop_evt.is_set():
            data = await proc.stdout.read(_CHUNK_BYTES)
            if not data:
                break
            chunks.append(data)

    async def _wait_enter() -> None:
        await asyncio.to_thread(sys.stdin.readline)
        stop_evt.set()

    reader = asyncio.create_task(_read_pcm())
    waiter = asyncio.create_task(_wait_enter())
    done, pending = await asyncio.wait({reader, waiter}, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    if proc.returncode is None:
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            proc.kill()
    if not chunks and proc.stderr is not None:
        err = (await proc.stderr.read()).decode("utf-8", errors="ignore").strip()
        if err:
            print(f"[mic] {err}", flush=True)
    return b"".join(chunks)


async def _record_vad_utterance(
    mic_device: str,
    *,
    rms_threshold: float = 400.0,
    silence_ms: int = 1650,
    max_ms: int = 16000,
) -> bytes:
    """Listen hands-free via Mac microphone until speech onset + trailing silence."""
    cmd = mic_capture_command(mic_device)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None
    utterance: list[bytes] = []
    ring_pre: list[bytes] = []
    speaking = False
    speech_chunks = 0
    silent_chunks = 0
    silence_limit = max(2, silence_ms // 100)
    max_chunks = max(10, max_ms // 100)

    try:
        while len(utterance) < max_chunks:
            chunk = await proc.stdout.read(_CHUNK_BYTES)
            if not chunk:
                break
            level = pcm16_rms(chunk)
            if not speaking:
                ring_pre.append(chunk)
                if len(ring_pre) > 4:
                    ring_pre.pop(0)
                if level >= rms_threshold:
                    speaking = True
                    speech_chunks = 1
                    utterance.extend(ring_pre)
                    silent_chunks = 0
            else:
                utterance.append(chunk)
                if level < rms_threshold * 0.7:
                    silent_chunks += 1
                    if silent_chunks >= silence_limit:
                        break
                else:
                    speech_chunks += 1
                    silent_chunks = 0
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()

    if not speaking and proc.stderr is not None:
        err = (await proc.stderr.read()).decode("utf-8", errors="ignore").strip()
        if err:
            raise RuntimeError(err)
    if speech_chunks < 2:
        return b""
    if silent_chunks > 2:
        utterance = utterance[: len(utterance) - (silent_chunks - 2)]
    return b"".join(utterance)


async def _recv_json(ws: Any, *, timeout: float = 10.0) -> dict[str, Any]:
    """Receive next JSON text frame within timeout, skipping stray binary PCM frames."""
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise asyncio.TimeoutError("Timed out waiting for WebSocket JSON frame")
        pkt = await asyncio.wait_for(ws.recv(), timeout=remaining)
        if isinstance(pkt, bytes):
            continue
        return json.loads(pkt)


async def _await_tts_and_speak(ws: Any, *, total_timeout: float = 120.0) -> str | None:
    """Wait for JarvisCore TTS text + PCM payload, speak via Mac speaker, and return any ticket_id."""
    deadline = asyncio.get_running_loop().time() + total_timeout
    while True:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            print("[JANE] Timed out waiting for JarvisCore reply.", flush=True)
            return None
        try:
            pkt = await asyncio.wait_for(ws.recv(), timeout=remaining)
        except asyncio.TimeoutError:
            print("[JANE] Timed out waiting for JarvisCore reply.", flush=True)
            return None
        if isinstance(pkt, bytes):
            print(format_terminal_hud("speaking"), flush=True)
            await play_pcm16_speaker(pkt)
            return None
        obj = json.loads(pkt)
        msg_type = obj.get("type")
        if msg_type == "tts":
            text = str(obj.get("text") or "").strip()
            ticket_id = str(obj.get("ticket_id")) if obj.get("ticket_id") else None
            print(format_terminal_hud("speaking", text), flush=True)
            try:
                nxt = await asyncio.wait_for(ws.recv(), timeout=15.0)
                if isinstance(nxt, bytes):
                    await play_pcm16_speaker(nxt)
            except asyncio.TimeoutError:
                pass
            return ticket_id


async def _handle_ticket_prompt(ws: Any, ticket_id: str | None) -> None:
    """Offer instant inline Terminal approval/rejection for Tier-2 system actions."""
    while ticket_id:
        try:
            ans = (await asyncio.to_thread(input, f"[JANE] Approve system action (ticket {ticket_id})? [y/N]: ")).strip().lower()
        except EOFError:
            ans = ""
        approved = ans in {"y", "yes", "haan", "ok", "approve"}
        await asyncio.wait_for(
            ws.send(json.dumps({"type": "confirm_ticket", "ticket_id": ticket_id, "approved": approved})),
            timeout=5.0,
        )
        _ = await _recv_json(ws, timeout=10.0)
        if approved:
            print(format_terminal_hud("thinking", f"Executing approved ticket {ticket_id}"), flush=True)
            await asyncio.wait_for(
                ws.send(json.dumps({"type": "text_command", "text": f"Approved ticket {ticket_id}, execute now."})),
                timeout=5.0,
            )
            _ = await _recv_json(ws, timeout=10.0)
            ticket_id = await _await_tts_and_speak(ws)
        else:
            print(f"[JANE] Ticket {ticket_id} rejected.", flush=True)
            ticket_id = None


async def run_local_voice_client(
    *,
    ws_url: str = "ws://127.0.0.1:8766",
    mic_device: str = ":0",
    hands_free: bool = False,
    wake_word: str | None = "jane",
    device_id: str = "mac_local_audio",
) -> None:
    """Interactive Terminal Voice HUD + Mac Microphone/Speaker client connected to JarvisCore."""
    awake = False
    async with websockets.connect(
        ws_url,
        open_timeout=10,
        close_timeout=3,
        ping_interval=30,
        ping_timeout=60,
    ) as ws:
        await asyncio.wait_for(ws.send(json.dumps({"type": "hello", "device_id": device_id})), timeout=5.0)
        hello = await _recv_json(ws, timeout=10.0)
        print(
            f"\n=== JANE TERMINAL ACTIVATED ({hello.get('session_id')} | OpenClaw + Gemini) ===\n"
            f"Bridge: {ws_url} | Mode: {'Hands-Free VAD' if hands_free else 'Push-to-Talk + Typed'} | "
            f"Wake Word: {wake_word or 'off'}\n"
            "======================================================================",
            flush=True,
        )

        async def _dispatch_command(cmd_text: str) -> None:
            print(format_terminal_hud("thinking", cmd_text), flush=True)
            await asyncio.wait_for(ws.send(json.dumps({"type": "text_command", "text": cmd_text})), timeout=5.0)
            _ = await _recv_json(ws, timeout=10.0)
            tid = await _await_tts_and_speak(ws)
            await _handle_ticket_prompt(ws, tid)

        while True:
            if hands_free:
                print(format_terminal_hud("awake" if awake else "standby"), flush=True)
                try:
                    pcm = await _record_vad_utterance(mic_device)
                except RuntimeError as exc:
                    print(
                        f"\n[mic] {exc}\n"
                        "Allow Microphone in System Settings -> Privacy & Security -> Microphone for your Terminal app, "
                        "or run without --hands-free to type/talk interactively.",
                        flush=True,
                    )
                    return
                if not pcm:
                    continue
                if pcm16_rms(pcm) < 5.0:
                    print("[mic] Zero-RMS silent audio detected (check mic mute or macOS Microphone permission).", flush=True)
                    continue
                print(format_terminal_hud("transcribing"), flush=True)
                await asyncio.wait_for(ws.send(json.dumps({"type": "listen", "state": "start"})), timeout=5.0)
                _ = await _recv_json(ws, timeout=10.0)
                for offset in range(0, len(pcm), 8192):
                    await asyncio.wait_for(ws.send(pcm[offset : offset + 8192]), timeout=5.0)
                await asyncio.wait_for(
                    ws.send(json.dumps({"type": "listen", "state": "stop", "transcribe_only": bool(wake_word)})),
                    timeout=5.0,
                )
                stt_resp = await _recv_json(ws, timeout=45.0)
                transcript = _filter_whisper_hallucination(str(stt_resp.get("text") or ""))
                if not transcript:
                    continue
                print(f"You (mic): {transcript}", flush=True)
                if wake_word:
                    parsed = parse_wake_utterance(transcript, awake=awake)
                    awake = bool(parsed["keep_awake"])
                    if parsed["woke"] and not parsed["command"]:
                        print(format_terminal_hud("awake", "Yes, listening."), flush=True)
                        continue
                    if parsed["command"]:
                        await _dispatch_command(parsed["command"])
                else:
                    tid = await _await_tts_and_speak(ws)
                    await _handle_ticket_prompt(ws, tid)
                continue

            print(format_terminal_hud("awake" if awake else "standby"), flush=True)
            try:
                line = await asyncio.to_thread(input, "Press [Enter] to speak, or type command ('quit' to exit): ")
            except EOFError:
                return
            text = line.strip()
            if text.lower() in {"quit", "exit", "/quit"}:
                return
            if text:
                if wake_word:
                    parsed = parse_wake_utterance(text, awake=True)
                    cmd = parsed["command"] or text
                    awake = bool(parsed["keep_awake"])
                    if parsed["woke"] and not parsed["command"]:
                        print(format_terminal_hud("awake", "Yes, listening."), flush=True)
                        continue
                    await _dispatch_command(cmd)
                else:
                    await _dispatch_command(text)
                continue

            print(format_terminal_hud("awake", "Recording... press Enter to send"), flush=True)
            pcm = await _record_push_to_talk(mic_device)
            if len(pcm) < 3200:
                print(
                    "[mic] No microphone audio captured. Allow Microphone access for Terminal in "
                    "System Settings -> Privacy & Security -> Microphone, or type your command above.",
                    flush=True,
                )
                continue
            if pcm16_rms(pcm) < 5.0:
                print("[mic] Zero-RMS silent audio captured (check mic mute or macOS Microphone permission).", flush=True)
                continue
            print(format_terminal_hud("transcribing"), flush=True)
            await asyncio.wait_for(ws.send(json.dumps({"type": "listen", "state": "start"})), timeout=5.0)
            _ = await _recv_json(ws, timeout=10.0)
            for offset in range(0, len(pcm), 8192):
                await asyncio.wait_for(ws.send(pcm[offset : offset + 8192]), timeout=5.0)
            await asyncio.wait_for(
                ws.send(json.dumps({"type": "listen", "state": "stop", "transcribe_only": bool(wake_word)})),
                timeout=5.0,
            )
            stt_resp = await _recv_json(ws, timeout=45.0)
            transcript = _filter_whisper_hallucination(str(stt_resp.get("text") or ""))
            if not transcript:
                print("[whisper] Could not transcribe speech.", flush=True)
                continue
            print(f"You (mic): {transcript}", flush=True)
            if wake_word:
                parsed = parse_wake_utterance(transcript, awake=True)
                cmd = parsed["command"] or transcript
                awake = bool(parsed["keep_awake"])
                if parsed["woke"] and not parsed["command"]:
                    print(format_terminal_hud("awake", "Yes, listening."), flush=True)
                    continue
                await _dispatch_command(cmd)
            else:
                tid = await _await_tts_and_speak(ws)
                await _handle_ticket_prompt(ws, tid)
