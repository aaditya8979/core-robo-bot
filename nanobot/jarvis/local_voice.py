"""Local Mac/Windows microphone capture and speaker playback bridge client for JarvisCore."""

from __future__ import annotations

import array
import asyncio
import json
import math
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import websockets

from nanobot.jarvis.esp32_bridge import pcm16_to_wav_bytes
from nanobot.jarvis.jane_hud import parse_wake_utterance

_CHUNK_BYTES = 16000 * 2 // 10  # 100ms of 16kHz 16-bit mono PCM (3200 bytes)


def format_terminal_hud(state: str, detail: str = "") -> str:
    """Render a high-contrast visible Terminal HUD status badge for Jane."""
    badges = {
        "standby": "\033[96m● STANDBY [Say 'Hey Jane']\033[0m",
        "awake": "\033[92m● LISTENING [Jane Awake]\033[0m",
        "thinking": "\033[93m● THINKING [DualBrain 7B]\033[0m",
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
    rms_threshold: float = 420.0,
    silence_ms: int = 1100,
    max_ms: int = 12000,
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
                    utterance.extend(ring_pre)
                    silent_chunks = 0
            else:
                utterance.append(chunk)
                if level < rms_threshold * 0.7:
                    silent_chunks += 1
                    if silent_chunks >= silence_limit:
                        break
                else:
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
    return b"".join(utterance)


async def _await_tts_and_speak(ws: Any) -> str | None:
    """Wait for JarvisCore TTS text + PCM payload, speak via Mac speaker, and return any ticket_id."""
    while True:
        pkt = await asyncio.wait_for(ws.recv(), timeout=120.0)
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
                nxt = await asyncio.wait_for(ws.recv(), timeout=6.0)
                if isinstance(nxt, bytes):
                    await play_pcm16_speaker(nxt)
            except asyncio.TimeoutError:
                pass
            return ticket_id


async def _handle_ticket_prompt(ws: Any, ticket_id: str | None) -> None:
    """Offer instant inline Terminal approval/rejection for Tier-2 system actions."""
    if not ticket_id:
        return
    ans = (await asyncio.to_thread(input, f"[JANE] Approve system action (ticket {ticket_id})? [y/N]: ")).strip().lower()
    approved = ans in {"y", "yes", "haan", "ok", "approve"}
    await ws.send(json.dumps({"type": "confirm_ticket", "ticket_id": ticket_id, "approved": approved}))
    _ = await ws.recv()
    if approved:
        print(format_terminal_hud("thinking", f"Executing approved ticket {ticket_id}"), flush=True)
        await ws.send(json.dumps({"type": "text_command", "text": f"Approved ticket {ticket_id}, execute now."}))
        _ = await ws.recv()
        await _await_tts_and_speak(ws)
    else:
        print(f"[JANE] Ticket {ticket_id} rejected.", flush=True)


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
    async with websockets.connect(ws_url, open_timeout=10) as ws:
        await ws.send(json.dumps({"type": "hello", "device_id": device_id}))
        hello = json.loads(await ws.recv())
        print(
            f"\n=== JANE TERMINAL ACTIVATED ({hello.get('session_id')}) ===\n"
            f"Bridge: {ws_url} | Mode: {'Hands-Free VAD' if hands_free else 'Push-to-Talk + Typed'} | "
            f"Wake Word: {wake_word or 'off'}\n"
            "=========================================================",
            flush=True,
        )

        async def _dispatch_command(cmd_text: str) -> None:
            print(format_terminal_hud("thinking", cmd_text), flush=True)
            await ws.send(json.dumps({"type": "text_command", "text": cmd_text}))
            _ = await ws.recv()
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
                await ws.send(json.dumps({"type": "listen", "state": "start"}))
                _ = await ws.recv()
                for offset in range(0, len(pcm), 8192):
                    await ws.send(pcm[offset : offset + 8192])
                await ws.send(json.dumps({"type": "listen", "state": "stop", "transcribe_only": bool(wake_word)}))
                stt_resp = json.loads(await ws.recv())
                transcript = str(stt_resp.get("text") or "").strip()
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
                    await _await_tts_and_speak(ws)
                continue

            print(format_terminal_hud("awake" if awake else "standby"), flush=True)
            line = await asyncio.to_thread(input, "Press [Enter] to speak, or type command ('quit' to exit): ")
            text = line.strip()
            if text.lower() in {"quit", "exit"}:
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
            await ws.send(json.dumps({"type": "listen", "state": "start"}))
            _ = await ws.recv()
            for offset in range(0, len(pcm), 8192):
                await ws.send(pcm[offset : offset + 8192])
            await ws.send(json.dumps({"type": "listen", "state": "stop", "transcribe_only": bool(wake_word)}))
            stt_resp = json.loads(await ws.recv())
            transcript = str(stt_resp.get("text") or "").strip()
            if not transcript:
                print("[whisper] Could not transcribe speech.", flush=True)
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
                    print("[JANE] Say 'Hey Jane' before your command (or say 'Hey Jane' first).", flush=True)
            else:
                tid = await _await_tts_and_speak(ws)
                await _handle_ticket_prompt(ws, tid)
