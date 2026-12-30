"""Visible 'Hey Jane' Wake-Word Voice HUD web server bridging Mac Mic & Speaker to JarvisCore."""

from __future__ import annotations

import array
import asyncio
import base64
import io
import json
import math
import re
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import websockets

from nanobot.jarvis.esp32_bridge import (
    _filter_whisper_hallucination,
    default_local_stt,
    pcm16_to_wav_bytes,
)

_WAKE_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi|hello|yo)\s+)*(?:jane|jain|jen|jayne)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)
_STANDALONE_WAKE_RE = re.compile(
    r"^(?:(?:hey|ok|okay|hi|hello|yo)\s+)*(?:jane|jain|jen|jayne)[\s,.:;!?]*$",
    re.IGNORECASE,
)


def parse_wake_utterance(transcript: str, *, awake: bool = False) -> dict[str, Any]:
    """Detect 'Hey Jane' / 'Jane' wake phrase and extract executable command text."""
    clean = (transcript or "").strip()
    if not clean:
        return {"woke": False, "keep_awake": awake, "command": ""}

    if _STANDALONE_WAKE_RE.match(clean):
        return {"woke": True, "keep_awake": True, "command": ""}

    m = _WAKE_RE.match(clean)
    if m:
        cmd = clean[m.end() :].strip()
        return {"woke": True, "keep_awake": not bool(cmd), "command": cmd}

    if awake:
        return {"woke": True, "keep_awake": False, "command": clean}

    return {"woke": False, "keep_awake": False, "command": ""}


def _run_ws_text_command(ws_url: str, command: str, *, total_timeout: float = 115.0) -> dict[str, Any]:
    """Send command to live JarvisCore WebSocket bridge and collect TTS reply + 16kHz PCM audio."""

    async def _send() -> dict[str, Any]:
        t0 = time.perf_counter()
        deadline = t0 + total_timeout
        async with websockets.connect(
            ws_url,
            open_timeout=8,
            close_timeout=2,
            ping_interval=30,
            ping_timeout=60,
        ) as ws:
            await asyncio.wait_for(ws.send(json.dumps({"type": "hello", "device_id": "jane_hud"})), timeout=5.0)
            _ = await asyncio.wait_for(ws.recv(), timeout=5.0)
            await asyncio.wait_for(ws.send(json.dumps({"type": "text_command", "text": command})), timeout=5.0)
            ack = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
            reply_text = ""
            pcm_bytes = b""
            while True:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError("Timed out waiting for JarvisCore reply")
                pkt = await asyncio.wait_for(ws.recv(), timeout=remaining)
                if isinstance(pkt, bytes):
                    pcm_bytes = pkt
                    break
                obj = json.loads(pkt)
                if obj.get("type") == "tts":
                    reply_text = str(obj.get("text") or "").strip()
                    try:
                        nxt = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        if isinstance(nxt, bytes):
                            pcm_bytes = nxt
                    except asyncio.TimeoutError:
                        pass
                    break
            wav_b64 = base64.b64encode(pcm16_to_wav_bytes(pcm_bytes)).decode("ascii") if pcm_bytes else ""
            return {
                "ok": True,
                "fast_path": ack.get("fast_path"),
                "reply": reply_text,
                "wav_b64": wav_b64,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

    return asyncio.run(_send())


def _wav_has_speech(wav_bytes: bytes, *, min_duration_ms: float = 180.0, min_rms: float = 180.0) -> bool:
    if len(wav_bytes) <= 44:
        return False
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate <= 0 or (frames / rate) * 1000.0 < min_duration_ms:
                return False
            pcm = wf.readframes(frames)
    except (wave.Error, EOFError):
        return False
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return False
    samples = array.array("h")
    samples.frombytes(pcm[:usable])
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    return rms >= min_rms


def _transcribe_wav_bytes(wav_bytes: bytes) -> str:
    if not _wav_has_speech(wav_bytes):
        return ""

    async def _go() -> str:
        with tempfile.TemporaryDirectory(prefix="jane_hud_stt_") as td:
            p = Path(td) / "mic.wav"
            p.write_bytes(wav_bytes)
            return _filter_whisper_hallucination(await default_local_stt(p))

    return asyncio.run(_go())


JANE_HUD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Jane — OpenClaw + Gemini Voice HUD</title>
  <style>
    :root {
      color-scheme: dark light;
      --bg: #0c0f14;
      --surface: #151a22;
      --border: #2c3544;
      --text: #f3f6fb;
      --muted: #a6b2c6;
      --accent: #38bdf8;
      --awake: #22c55e;
      --busy: #f59e0b;
      --ring: #7dd3fc;
    }
    @media (prefers-color-scheme: light) {
      :root {
        --bg: #f4f6fa;
        --surface: #ffffff;
        --border: #cbd5e1;
        --text: #0f172a;
        --muted: #475569;
        --accent: #0284c7;
        --awake: #16a34a;
        --busy: #d97706;
        --ring: #0369a1;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      display: grid;
      grid-template-rows: auto 1fr auto;
      padding: 16px;
      gap: 14px;
    }
    header, main, footer { max-width: 560px; width: 100%; margin: 0 auto; }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      border-bottom: 1px solid var(--border);
      padding-bottom: 10px;
    }
    h1 { margin: 0; font-size: 1.15rem; letter-spacing: 0.02em; }
    .pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 5px 12px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--surface);
      font-size: 0.85rem;
      font-weight: 600;
    }
    .dot {
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: var(--muted);
    }
    [data-state="standby"] .dot { background: var(--accent); box-shadow: 0 0 8px var(--accent); }
    [data-state="awake"] .dot { background: var(--awake); box-shadow: 0 0 12px var(--awake); }
    [data-state="thinking"] .dot { background: var(--busy); box-shadow: 0 0 12px var(--busy); }
    [data-state="speaking"] .dot { background: var(--awake); }
    main {
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .hud-card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px;
      display: flex;
      flex-direction: column;
      align-items: center;
      gap: 14px;
    }
    .orb-wrap {
      position: relative;
      width: 148px;
      height: 148px;
      display: grid;
      place-items: center;
    }
    .orb {
      width: 112px;
      height: 112px;
      border-radius: 50%;
      border: 2px solid var(--accent);
      background: radial-gradient(circle at 35% 30%, color-mix(in oklab, var(--accent) 45%, transparent), var(--surface) 75%);
      transition: transform 140ms ease, border-color 180ms ease;
      display: grid;
      place-items: center;
      font-weight: 700;
      font-size: 1rem;
    }
    [data-state="awake"] .orb {
      border-color: var(--awake);
      background: radial-gradient(circle at 35% 30%, color-mix(in oklab, var(--awake) 55%, transparent), var(--surface) 75%);
      transform: scale(1.06);
    }
    [data-state="thinking"] .orb {
      border-color: var(--busy);
      background: radial-gradient(circle at 35% 30%, color-mix(in oklab, var(--busy) 50%, transparent), var(--surface) 75%);
    }
    canvas {
      width: 100%;
      height: 54px;
      border-radius: 10px;
      background: color-mix(in oklab, var(--bg) 70%, var(--surface));
      border: 1px solid var(--border);
    }
    .controls {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      justify-content: center;
      width: 100%;
    }
    button {
      min-height: 38px;
      padding: 8px 16px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      font-weight: 600;
      font-size: 0.9rem;
      cursor: pointer;
    }
    button.primary {
      background: var(--accent);
      color: #061019;
      border-color: var(--accent);
    }
    :where(button, input):focus-visible {
      outline: 3px solid var(--ring);
      outline-offset: 2px;
    }
    form.cmd-form {
      display: flex;
      gap: 8px;
      width: 100%;
    }
    label.visually-hidden {
      position: absolute;
      width: 1px;
      height: 1px;
      overflow: hidden;
      clip-path: inset(50%);
    }
    input[type="text"] {
      flex: 1;
      min-height: 38px;
      padding: 8px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.95rem;
    }
    .log {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 12px;
      min-height: 160px;
      max-height: 240px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
      font-size: 0.9rem;
    }
    .entry { padding: 8px 10px; border-radius: 8px; background: var(--bg); border: 1px solid var(--border); }
    .entry strong { color: var(--accent); }
    footer { font-size: 0.8rem; color: var(--muted); text-align: center; }
  </style>
</head>
<body data-state="idle">
  <header>
    <h1>Jane Voice HUD</h1>
    <div class="pill" role="status" aria-live="polite" id="status-pill">
      <span class="dot" aria-hidden="true"></span>
      <span id="status-text">Paused — Click Start Mic</span>
    </div>
  </header>

  <main>
    <section class="hud-card" aria-label="Voice Activity Control">
      <div class="orb-wrap">
        <div class="orb" id="orb-label">IDLE</div>
      </div>
      <canvas id="wave" width="480" height="54" aria-label="Microphone audio waveform"></canvas>
      <div class="controls">
        <button type="button" class="primary" id="mic-btn">Start Voice ("Hey Jane")</button>
        <button type="button" id="wake-btn">Wake Jane Now</button>
      </div>
      <form class="cmd-form" id="cmd-form">
        <label class="visually-hidden" for="cmd-input">Type command for Jane</label>
        <input id="cmd-input" type="text" placeholder="Or type: Hey Jane, YouTube kholo">
        <button type="submit">Send</button>
      </form>
    </section>

    <section class="log" id="log" aria-label="Conversation log" aria-live="polite"></section>
  </main>

  <footer>Gemini 3.5 Flash-Lite + Whisper STT &bull; Wake Phrase: "Hey Jane" / "Jane"</footer>

  <script>
    const statusText = document.getElementById("status-text");
    const orbLabel = document.getElementById("orb-label");
    const micBtn = document.getElementById("mic-btn");
    const wakeBtn = document.getElementById("wake-btn");
    const cmdForm = document.getElementById("cmd-form");
    const cmdInput = document.getElementById("cmd-input");
    const logEl = document.getElementById("log");
    const canvas = document.getElementById("wave");
    const ctx2d = canvas.getContext("2d");

    let running = false;
    let awake = false;
    let speaking = false;
    let flushing = false;
    let cooldownUntil = 0;
    let noiseFloorRms = 0.004;
    let audioCtx = null;
    let mediaStream = null;
    let processor = null;
    let hpFilter = null;
    let lpFilter = null;
    let chunks = [];
    let preRoll = [];
    let isSpeech = false;
    let speechFrames = 0;
    let silenceCount = 0;
    let totalSpeechFrames = 0;
    let sampleRate = 16000;

    function resetVadBuffer() {
      chunks = [];
      preRoll = [];
      isSpeech = false;
      speechFrames = 0;
      silenceCount = 0;
      totalSpeechFrames = 0;
    }

    function setHudState(state, statusMsg, orbText) {
      document.body.setAttribute("data-state", state);
      statusText.textContent = statusMsg;
      orbLabel.textContent = orbText;
    }

    function appendLog(speaker, text) {
      const div = document.createElement("div");
      div.className = "entry";
      const b = document.createElement("strong");
      b.textContent = speaker + ": ";
      const span = document.createElement("span");
      span.textContent = text;
      div.appendChild(b);
      div.appendChild(span);
      logEl.appendChild(div);
      logEl.scrollTop = logEl.scrollHeight;
    }

    function encodeWav16k(floatSamples, srcRate) {
      const ratio = Math.max(1, srcRate / 16000);
      const outLen = Math.max(1, Math.floor(floatSamples.length / ratio));
      const down = new Float32Array(outLen);
      let mean = 0;
      for (let i = 0; i < outLen; i++) {
        const start = Math.floor(i * ratio);
        const end = Math.min(floatSamples.length, Math.max(start + 1, Math.floor((i + 1) * ratio)));
        let acc = 0;
        for (let j = start; j < end; j++) acc += floatSamples[j];
        const v = acc / (end - start);
        down[i] = v;
        mean += v;
      }
      mean /= outLen;
      let peak = 0;
      let sq = 0;
      for (let i = 0; i < outLen; i++) {
        down[i] -= mean;
        const a = Math.abs(down[i]);
        if (a > peak) peak = a;
        sq += down[i] * down[i];
      }
      const rms = Math.sqrt(sq / outLen);
      const gain = (peak > 0.01 && peak < 0.25 && rms > 0.005) ? Math.min(4.0, 0.55 / peak) : 1.0;
      const pcm = new Int16Array(outLen);
      for (let i = 0; i < outLen; i++) {
        const s = Math.max(-1, Math.min(1, down[i] * gain));
        pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      const buf = new ArrayBuffer(44 + pcm.byteLength);
      const view = new DataView(buf);
      const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
      writeStr(0, "RIFF");
      view.setUint32(4, 36 + pcm.byteLength, true);
      writeStr(8, "WAVE");
      writeStr(12, "fmt ");
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, 1, true);
      view.setUint32(24, 16000, true);
      view.setUint32(28, 32000, true);
      view.setUint16(32, 2, true);
      view.setUint16(34, 16, true);
      writeStr(36, "data");
      view.setUint32(40, pcm.byteLength, true);
      new Uint8Array(buf, 44).set(new Uint8Array(pcm.buffer));
      return buf;
    }

    async function playWavBase64(b64) {
      if (!b64) return;
      speaking = true;
      resetVadBuffer();
      setHudState("speaking", "Jane Speaking...", "SPEAKING");
      try {
        const raw = atob(b64);
        const bytes = new Uint8Array(raw.length);
        for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
        const wavDurMs = Math.max(2000, ((Math.max(0, bytes.length - 44)) / 32000) * 1000);
        const blob = new Blob([bytes], { type: "audio/wav" });
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        await new Promise((resolve) => {
          let settled = false;
          const finish = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            resolve();
          };
          const timer = setTimeout(finish, Math.max(20000, wavDurMs + 5000));
          audio.onended = finish;
          audio.onerror = finish;
          audio.play().catch(finish);
        });
        URL.revokeObjectURL(url);
      } finally {
        cooldownUntil = performance.now() + 550;
        speaking = false;
        if (running) {
          setHudState(awake ? "awake" : "standby", awake ? "Jane Awake — Speak Command" : "Listening for 'Hey Jane'", awake ? "LISTENING" : "HEY JANE");
        } else {
          setHudState("idle", "Paused — Click Start Mic", "IDLE");
        }
      }
    }

    async function handleAudioFlush(samples) {
      if (flushing) return;
      flushing = true;
      const wav = encodeWav16k(samples, sampleRate);
      setHudState("thinking", "Processing speech...", "THINKING");
      const ac = new AbortController();
      const fetchTimer = setTimeout(() => ac.abort(), 120000);
      try {
        const res = await fetch("/api/transcribe?awake=" + (awake ? "1" : "0"), {
          method: "POST",
          headers: { "Content-Type": "audio/wav" },
          body: wav,
          signal: ac.signal,
        });
        const data = await res.json();
        if (data.transcript) {
          appendLog("You (mic)", data.transcript);
        }
        awake = Boolean(data.keep_awake);
        if (data.woke && !data.command) {
          setHudState("awake", "Jane Awake — Speak Your Command!", "LISTENING");
          appendLog("Jane", "Yes, listening.");
          return;
        }
        if (data.reply) {
          appendLog("Jane", data.reply + (data.fast_path ? " [fast:" + data.fast_path + "]" : ""));
          await playWavBase64(data.wav_b64 || "");
          return;
        }
      } catch (err) {
        appendLog("System", "Audio error: " + String(err));
      } finally {
        clearTimeout(fetchTimer);
        flushing = false;
        if (running && !speaking) {
          setHudState(awake ? "awake" : "standby", awake ? "Jane Awake — Speak Command" : "Listening for 'Hey Jane'", awake ? "LISTENING" : "HEY JANE");
        }
      }
    }

    function drawWave(buf) {
      ctx2d.clearRect(0, 0, canvas.width, canvas.height);
      ctx2d.strokeStyle = awake ? "#22c55e" : "#38bdf8";
      ctx2d.lineWidth = 2;
      ctx2d.beginPath();
      const step = Math.max(1, Math.floor(buf.length / canvas.width));
      for (let x = 0; x < canvas.width; x++) {
        const v = buf[x * step] || 0;
        const y = (0.5 - v * 0.45) * canvas.height;
        if (x === 0) ctx2d.moveTo(x, y);
        else ctx2d.lineTo(x, y);
      }
      ctx2d.stroke();
    }

    async function toggleMic() {
      if (running) {
        running = false;
        resetVadBuffer();
        if (processor) processor.disconnect();
        if (hpFilter) hpFilter.disconnect();
        if (lpFilter) lpFilter.disconnect();
        if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
        if (audioCtx) await audioCtx.close();
        micBtn.textContent = 'Start Voice ("Hey Jane")';
        setHudState("idle", "Paused — Click Start Mic", "IDLE");
        return;
      }
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
            channelCount: 1,
          },
        });
        audioCtx = new AudioContext();
        if (audioCtx.state === "suspended") await audioCtx.resume();
        sampleRate = audioCtx.sampleRate;
        noiseFloorRms = 0.004;
        const src = audioCtx.createMediaStreamSource(mediaStream);
        hpFilter = audioCtx.createBiquadFilter();
        hpFilter.type = "highpass";
        hpFilter.frequency.value = 90;
        hpFilter.Q.value = 0.7;
        lpFilter = audioCtx.createBiquadFilter();
        lpFilter.type = "lowpass";
        lpFilter.frequency.value = 7400;
        lpFilter.Q.value = 0.7;
        processor = audioCtx.createScriptProcessor(4096, 1, 1);
        const silentGain = audioCtx.createGain();
        silentGain.gain.value = 0;
        src.connect(hpFilter);
        hpFilter.connect(lpFilter);
        lpFilter.connect(processor);
        processor.connect(silentGain);
        silentGain.connect(audioCtx.destination);
        running = true;
        micBtn.textContent = "Stop Mic";
        setHudState("standby", "Listening for 'Hey Jane'", "HEY JANE");

        processor.onaudioprocess = (ev) => {
          if (!running || speaking || flushing || performance.now() < cooldownUntil) return;
          const inp = ev.inputBuffer.getChannelData(0);
          drawWave(inp);
          let sum = 0;
          for (let i = 0; i < inp.length; i++) sum += inp[i] * inp[i];
          const rms = Math.sqrt(sum / inp.length);
          const frameMs = (inp.length / Math.max(8000, sampleRate)) * 1000;
          const silenceFramesLimit = Math.max(10, Math.ceil(1350 / frameMs));
          const maxSpeechFrames = Math.max(40, Math.ceil(18000 / frameMs));

          const startThresh = Math.max(0.012, noiseFloorRms * 2.5);
          const holdThresh = Math.max(0.007, noiseFloorRms * 1.65);

          if (!isSpeech) {
            noiseFloorRms = Math.min(0.025, noiseFloorRms * 0.92 + rms * 0.08);
            preRoll.push(new Float32Array(inp));
            if (preRoll.length > 3) preRoll.shift();
            if (rms > startThresh) {
              isSpeech = true;
              speechFrames = 1;
              silenceCount = 0;
              chunks = preRoll.slice();
              preRoll = [];
              totalSpeechFrames = chunks.length;
            }
            return;
          }

          chunks.push(new Float32Array(inp));
          totalSpeechFrames++;
          if (rms > holdThresh) {
            speechFrames++;
            silenceCount = 0;
          } else {
            silenceCount++;
          }
          if (silenceCount >= silenceFramesLimit || totalSpeechFrames >= maxSpeechFrames) {
            const hadSpeech = speechFrames >= 3;
            const captured = chunks;
            resetVadBuffer();
            if (hadSpeech) {
              const total = captured.reduce((a, c) => a + c.length, 0);
              const merged = new Float32Array(total);
              let off = 0;
              for (const c of captured) { merged.set(c, off); off += c.length; }
              handleAudioFlush(merged);
            }
          }
        };
      } catch (err) {
        appendLog("System", "Microphone permission denied or unavailable: " + String(err));
      }
    }

    micBtn.addEventListener("click", toggleMic);
    wakeBtn.addEventListener("click", () => {
      awake = true;
      setHudState("awake", "Jane Awake — Speak or Type Command!", "LISTENING");
      appendLog("Jane", "Yes, listening.");
    });

    cmdForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = cmdInput.value.trim();
      if (!text) return;
      cmdInput.value = "";
      appendLog("You", text);
      setHudState("thinking", "Executing via OpenClaw + Gemini...", "THINKING");
      try {
        const res = await fetch("/api/command", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, awake }),
        });
        const data = await res.json();
        awake = Boolean(data.keep_awake);
        if (data.reply) {
          appendLog("Jane", data.reply + (data.fast_path ? " [fast:" + data.fast_path + "]" : ""));
          await playWavBase64(data.wav_b64 || "");
        } else if (data.woke) {
          setHudState("awake", "Jane Awake — Speak Your Command!", "LISTENING");
          appendLog("Jane", "Yes, listening.");
        }
      } catch (err) {
        appendLog("System", "Command failed: " + String(err));
      }
    });
  </script>
</body>
</html>
"""


def make_jane_hud_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8767,
    ws_url: str = "ws://127.0.0.1:8766",
) -> ThreadingHTTPServer:
    """Serve the visible 'Hey Jane' Wake-Word Voice HUD connected to JarvisCore."""

    ws_lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                self._send(200, JANE_HUD_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if self.path == "/health":
                payload = json.dumps({"status": "ok", "assistant": "Jane", "ws_url": ws_url}).encode("utf-8")
                self._send(200, payload, "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def _exec_ws(self, cmd: str, out: dict[str, Any]) -> None:
            if not ws_lock.acquire(timeout=10.0):
                self._send(503, b'{"ok":false,"error":"bridge busy"}', "application/json")
                return
            try:
                out.update(_run_ws_text_command(ws_url, cmd))
                self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json")
            except (TimeoutError, asyncio.TimeoutError):
                self._send(
                    504,
                    json.dumps({**out, "ok": False, "error": "JarvisCore WebSocket timeout"}).encode("utf-8"),
                    "application/json",
                )
            except (websockets.WebSocketException, OSError) as exc:
                self._send(
                    502,
                    json.dumps({**out, "ok": False, "error": str(exc)}).encode("utf-8"),
                    "application/json",
                )
            finally:
                ws_lock.release()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            if self.path.startswith("/api/transcribe"):
                awake = "awake=1" in self.path
                transcript = _transcribe_wav_bytes(raw)
                parsed = parse_wake_utterance(transcript, awake=awake)
                out: dict[str, Any] = {"transcript": transcript, **parsed}
                if parsed["command"]:
                    self._exec_ws(parsed["command"], out)
                    return
                self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json")
                return

            if self.path == "/api/command":
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send(400, b'{"error":"invalid json"}', "application/json")
                    return
                text = str(req.get("text") or "").strip()
                awake = bool(req.get("awake", False))
                parsed = parse_wake_utterance(text, awake=True if not _WAKE_RE.match(text) else awake)
                cmd = parsed["command"] or (text if not parsed["woke"] else "")
                out = {"transcript": text, "woke": True, "keep_awake": parsed["keep_awake"], "command": cmd}
                if cmd:
                    self._exec_ws(cmd, out)
                    return
                self._send(200, json.dumps(out, ensure_ascii=False).encode("utf-8"), "application/json")
                return

            self._send(404, b'{"error":"not found"}', "application/json")

    return ThreadingHTTPServer((host, port), _Handler)
