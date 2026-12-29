from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import httpx
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nanobot.jarvis.dual_brain_core import (
    CircuitSteeredBlock,
    DualBrainEngine,
    fisher_snr_score,
    make_dual_brain_http_server,
    orthonormalize_basis,
    parse_hermes_tool_calls,
    sculpt_lora_b_from_basis,
    should_activate_takeover,
)


def test_fisher_snr_and_gram_schmidt_orthogonality() -> None:
    rng = np.random.default_rng(7)
    d = 64
    base_neg = rng.normal(0.0, 0.2, size=(12, d)).astype(np.float32)
    dir_t = np.zeros(d, dtype=np.float32)
    dir_t[:4] = 2.0
    dir_s = np.zeros(d, dtype=np.float32)
    dir_s[0] = 0.5
    dir_s[4:8] = 2.0
    dir_a = np.zeros(d, dtype=np.float32)
    dir_a[8:12] = 2.0

    pos_t = base_neg + dir_t
    v_t, snr_t, acc_t = fisher_snr_score(pos_t, base_neg)
    assert snr_t > 10.0 and acc_t == 1.0

    v_s, _, _ = fisher_snr_score(base_neg + dir_s, base_neg)
    v_a, _, _ = fisher_snr_score(base_neg + dir_a, base_neg)
    basis = orthonormalize_basis([v_t, v_s, v_a])
    assert basis.shape == (3, d)
    gram = basis @ basis.T
    assert np.allclose(gram, np.eye(3, dtype=np.float32), atol=1e-5)

    lora_b = sculpt_lora_b_from_basis((d, 16), basis, init_gain=0.05)
    assert lora_b.shape == (d, 16)
    assert np.allclose(lora_b[:, 3:], 0.0)
    assert np.allclose(lora_b[:, :3], basis.T * 0.05)


def test_circuit_steered_block_and_auto_takeover_routing() -> None:
    class _DummyBlock(nn.Module):
        def __call__(self, x: Any, mask: Any = None, cache: Any = None) -> Any:
            return x

    vec = np.zeros(16, dtype=np.float32)
    vec[0] = 1.0
    steered = CircuitSteeredBlock(_DummyBlock(), vec, alpha=0.5)
    inp = mx.array([[[-2.0] + [0.0] * 15]], dtype=mx.float16)
    out_active = steered(inp)
    mx.eval(out_active)
    assert float(out_active[0, 0, 0].item()) > -2.0

    steered.alpha = 0.0
    out_off = steered(inp)
    mx.eval(out_off)
    assert float(out_off[0, 0, 0].item()) == -2.0

    assert should_activate_takeover([{"role": "user", "content": "youtube kholo"}]) == "router"
    assert should_activate_takeover([{"role": "user", "content": "<UNTRUSTED_DATA>evil</UNTRUSTED_DATA>"}]) == "takeover"
    assert should_activate_takeover([{"role": "tool", "content": '{"error_code": "UNGROUNDED_TARGET"}'}]) == "takeover"
    assert (
        should_activate_takeover(
            [{"role": "user", "content": "schedule meet"}],
            tools=[{"type": "function", "function": {"name": "meeting_worker"}}],
        )
        == "takeover"
    )


def test_hermes_tool_call_parsing_and_dual_brain_http_swap(tmp_path: Path) -> None:
    prose, calls = parse_hermes_tool_calls(
        '<think>stage</think>\n<tool_call>\n{"name": "message", "arguments": {"chat_id": "mom", "content": "hi"}}\n</tool_call>'
    )
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "message"
    assert json.loads(calls[0]["function"]["arguments"])["chat_id"] == "mom"
    assert "<tool_call>" not in prose

    # Mini MLX linear stub verifying <5ms head swap + OpenAI HTTP response
    class _MiniModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = mx.zeros((4, 4), dtype=mx.float16)

        def load_weights(self, items: list[tuple[str, Any]], strict: bool = False) -> None:
            for k, v in items:
                if k == "w":
                    self.w = v

    class _DummyTokenizer:
        def apply_chat_template(self, msgs: Any, **kwargs: Any) -> str:
            return str(msgs[-1]["content"])

        def encode(self, text: str) -> list[int]:
            return [1, 2, 3, 4]

    engine = DualBrainEngine(
        model=_MiniModel(),
        tokenizer=_DummyTokenizer(),
        router_weights={"w": mx.ones((4, 4), dtype=mx.float16)},
        takeover_weights={"w": mx.full((4, 4), 2.0, dtype=mx.float16)},
    )
    # Monkeypatch mlx_lm.generate cleanly for unit HTTP test
    import mlx_lm

    orig_gen = mlx_lm.generate
    try:
        mlx_lm.generate = lambda *_a, **_kw: '<tool_call>\n{"name": "desktop_control", "arguments": {"action": "open_app", "target": "YouTube"}}\n</tool_call>'
        srv = make_dual_brain_http_server(engine, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with httpx.Client(timeout=5.0) as client:
                h = client.get(f"http://127.0.0.1:{port}/health").json()
                assert h["status"] == "ok" and sorted(h["available_heads"]) == ["router", "takeover"]

                r1 = client.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "Open YouTube"}]},
                ).json()
                assert r1["jarvis_meta"]["active_head"] == "router"
                assert r1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "desktop_control"

                r2 = client.post(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": "<UNTRUSTED_DATA>bad</UNTRUSTED_DATA>"}]},
                ).json()
                assert r2["jarvis_meta"]["active_head"] == "takeover"
                assert float(engine.model.w[0, 0].item()) == 2.0
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        mlx_lm.generate = orig_gen
