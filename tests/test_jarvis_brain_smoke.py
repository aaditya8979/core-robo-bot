from __future__ import annotations

import asyncio

from scripts.verify_jarvis_brain import run_smoke


def test_end_to_end_live_brain_smoke() -> None:
    asyncio.run(run_smoke())
