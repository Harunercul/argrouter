"""v9 labels: the unchanged run_v4 runner (request body, retries, output rows) with the terse rendering T.

    python bench/v9/run_v9.py --items route_data/v7/variant_pilot.jsonl --out-dir route_data/v9/pilot --models ...
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v4"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v5"))
import prompts_v9  # noqa: E402
import retry_v5  # noqa: E402
import run_v4  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    run_v4.OUT = a.out_dir
    run_v4.done_keys = retry_v5.done_keys
    run_v4.build_messages = prompts_v9.build_messages
    asyncio.run(run_v4.main(a.items, a.models, a.concurrency, None))
