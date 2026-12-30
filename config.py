"""Shared settings for the Qwen3 export (export_coreml / generate_coreml)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

WEIGHTS_DIR = ROOT / "weights" / "qwen3-0.6b"
CONTEXT_LEN = 2048  # max sequence length: the prefill RangeDim upper bound and the utils.Cache buffer size.
                    # Decode attends to a fixed utils.Cache.WINDOW_SIZE (512) of it
# (precision, stage) -> .mlpackage, stage = "prefill" (variable T) or "decode" (T = 1)
STAGES = ("prefill", "decode")
MLPACKAGE_PATHS = {(p, stage): ROOT / "export" / f"Qwen3:0.6b_{p}_{stage}.mlpackage"
                   for p in ("fp16", "fp32") for stage in STAGES}
