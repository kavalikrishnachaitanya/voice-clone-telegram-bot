"""
inference_worker.py
-------------------
Runs RVC voice conversion in a subprocess called from main.py.

Patches applied at the top (before any fairseq import):
  1. dataclasses monkeypatch  — fairseq uses mutable dataclass defaults (bug in fairseq)
  2. torch.load weights_only  — fairseq checkpoints need weights_only=False
  3. MPS hiding               — prevents pyworld/fairseq segfaults on Apple Silicon

Usage:
    python inference_worker.py <input_path> <output_path>

Exit codes:
    0  - success
    1  - error (printed to stderr)
"""

import sys
import dataclasses

# ── Patch 1: Allow mutable dataclass defaults (fairseq bug) ─────────────────
_orig_get_field = dataclasses._get_field

def _patched_get_field(cls, a_name, a_type, default_kw_only):
    try:
        return _orig_get_field(cls, a_name, a_type, default_kw_only)
    except ValueError as e:
        if "mutable default" in str(e):
            default_val = getattr(cls, a_name)
            default_obj = default_val.default if isinstance(default_val, dataclasses.Field) else default_val
            cls_to_patch = default_obj.__class__
            orig_hash = cls_to_patch.__hash__
            cls_to_patch.__hash__ = lambda self: 0
            try:
                res = _orig_get_field(cls, a_name, a_type, default_kw_only)
            finally:
                cls_to_patch.__hash__ = orig_hash
            return res
        raise

dataclasses._get_field = _patched_get_field

# ── Patch 2: torch.load weights_only=False for fairseq checkpoints ───────────
# pyrefly: ignore [missing-import]
import torch
_orig_torch_load = torch.load

def _patched_torch_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_torch_load(*args, **kwargs)

torch.load = _patched_torch_load

# ── Patch 3: Hide Apple Silicon GPU to prevent segfaults & Limit CPU Threads ─
if hasattr(torch.backends, "mps"):
    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False

import os
import gc

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

# CPU Thread tuning for inference
NUM_THREADS = os.getenv("NUM_THREADS", "2")
os.environ["OMP_NUM_THREADS"] = NUM_THREADS
os.environ["MKL_NUM_THREADS"] = NUM_THREADS
os.environ["OPENBLAS_NUM_THREADS"] = NUM_THREADS

try:
    threads = int(NUM_THREADS)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
except Exception:
    pass

MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "father_voice.pth")
INDEX_PATH = os.path.join(MODELS_DIR, "father_voice.index")


def main():
    if len(sys.argv) != 3:
        print("Usage: inference_worker.py <input_path> <output_path>", file=sys.stderr)
        sys.exit(1)

    input_path  = sys.argv[1]
    output_path = sys.argv[2]

    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found: {MODEL_PATH}", file=sys.stderr)
        sys.exit(1)

    # pyrefly: ignore [missing-import]
    from rvc_python.infer import RVCInference

    print(f"[worker] Loading model: {MODEL_PATH}", flush=True)
    gc.collect()

    with torch.no_grad():
        engine = RVCInference(device="cpu")

        index_path = INDEX_PATH if os.path.exists(INDEX_PATH) else ""
        engine.load_model(MODEL_PATH, index_path=index_path)

        # Strictly use rmvpe as requested by user (or configurable via .env F0_METHOD)
        f0_method = os.getenv("F0_METHOD", "rmvpe")
        f0up_key = int(os.getenv("F0_UP_KEY", "0"))
        index_rate = float(os.getenv("INDEX_RATE", "0.75"))
        protect = float(os.getenv("PROTECT", "0.12"))

        print(f"[worker] Using f0method: {f0_method}, f0up_key: {f0up_key}, index_rate: {index_rate}, protect: {protect}", flush=True)

        engine.set_params(
            f0method=f0_method,
            f0up_key=f0up_key,
            index_rate=index_rate,
            protect=protect
        )

        print(f"[worker] Running inference: {input_path} -> {output_path}", flush=True)
        engine.infer_file(input_path=input_path, output_path=output_path)
        engine.infer_file(input_path=input_path, output_path=output_path)

    gc.collect()

    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        print(f"[worker] Success: {output_path}", flush=True)
        sys.exit(0)
    else:
        print(f"ERROR: Output file was not created: {output_path}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
