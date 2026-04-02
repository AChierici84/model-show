from __future__ import annotations

import argparse
import time
from pathlib import Path

from model_show import ModelShow


MODEL_ID = "openai-community/gpt2"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPT-2 graph demo")
    parser.add_argument("--max-length", type=int, default=32, help="Tokenized sequence length for summary extraction")
    parser.add_argument("--show", action="store_true", help="Open interactive browser window")
    args = parser.parse_args()

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required for this example. Install with: pip install transformers"
        ) from exc

    t0 = time.time()
    print(f"[gpt2-demo] Loading tokenizer/model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval()
    print(f"[gpt2-demo] Model loaded in {time.time() - t0:.1f}s")

    # GPT-2 has no pad token by default; reuse EOS for padded positions.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    text = "The quick brown fox jumps over the lazy dog."
    print(f"[gpt2-demo] Tokenizing sample text (max_length={args.max_length})")
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=args.max_length,
    )

    sample_input = {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }

    out_dir = Path(__file__).parent / "html"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gpt2_graph.html"

    viewer = ModelShow(model, auto_group=True)
    t1 = time.time()
    print("[gpt2-demo] Extracting graph (this can take some time on CPU)...")
    viewer.extract_graph(sample_input=sample_input)
    print(f"[gpt2-demo] Graph extracted in {time.time() - t1:.1f}s")

    if args.show:
        viewer.show(title="GPT-2 (summary)")

    print("[gpt2-demo] Exporting HTML...")
    viewer.export_html(str(out_path), title="GPT-2 (summary)")

    print(f"[gpt2-demo] Graph exported to {out_path}")
