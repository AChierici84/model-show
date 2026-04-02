from __future__ import annotations

import argparse
import time
import torch
from pathlib import Path

from model_show import ModelShow


MODEL_ID = "google-bert/bert-base-uncased"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BERT graph demo")
    parser.add_argument("--max-length", type=int, default=16, help="Tokenized sequence length for summary extraction")
    parser.add_argument("--show", action="store_true", help="Open interactive browser window")
    args = parser.parse_args()

    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required for this example. Install with: pip install transformers"
        ) from exc

    t0 = time.time()
    print(f"[bert-demo] Loading tokenizer/model: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).eval()
    print(f"[bert-demo] Model loaded in {time.time() - t0:.1f}s")

    text = "The quick brown fox jumps over the lazy dog."
    print(f"[bert-demo] Tokenizing sample text (max_length={args.max_length})")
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
    if "token_type_ids" in encoded:
        sample_input["token_type_ids"] = encoded["token_type_ids"]

    out_dir = Path(__file__).parent / "html"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bert_base_uncased_graph.html"

    viewer = ModelShow(model, auto_group=True)
    t1 = time.time()
    print("[bert-demo] Extracting graph (this can take some time on CPU)...")
    viewer.extract_graph(sample_input=sample_input)
    print(f"[bert-demo] Graph extracted in {time.time() - t1:.1f}s")

    if args.show:
        viewer.show(title="BERT base uncased (summary)")

    print("[bert-demo] Exporting HTML...")
    viewer.export_html(str(out_path), title="BERT base uncased (summary)")

    print(f"[bert-demo] Graph exported to {out_path}")
