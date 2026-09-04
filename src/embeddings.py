# src/embeddings.py
"""
Frozen bert-base-uncased used purely as an embedding extractor -- no
fine-tuning (CPU-only environment). Produces a masked mean-pooled 768-dim
vector per document, which LightGBM then trains on top of alongside the
handcrafted features in features.py.

Embeddings are cached to disk (data/embeddings_cache/<split>.npz, keyed by
row_id) since the forward pass is the expensive, one-time part of the
pipeline -- every subsequent LightGBM experiment just reloads the cache.
"""

import os
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed_v2")
CACHE_DIR = os.path.join(BASE_DIR, "data", "embeddings_cache")

MODEL_NAME = "bert-base-uncased"
MAX_LENGTH = 512
EMBED_DIM = 768

_tokenizer = None
_model = None
_device = "cuda" if torch.cuda.is_available() else "cpu"

# Deliberately NOT calling torch.set_num_threads() at import time here. This
# module is imported both by the offline batch CLI below (main()) *and* by
# src/predict.py, which also loads LightGBM in the same process. Torch's
# bundled OpenMP and LightGBM's (Homebrew) libomp deadlock if both end up
# running real multi-threaded work in one process on macOS -- predict.py
# pins everything to 1 thread for exactly this reason (see its module
# docstring). Only the standalone CLI path (no LightGBM involved) opts into
# using all cores, via `_use_all_cpu_threads()` below.


def _use_all_cpu_threads():
    if _device == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)


def _get_model():
    global _tokenizer, _model
    if _model is None:
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModel.from_pretrained(MODEL_NAME)
        _model.to(_device)
        _model.eval()
    return _tokenizer, _model


def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def embed_texts(texts, batch_size: int = 16, max_length: int = MAX_LENGTH, show_progress: bool = True) -> np.ndarray:
    """Frozen BERT forward pass, masked mean pooling. No gradients, eval mode."""
    tokenizer, model = _get_model()
    all_vecs = []
    n = len(texts)
    start = time.time()

    for i in range(0, n, batch_size):
        batch = [str(t) if t else "" for t in texts[i : i + batch_size]]
        encoded = tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(_device) for k, v in encoded.items()}

        with torch.no_grad():
            output = model(**encoded)
            pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])

        all_vecs.append(pooled.cpu().numpy())

        if show_progress and (i // batch_size) % 20 == 0:
            elapsed = time.time() - start
            done = min(i + batch_size, n)
            rate = done / elapsed if elapsed > 0 else 0.0
            print(f"  embedded {done}/{n} ({rate:.1f} docs/sec)")

    return np.vstack(all_vecs).astype(np.float32)


def compute_and_cache_embeddings(df: pd.DataFrame, cache_path: str, text_col: str = "text", batch_size: int = 16) -> np.ndarray:
    """Returns embeddings aligned to df's current row order, using/populating a disk cache keyed by row_id."""
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        cached_ids = cached["row_id"]
        cached_vecs = cached["embeddings"]
        id_to_vec = dict(zip(cached_ids.tolist(), cached_vecs))
        if all(rid in id_to_vec for rid in df["row_id"]):
            print(f"Loaded cached embeddings from {cache_path} ({len(cached_ids)} rows).")
            return np.vstack([id_to_vec[rid] for rid in df["row_id"]])
        print(f"Cache at {cache_path} incomplete for current split -- recomputing.")

    print(f"Computing embeddings for {len(df)} docs (this is the slow, one-time step)...")
    vecs = embed_texts(df[text_col].tolist(), batch_size=batch_size)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez(cache_path, row_id=df["row_id"].to_numpy(), embeddings=vecs)
    print(f"Cached embeddings to {cache_path}.")
    return vecs


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    _use_all_cpu_threads()

    splits = ["train", "val", "test"] if args.split == "all" else [args.split]
    for split in splits:
        df = pd.read_parquet(os.path.join(PROCESSED_DIR, f"{split}.parquet"))
        cache_path = os.path.join(CACHE_DIR, f"{split}.npz")
        vecs = compute_and_cache_embeddings(df, cache_path, batch_size=args.batch_size)
        print(f"{split}: {vecs.shape}")


if __name__ == "__main__":
    main()
