"""Second dataset: byte-level web text from a local ClimbMix shard (already on disk
from the nanochat project; nothing downloaded). Same format as data/shakespeare_char; contiguous train/val/test with val and test sized as in Tiny Shakespeare."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

SRC = Path.home() / "cs182_curvature_muon/base/base_data_climbmix/shard_00000.parquet"
OUT = Path.home() / "cs182_team/muon-curvature/runs/data_climbmix_bytes"
TARGET = 10_000_000  # bytes, ~9x Tiny Shakespeare
table = pq.read_table(SRC, columns=["text"])
parts, total = [], 0
for text in table.column("text").to_pylist():
    b = text.encode("utf-8") + b"\n\n"
    parts.append(b); total += len(b)
    if total >= TARGET:
        break
raw = b"".join(parts)[:TARGET]
vocab = sorted(set(raw))
lut = np.zeros(256, dtype=np.uint16); lut[vocab] = np.arange(len(vocab))
tokens = lut[np.frombuffer(raw, dtype=np.uint8)]
# Validation and test sized exactly as Tiny Shakespeare (55,770 each) so evaluation cost matches.
n, m = len(tokens) - 2 * 55_770, len(tokens) - 55_770
for name, chunk in zip(("train", "val", "test"), (tokens[:n], tokens[n:m], tokens[m:])):
    np.save(OUT / f"{name}.npy", chunk)
meta = dict(source=f"{SRC.name} (ClimbMix, first {TARGET} UTF-8 bytes of documents joined by blank lines)",
            sha256=hashlib.sha256(raw).hexdigest(), vocab=vocab, vocab_size=len(vocab),
            split_sizes=[n, m - n, len(tokens) - m], documents=len(parts))
(OUT / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print({k: v for k, v in meta.items() if k != "vocab"})
