"""Batched, append-only CSV writers (bounded memory) + streamed CSV -> Parquet conversion."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd


def _clean(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if math.isnan(v) else (int(v) if v.is_integer() and abs(v) < 1e15 else round(v, 6))
    if isinstance(v, (np.floating,)):
        f = float(v)
        return "" if math.isnan(f) else (int(f) if f.is_integer() and abs(f) < 1e15 else round(f, 6))
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def _clean_column(values) -> list:
    if isinstance(values, np.ndarray) and values.dtype.kind == "f":
        out = np.round(values, 6).astype(object)
        out[np.isnan(values)] = ""
        return out.tolist()
    if isinstance(values, np.ndarray):
        return values.tolist()
    return [_clean(v) for v in values]


class TableWriter:
    def __init__(self, path: Path, columns: list[str], batch_size: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.columns = columns
        self.batch_size = batch_size
        self.buffer: list[list] = []
        self.rows_written = 0
        self._fh = open(self.path, "w", encoding="utf-8", newline="")
        self._csv = csv.writer(self._fh)
        self._csv.writerow(columns)

    def add(self, row: dict) -> None:
        self.buffer.append([_clean(row.get(c)) for c in self.columns])
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def extend(self, rows: list[dict]) -> None:
        for r in rows:
            self.buffer.append([_clean(r.get(c)) for c in self.columns])
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def add_block(self, block: dict, n: int) -> None:
        """Columnar append: ``block`` maps column -> sequence of length n (or a scalar)."""
        if n == 0:
            return
        cols = []
        for c in self.columns:
            v = block.get(c, "")
            if isinstance(v, (list, tuple, np.ndarray)):
                cols.append(_clean_column(v))
            else:
                cols.append([_clean(v)] * n)
        self.buffer.extend(map(list, zip(*cols)))
        if len(self.buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        self._csv.writerows(self.buffer)
        self._fh.flush()
        self.rows_written += len(self.buffer)
        self.buffer = []

    def close(self) -> int:
        self.flush()
        self._fh.close()
        return self.rows_written


class WriterSet:
    """Registry of table writers keyed by logical table name."""

    def __init__(self, batch_size: int):
        self.batch_size = batch_size
        self.writers: dict[str, TableWriter] = {}

    def register(self, name: str, path: Path, columns: list[str]) -> TableWriter:
        w = TableWriter(path, columns, self.batch_size)
        self.writers[name] = w
        return w

    def __getitem__(self, name: str) -> TableWriter:
        return self.writers[name]

    def close_all(self) -> dict[str, int]:
        return {n: w.close() for n, w in self.writers.items()}


def csv_to_parquet(csv_path: Path, chunk_rows: int = 500_000) -> Path | None:
    """Stream a CSV into a Parquet file chunk by chunk (bounded memory)."""
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv
        import pyarrow.parquet as pq
    except ImportError:  # pragma: no cover
        return None
    out = Path(csv_path).with_suffix(".parquet")
    ro = pacsv.ReadOptions(block_size=1 << 24)

    def _stream(schema) -> None:
        reader = pacsv.open_csv(csv_path, read_options=ro,
                                convert_options=pacsv.ConvertOptions(column_types=schema, strings_can_be_null=True))
        with pq.ParquetWriter(out, schema, compression="snappy") as writer:
            for batch in reader:
                writer.write_batch(batch)

    # infer the schema from the first block only (bounded memory); empty-in-sample columns become strings
    try:
        first = pacsv.open_csv(csv_path, read_options=ro).read_next_batch()
    except (StopIteration, pa.ArrowInvalid):
        return None
    fields = [pa.field(f.name, pa.string() if pa.types.is_null(f.type) else f.type) for f in first.schema]
    try:
        _stream(pa.schema(fields))
    except Exception:
        if out.exists():
            out.unlink()
        try:  # type drift between blocks: fall back to an all-string schema (still streamed)
            _stream(pa.schema([pa.field(f.name, pa.string()) for f in fields]))
        except Exception:
            if out.exists():
                out.unlink()
            return None
    return out
