import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ARCHIVE_URL = (
    "https://archive.ics.uci.edu/static/public/442/"
    "detection+of+iot+botnet+attacks+n+baiot.zip"
)


def sync_uci_files(cache_root: Path) -> Path:
    archive = cache_root / "nbaiot_442.zip"
    unpacked = cache_root / "raw"
    cache_root.mkdir(parents=True, exist_ok=True)

    if not archive.exists():
        print(f"[download] {ARCHIVE_URL}", flush=True)
        urllib.request.urlretrieve(ARCHIVE_URL, archive)

    if not unpacked.exists():
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(unpacked)

    for rar in sorted(unpacked.rglob("*.rar")):
        out_sub = rar.with_suffix("")
        if not out_sub.exists():
            subprocess.run(["unar", "-q", "-o", str(rar.parent), str(rar)], check=True)

    return unpacked


def tag_from_path(csv_file: Path) -> str:
    name = csv_file.stem.lower()
    if "benign" in name:
        return "benign"
    folder = csv_file.parent.name.lower()
    prefix = "mirai" if "mirai" in folder else "gafgyt" if ("gafgyt" in folder or "bashlite" in folder) else ""
    return f"{prefix}_{name}" if prefix else name


def stream_device_to_parquet(dev_folder: Path, pq_target: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    writer: pq.ParquetWriter | None = None

    try:
        for csv_file in sorted(dev_folder.rglob("*.csv")):
            tag = tag_from_path(csv_file)
            df = pd.read_csv(csv_file, dtype="float32")
            n = len(df)
            counts[tag] = counts.get(tag, 0) + n

            meta = pd.DataFrame({
                "device_id": [dev_folder.name] * n,
                "attack_category": [tag] * n,
                "target_label": pd.Series([0 if tag == "benign" else 1] * n, dtype="int8"),
            })
            table = pa.Table.from_pandas(pd.concat([meta, df], axis=1), preserve_index=False)

            if writer is None:
                writer = pq.ParquetWriter(pq_target, table.schema, compression="zstd")
            writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()

    return counts


def build_all(out_dir: Path, cache_dir: Path) -> None:
    raw_root = sync_uci_files(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, dict] = {}
    total = 0

    for folder in sorted(p for p in raw_root.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))):
        if not any(folder.rglob("*.csv")):
            continue
        hist = stream_device_to_parquet(folder, out_dir / f"{folder.name}.parquet")
        dev_sum = sum(hist.values())
        total += dev_sum
        report[folder.name] = {"total": dev_sum, "classes": hist}
        print(f"[ok] {folder.name}: {dev_sum:,} rows", flush=True)

    summary_file = out_dir / "counts.json"
    summary_file.write_text(json.dumps({"total": total, "devices": report}, indent=2))
    print(f"[done] {total:,} total rows -> {summary_file}")


if __name__ == "__main__":
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("raw_data/n_baiot")
    build_all(dest, Path("raw_data/_cache_nbaiot"))