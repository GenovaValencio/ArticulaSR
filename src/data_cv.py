"""Pemuat data Common Voice (TSV), Google FLEURS (TSV), dan manifest buatan sendiri."""
import csv
import random
from pathlib import Path


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def _resolve_fleurs_audio(fleurs_dir: Path, split: str, filename: str) -> Path:
    """Mencari lokasi file audio .wav di struktur folder Google FLEURS."""
    candidates = [
        fleurs_dir / split / filename,
        fleurs_dir / "audio" / split / filename,
        fleurs_dir / filename,
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]


def load_fleurs_split(fleurs_dir, split: str):
    """Memuat split dari folder bahasa Google FLEURS (mis. data/fleurs/id_id).
    
    Format TSV FLEURS tanpa header:
    col 0: id, col 1: file_name, col 2: raw_transcription, col 3: transcription, ...
    """
    fleurs_dir = Path(fleurs_dir)
    tsv_path = fleurs_dir / f"{split}.tsv"
    items = []
    with open(tsv_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) < 3:
                continue
            fname = row[1].strip()
            # Lewati jika ternyata ada baris header
            if fname in ("file_name", "path", "filename"):
                continue
            # Gunakan raw_transcription (kolom 2) atau normalized transcription (kolom 3)
            sentence = row[2].strip() if row[2].strip() else (row[3].strip() if len(row) > 3 else "")
            if not sentence:
                continue
            audio_path = _resolve_fleurs_audio(fleurs_dir, split, fname)
            items.append({
                "path": audio_path,
                "sentence": sentence,
                "client_id": row[0].strip(),
            })
    return items


def load_cv_split(cv_dir, split: str):
    """cv_dir = folder bahasa Common Voice (berisi train.tsv, clips/, ...)."""
    cv_dir = Path(cv_dir)
    rows = read_tsv(cv_dir / f"{split}.tsv")
    return [
        {"path": cv_dir / "clips" / r["path"], "sentence": r["sentence"], "client_id": r.get("client_id", "")}
        for r in rows
    ]


def load_dataset_split(data_dir, split: str, fmt: str = "auto"):
    """Otomatis mendeteksi dan memuat format Common Voice atau Google FLEURS."""
    d = Path(data_dir)
    if fmt == "fleurs":
        return load_fleurs_split(d, split)
    if fmt == "cv":
        return load_cv_split(d, split)

    # Auto-detect: Common Voice selalu memiliki folder clips/
    if (d / "clips").is_dir():
        return load_cv_split(d, split)
    return load_fleurs_split(d, split)


def load_multi_dataset_split(dirs, split: str, fmt: str = "auto"):
    """Menggabungkan satu atau lebih folder dataset (mis. id_id + en_us)."""
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    combined = []
    for d in dirs:
        combined.extend(load_dataset_split(d, split, fmt=fmt))
    return combined


def load_manifest(manifest, audio_root=None):
    """TSV dengan kolom 'path' dan 'sentence' (untuk rekaman presentasi sendiri)."""
    root = Path(audio_root) if audio_root else Path(manifest).parent
    rows = read_tsv(manifest)
    return [{"path": root / r["path"], "sentence": r["sentence"], "client_id": ""} for r in rows]


def subsample(items, limit, seed: int = 0):
    if not limit or limit >= len(items):
        return items
    return random.Random(seed).sample(items, limit)
