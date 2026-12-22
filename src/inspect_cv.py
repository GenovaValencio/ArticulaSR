import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from .data_cv import load_dataset_split, read_tsv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fleurs-dir", help="Folder bahasa Google FLEURS (mis. data/fleurs/id_id)")
    ap.add_argument("--cv-dir", help="Folder bahasa Common Voice")
    ap.add_argument("--out", default="results/dataset_stats.json")
    args = ap.parse_args()

    if args.fleurs_dir:
        target_dir = Path(args.fleurs_dir)
        fmt = "fleurs"
    elif args.cv_dir:
        target_dir = Path(args.cv_dir)
        fmt = "cv"
    else:
        ap.error("Isi --fleurs-dir atau --cv-dir")

    stats, speakers, sentences = {}, {}, {}
    for split in ["train", "dev", "test"]:
        f = target_dir / f"{split}.tsv"
        if not f.exists():
            print(f"[!] {f} tidak ditemukan, dilewati")
            continue
        items = load_dataset_split(target_dir, split, fmt=fmt)
        lens = np.array([len(it["sentence"].split()) for it in items]) if items else np.array([0])
        speakers[split] = {it["client_id"] for it in items if it.get("client_id")}
        sentences[split] = {it["sentence"].strip().lower() for it in items}
        s = {
            "clips": len(items),
            "speakers_or_ids": len(speakers[split]),
            "words_per_sentence_mean": round(float(lens.mean()), 2),
            "words_per_sentence_p50": float(np.median(lens)),
            "words_per_sentence_p95": float(np.quantile(lens, 0.95)),
        }
        if fmt == "cv":
            rows = read_tsv(f)
            for col in ("gender", "age", "accents"):
                if rows and col in rows[0]:
                    s[col] = dict(Counter(r[col] or "(kosong)" for r in rows).most_common(8))
        stats[split] = s

    dur_file = target_dir / "clip_durations.tsv"
    if dur_file.exists():
        d = read_tsv(dur_file)
        if d:
            key = [k for k in d[0].keys() if k.startswith("duration")][0]
            stats["total_hours_all_clips"] = round(sum(float(r[key]) for r in d) / 1000 / 3600, 2)

    leak = {}
    names = list(speakers)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            leak[f"id_overlap_{a}_{b}"] = len(speakers[a] & speakers[b])
            leak[f"sentence_overlap_{a}_{b}"] = len(sentences[a] & sentences[b])
    stats["leakage_check"] = leak

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
