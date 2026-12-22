import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from .asr_scratch import SAMPLE_RATE, ScratchASREngine, load_audio_mono_16k
from .data_cv import load_manifest, load_multi_dataset_split, subsample
from .text_norm import normalize_text
from .wer import bootstrap_ci, corpus_rate, utt_errors


def clean(s: str) -> str:
    return s.replace("\t", " ").replace("\n", " ").replace("\r", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path checkpoint .pt hasil src.train_scratch")
    ap.add_argument("--name", required=True, help="nama run, dipakai untuk nama file hasil")
    ap.add_argument("--fleurs-dirs", nargs="+", help="satu atau lebih folder bahasa Google FLEURS")
    ap.add_argument("--cv-dir", nargs="+", help="satu atau lebih folder bahasa Common Voice")
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest")
    ap.add_argument("--audio-root")
    ap.add_argument("--limit", type=int, default=500, help="jumlah ucapan (0 = semua)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    if args.manifest:
        items = load_manifest(args.manifest, args.audio_root)
        dataset_name = f"manifest:{Path(args.manifest).name}"
    elif args.fleurs_dirs:
        items = load_multi_dataset_split(args.fleurs_dirs, args.split, fmt="fleurs")
        names = "+".join(Path(d).name for d in args.fleurs_dirs)
        dataset_name = f"fleurs:{names}/{args.split}"
    elif args.cv_dir:
        items = load_multi_dataset_split(args.cv_dir, args.split, fmt="cv")
        names = "+".join(Path(d).name for d in args.cv_dir)
        dataset_name = f"common_voice:{names}/{args.split}"
    else:
        ap.error("isi --fleurs-dirs, --cv-dir, atau --manifest")

    items = subsample(items, args.limit, args.seed)
    print(f"Mengevaluasi {len(items)} ucapan dari {dataset_name} dengan model '{args.model}'")

    engine = ScratchASREngine(args.model, device=args.device)

    rows, per_word, per_char = [], [], []
    audio_sec, t0 = 0.0, time.time()
    for k, it in enumerate(items, 1):
        try:
            audio = load_audio_mono_16k(str(it["path"]), sr=SAMPLE_RATE)
        except Exception as e:
            print(f"[skip] {it['path']}: {e}")
            continue
        audio_sec += len(audio) / SAMPLE_RATE
        hyp, _, _ = engine.transcribe_array(audio)
        ref_n, hyp_n = normalize_text(it["sentence"]), normalize_text(hyp)
        if not ref_n:
            continue
        we, wn = utt_errors(ref_n, hyp_n, "word")
        ce, cn = utt_errors(ref_n, hyp_n, "char")
        per_word.append((we, wn))
        per_char.append((ce, cn))
        rows.append({
            "path": str(it["path"]), "ref": clean(it["sentence"]), "hyp": clean(hyp),
            "ref_norm": ref_n, "hyp_norm": hyp_n,
            "word_errors": we, "ref_words": wn, "utt_wer": round(we / max(wn, 1), 4),
        })
        if k % 25 == 0:
            print(f"  {k}/{len(items)}  WER sementara = {corpus_rate(per_word) * 100:.2f}%")

    elapsed = time.time() - t0
    if not rows:
        raise SystemExit("Tidak ada ucapan yang berhasil diproses.")
    w_lo, w_hi = bootstrap_ci(per_word, seed=args.seed)
    c_lo, c_hi = bootstrap_ci(per_char, seed=args.seed)
    metrics = {
        "name": args.name, "model": args.model, "dataset": dataset_name,
        "trained_from_scratch": True,
        "n_utterances": len(rows), "n_ref_words": sum(n for _, n in per_word),
        "wer": round(corpus_rate(per_word) * 100, 2),
        "wer_ci95": [round(w_lo * 100, 2), round(w_hi * 100, 2)],
        "cer": round(corpus_rate(per_char) * 100, 2),
        "cer_ci95": [round(c_lo * 100, 2), round(c_hi * 100, 2)],
        "real_time_factor": round(elapsed / max(audio_sec, 1e-9), 3),
        "settings": {"device": args.device, "decoding": "greedy_ctc", "seed": args.seed},
        "date": datetime.now().isoformat(timespec="seconds"),
    }

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out / f"{args.name}_predictions.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    worst = sorted(rows, key=lambda r: (r["utt_wer"], r["ref_words"]), reverse=True)[:20]
    with open(out / f"{args.name}_worst20.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(worst)

    print("\n=== HASIL ===")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
