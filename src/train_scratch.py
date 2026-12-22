"""Melatih model ASR dari nol (From Scratch) pada Google FLEURS (ID + EN) atau Common Voice."""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .asr_scratch import (
    N_MELS,
    SAMPLE_RATE,
    CharTokenizer,
    ScratchCTCASR,
    extract_log_mel,
    load_audio_mono_16k,
)
from .data_cv import load_dataset_split, load_manifest, subsample
from .text_norm import normalize_text
from .wer import corpus_rate, utt_errors


class SpeechCTCDataset(Dataset):
    """Dataset pasangan Log-Mel Spectrogram dan urutan ID karakter ternormalisasi."""

    def __init__(self, items, tokenizer: CharTokenizer, max_sec: float = 12.0):
        self.items = items
        self.tok = tokenizer
        self.max_samples = int(max_sec * SAMPLE_RATE)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        for attempt in range(5):
            it = self.items[(idx + attempt) % len(self.items)]
            text = normalize_text(it["sentence"])
            target_ids = self.tok.encode(text)
            if not target_ids:
                continue
            try:
                audio = load_audio_mono_16k(it["path"], sr=SAMPLE_RATE)
                if len(audio) > self.max_samples:
                    audio = audio[: self.max_samples]
                feats = extract_log_mel(audio)  # (T, n_mels)
                return feats, torch.tensor(target_ids, dtype=torch.long), text
            except Exception:
                continue
        raise RuntimeError(
            f"Gagal memuat audio valid setelah 5 percobaan. Cek path contoh: {self.items[idx]['path']}"
        )


def collate_ctc(batch):
    feats_list, targets_list, texts = zip(*batch)
    feat_lengths = torch.tensor([f.shape[0] for f in feats_list], dtype=torch.long)
    max_t = int(feat_lengths.max().item())
    n_mels = feats_list[0].shape[1]

    padded_feats = torch.zeros(len(batch), max_t, n_mels, dtype=torch.float32)
    for i, f in enumerate(feats_list):
        padded_feats[i, : f.shape[0]] = f

    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets = torch.cat(targets_list)
    return padded_feats, feat_lengths, targets, target_lengths, list(texts)


@torch.inference_mode()
def evaluate_split(model: ScratchCTCASR, loader: DataLoader, tokenizer: CharTokenizer, device: torch.device):
    model.eval()
    per_word, per_char = [], []
    for feats, feat_lens, _, _, refs in loader:
        feats = feats.to(device)
        log_probs = model(feats).cpu()
        out_lens = model.output_lengths(feat_lens)
        for i, ref in enumerate(refs):
            lp = log_probs[i, : out_lens[i]]
            pred_ids = lp.argmax(dim=-1).tolist()
            hyp = normalize_text(tokenizer.decode_ids(pred_ids))
            if not ref:
                continue
            per_word.append(utt_errors(ref, hyp, "word"))
            per_char.append(utt_errors(ref, hyp, "char"))
    return corpus_rate(per_word) * 100, corpus_rate(per_char) * 100


def main():
    ap = argparse.ArgumentParser(description="Training ASR From Scratch (Conv2D + BiGRU + CTC)")
    ap.add_argument(
        "--fleurs-dirs",
        nargs="+",
        help="Satu atau lebih folder bahasa Google FLEURS, mis: data/fleurs/id_id data/fleurs/en_us",
    )
    ap.add_argument(
        "--cv-dir",
        nargs="+",
        help="Alternatif: satu atau lebih folder bahasa Common Voice (berisi train.tsv, dev.tsv, clips/)",
    )
    ap.add_argument("--manifest", help="Alternatif: manifest.tsv buatan sendiri")
    ap.add_argument("--audio-root", help="Folder root audio jika memakai --manifest")
    ap.add_argument("--out", default="models/asr_scratch_id.pt", help="Path file checkpoint output (.pt)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--num-layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--max-sec", type=float, default=12.0)
    ap.add_argument("--train-limit", type=int, default=0, help="Batas sampel latih per bahasa (0 = semua)")
    ap.add_argument("--dev-limit", type=int, default=0, help="Batas sampel validasi per bahasa (0 = semua)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_items, dev_items = [], []
    dataset_sources = []

    if args.fleurs_dirs:
        for d in args.fleurs_dirs:
            tr = subsample(load_dataset_split(d, "train", fmt="fleurs"), args.train_limit, args.seed)
            dv = subsample(load_dataset_split(d, "dev", fmt="fleurs"), args.dev_limit, args.seed)
            print(f"[FLEURS] {d}: train={len(tr)}, dev={len(dv)}")
            train_items.extend(tr)
            dev_items.extend(dv)
            dataset_sources.append(f"fleurs:{Path(d).name}")
    elif args.cv_dir:
        for d in args.cv_dir:
            tr = subsample(load_dataset_split(d, "train", fmt="cv"), args.train_limit, args.seed)
            dv = subsample(load_dataset_split(d, "dev", fmt="cv"), args.dev_limit, args.seed)
            print(f"[CommonVoice] {d}: train={len(tr)}, dev={len(dv)}")
            train_items.extend(tr)
            dev_items.extend(dv)
            dataset_sources.append(f"cv:{Path(d).name}")
    elif args.manifest:
        all_items = load_manifest(args.manifest, args.audio_root)
        random.Random(args.seed).shuffle(all_items)
        split_idx = max(1, int(0.85 * len(all_items)))
        train_items = subsample(all_items[:split_idx], args.train_limit, args.seed)
        dev_items = subsample(all_items[split_idx:], args.dev_limit, args.seed)
        dataset_sources.append(f"manifest:{Path(args.manifest).name}")
    else:
        ap.error("Wajib mengisi --fleurs-dirs, --cv-dir, atau --manifest")

    random.Random(args.seed).shuffle(train_items)

    print(f"Perangkat: {device} | Total data latih: {len(train_items)} | Total data dev: {len(dev_items)}")
    print("Inisialisasi bobot acak (TANPA pre-trained model).")

    tokenizer = CharTokenizer()
    train_ds = SpeechCTCDataset(train_items, tokenizer, max_sec=args.max_sec)
    dev_ds = SpeechCTCDataset(dev_items, tokenizer, max_sec=args.max_sec)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_ctc)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_ctc)

    model = ScratchCTCASR(
        n_mels=N_MELS,
        vocab_size=tokenizer.vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    ctc_loss = nn.CTCLoss(blank=tokenizer.blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_cer = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        steps = 0

        for feats, feat_lens, targets, target_lens, _ in train_loader:
            feats = feats.to(device)
            targets = targets.to(device)
            log_probs = model(feats)                     # (B, T', V)
            in_lens = model.output_lengths(feat_lens)

            loss = ctc_loss(log_probs.transpose(0, 1), targets, in_lens, target_lens)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running_loss += float(loss.item())
            steps += 1

        avg_loss = running_loss / max(steps, 1)
        dev_wer, dev_cer = evaluate_split(model, dev_loader, tokenizer, device)
        scheduler.step(dev_cer)
        elapsed = time.time() - t0

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {avg_loss:.4f} | "
              f"Dev WER: {dev_wer:.2f}% | Dev CER: {dev_cer:.2f}% | {elapsed:.1f}s")
        history.append({"epoch": epoch, "loss": round(avg_loss, 4),
                        "dev_wer": round(dev_wer, 2), "dev_cer": round(dev_cer, 2)})

        if dev_cer <= best_cer:
            best_cer = dev_cer
            torch.save({
                "state_dict": model.state_dict(),
                "model_config": {
                    "n_mels": N_MELS,
                    "hidden_size": args.hidden_size,
                    "num_layers": args.num_layers,
                },
                "tokenizer": tokenizer.to_dict(),
                "datasets": dataset_sources,
                "best_dev_cer": round(best_cer, 2),
                "trained_from_scratch": True,
            }, out_path)

    info_path = out_path.with_suffix(".json")
    info_path.write_text(json.dumps({
        "trained_from_scratch": True,
        "architecture": "Conv2D-Subsampling + BiGRU + CTC",
        "datasets": dataset_sources,
        "epochs": args.epochs,
        "train_utterances": len(train_items),
        "best_dev_cer": round(best_cer, 2),
        "history": history,
    }, indent=2), encoding="utf-8")
    print(f"Selesai! Checkpoint terbaik (Dev CER {best_cer:.2f}%) tersimpan di: {out_path}")


if __name__ == "__main__":
    main()
