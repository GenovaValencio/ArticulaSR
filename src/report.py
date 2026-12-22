import json
from pathlib import Path


def main(results_dir="results"):
    files = sorted(Path(results_dir).glob("*_metrics.json"))
    if not files:
        raise SystemExit("Belum ada *_metrics.json di folder results/. Jalankan src.eval_asr dulu.")
    ms = [json.loads(f.read_text(encoding="utf-8")) for f in files]

    lines = ["| Run | Model | Dataset | N ucapan | WER % (CI95) | CER % (CI95) | RTF |",
             "|---|---|---|---|---|---|---|"]
    for m in ms:
        lines.append(
            f"| {m['name']} | {m['model']} | {m['dataset']} | {m['n_utterances']} | "
            f"{m['wer']} ({m['wer_ci95'][0]}-{m['wer_ci95'][1]}) | "
            f"{m['cer']} ({m['cer_ci95'][0]}-{m['cer_ci95'][1]}) | {m['real_time_factor']} |"
        )
    md = "\n".join(lines)
    Path(results_dir, "summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [m["name"] for m in ms]
        wer = [m["wer"] for m in ms]
        err = [[m["wer"] - m["wer_ci95"][0] for m in ms], [m["wer_ci95"][1] - m["wer"] for m in ms]]
        fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(ms)), 4))
        ax.bar(names, wer, yerr=err, capsize=5)
        ax.set_ylabel("WER (%)  - makin rendah makin baik")
        ax.set_title("Perbandingan WER (error bar = CI 95% bootstrap)")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        fig.savefig(Path(results_dir, "wer_comparison.png"), dpi=150)
        print("\nGrafik: results/wer_comparison.png")
    except ImportError:
        print("\n(matplotlib belum terpasang, grafik dilewati)")


if __name__ == "__main__":
    main()
