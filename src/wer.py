import numpy as np


def edit_distance(ref, hyp) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def utt_errors(ref_norm: str, hyp_norm: str, unit: str = "word"):
    """Return (jumlah_error, panjang_referensi) untuk satu ucapan."""
    if unit == "word":
        r, h = ref_norm.split(), hyp_norm.split()
    elif unit == "char":
        r, h = list(ref_norm), list(hyp_norm)
    else:
        raise ValueError("unit harus 'word' atau 'char'")
    return edit_distance(r, h), len(r)


def corpus_rate(per_utt) -> float:
    total_err = sum(e for e, _ in per_utt)
    total_n = sum(n for _, n in per_utt)
    return total_err / total_n if total_n else 0.0


def bootstrap_ci(per_utt, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Interval kepercayaan bootstrap (resampling ucapan)."""
    if not per_utt:
        return 0.0, 0.0
    errs = np.array([e for e, _ in per_utt], dtype=float)
    ns = np.array([n for _, n in per_utt], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_utt), size=(n_boot, len(per_utt)))
    rates = errs[idx].sum(axis=1) / np.maximum(ns[idx].sum(axis=1), 1)
    return float(np.quantile(rates, alpha / 2)), float(np.quantile(rates, 1 - alpha / 2))
