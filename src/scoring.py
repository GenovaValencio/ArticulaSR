import copy

DEFAULT_CONFIG = {
    "weights": {"pace": 0.30, "fillers": 0.25, "pauses": 0.20, "clarity": 0.25},
    # dipakai jika kamera aktif dan data visual valid
    "weights_visual": {"pace": 0.25, "fillers": 0.20, "pauses": 0.15, "clarity": 0.20, "eye_contact": 0.20},
    "eye_contact": {"bad": 30.0, "good": 80.0},           # % frame kepala menghadap kamera
    "pace": {"ideal": (110, 160), "zero": (60, 230)},     # kata per menit
    "fillers": {"good": 1.0, "bad": 8.0},                 # filler per 100 kata
    "pauses": {"good": 1.0, "bad": 6.0},                  # jeda panjang per menit
    "clarity": {"bad": 0.60, "good": 0.92},               # rata-rata confidence ASR
    # ketepatan terhadap naskah (WER terhadap naskah; hanya bila pengguna mengisi naskah)
    "script": {"good": 10.0, "bad": 50.0, "weight": 0.20, "min_covered": 10, "min_coverage_pct": 80.0},
    "min_words": 30,
}


def _clamp(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, x))


def band_score(x, ideal_lo, ideal_hi, zero_lo, zero_hi):
    if ideal_lo <= x <= ideal_hi:
        return 100.0
    if x < ideal_lo:
        return _clamp(100 * (x - zero_lo) / (ideal_lo - zero_lo))
    return _clamp(100 * (zero_hi - x) / (zero_hi - ideal_hi))


def falling_score(x, good, bad):
    """100 jika x <= good, 0 jika x >= bad, linear di antaranya."""
    return _clamp(100 * (bad - x) / (bad - good))


def rising_score(x, bad, good):
    """0 jika x <= bad, 100 jika x >= good, linear di antaranya."""
    return _clamp(100 * (x - bad) / (good - bad))


def grade(total):
    if total >= 85:
        return "Sangat baik"
    if total >= 70:
        return "Baik"
    if total >= 55:
        return "Cukup"
    return "Perlu banyak latihan"


def score_presentation(m, cfg=None, visual=None, script=None):
    cfg = copy.deepcopy(cfg or DEFAULT_CONFIG)
    warnings = []
    if m.get("empty") or m.get("n_words", 0) == 0:
        return {"total": None, "grade": "Tidak ada ucapan terdeteksi", "components": {},
                "warnings": ["Tidak ada kata yang terdeteksi."]}
    if m["n_words"] < cfg["min_words"]:
        warnings.append(f"Rekaman sangat pendek ({m['n_words']} kata); skor kurang dapat diandalkan.")

    pc, fc, uc, cc = cfg["pace"], cfg["fillers"], cfg["pauses"], cfg["clarity"]
    comps = {
        "pace": {
            "score": band_score(m["wpm"], *pc["ideal"], *pc["zero"]),
            "value": m["wpm"], "unit": "kata/menit",
            "target": f"{pc['ideal'][0]}-{pc['ideal'][1]} kata/menit",
        },
        "fillers": {
            "score": falling_score(m["filler_per_100_words"], fc["good"], fc["bad"]),
            "value": m["filler_per_100_words"], "unit": "filler/100 kata",
            "target": f"<= {fc['good']} filler per 100 kata",
        },
        "pauses": {
            "score": falling_score(m["long_pauses_per_min"], uc["good"], uc["bad"]),
            "value": m["long_pauses_per_min"], "unit": "jeda panjang/menit",
            "target": f"<= {uc['good']} jeda panjang per menit",
        },
        "clarity": {
            "score": rising_score(m["mean_confidence"], cc["bad"], cc["good"]),
            "value": m["mean_confidence"], "unit": "confidence ASR (proksi)",
            "target": f">= {cc['good']}",
        },
    }
    weights = cfg["weights"]
    if visual:
        ec = cfg["eye_contact"]
        comps["eye_contact"] = {
            "score": rising_score(visual["facing_camera_pct"], ec["bad"], ec["good"]),
            "value": visual["facing_camera_pct"], "unit": "% menghadap kamera (proksi)",
            "target": f">= {ec['good']:.0f}%",
        }
        weights = cfg["weights_visual"]
        if visual["face_visible_pct"] < 60:
            warnings.append(f"Wajah hanya terdeteksi {visual['face_visible_pct']}% waktu; "
                            "periksa pencahayaan dan posisi kamera.")
    if script:
        sc = cfg["script"]
        if script.get("covered_words", 0) >= sc["min_covered"] and script.get("wer_pct") is not None:
            comps["script_accuracy"] = {
                "score": falling_score(script["wer_pct"], sc["good"], sc["bad"]),
                "value": script["wer_pct"], "unit": "% kata salah/terlewat/tambahan",
                "target": f"<= {sc['good']:.0f}%",
            }
            weights = {k: v * (1 - sc["weight"]) for k, v in weights.items()}
            weights["script_accuracy"] = sc["weight"]
            if script["coverage_pct"] < sc["min_coverage_pct"]:
                warnings.append(f"Hanya {script['coverage_pct']}% naskah yang terbaca; "
                                "penilaian ketepatan naskah hanya mencakup bagian itu.")
        else:
            warnings.append(f"Naskah diisi, tetapi kurang dari {sc['min_covered']} kata naskah yang terbaca; "
                            "ketepatan naskah tidak dinilai.")
    total = 0.0
    for name, c in comps.items():
        c["weight"] = weights[name]
        c["score"] = round(c["score"], 1)
        total += c["score"] * c["weight"]
    total = round(total, 1)
    return {"total": total, "grade": grade(total), "components": comps, "warnings": warnings}
