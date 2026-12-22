import importlib
import io
import unittest

from src.presentation_metrics import compute_metrics
from src.scoring import band_score, falling_score, rising_score, score_presentation
from src.text_norm import normalize_text
from src.visual import sanitize_visual
from src.wer import bootstrap_ci, corpus_rate, edit_distance, utt_errors


def make_words(texts, start=0.0, step=0.4, dur=0.3, prob=0.95, gaps=None):
    """Bangun daftar kata sintetis; gaps = {index: detik_jeda_tambahan}."""
    out, t = [], start
    for i, w in enumerate(texts):
        t += (gaps or {}).get(i, 0.0)
        out.append({"word": " " + w, "start": t, "end": t + dur, "probability": prob})
        t += step
    return out


class TestText(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_text("Halo, Dunia!  Anak-anak"), "halo dunia anak anak")
        self.assertEqual(normalize_text("don't"), "dont")
        self.assertEqual(normalize_text(""), "")


class TestWer(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("a b c".split(), "a b c".split()), 0)
        self.assertEqual(edit_distance("a b c".split(), "a x c".split()), 1)   # substitusi
        self.assertEqual(edit_distance("a b c".split(), "a c".split()), 1)     # hapus
        self.assertEqual(edit_distance("a c".split(), "a b c".split()), 1)     # sisip
        self.assertEqual(edit_distance([], "a b".split()), 2)

    def test_corpus_rate(self):
        per = [utt_errors("a b c d", "a b c d"), utt_errors("a b c d", "a x c")]  # 0/4 dan 2/4
        self.assertAlmostEqual(corpus_rate(per), 2 / 8)

    def test_bootstrap(self):
        per = [(1, 10)] * 50 + [(0, 10)] * 50
        lo, hi = bootstrap_ci(per, n_boot=500)
        self.assertLess(lo, 0.05)
        self.assertGreater(hi, 0.05)
        self.assertEqual(bootstrap_ci([]), (0.0, 0.0))


class TestMetrics(unittest.TestCase):
    def test_wpm_and_pauses(self):
        words = make_words(["kata"] * 120, gaps={30: 2.0, 60: 1.5})
        m = compute_metrics(words)
        self.assertEqual(m["n_words"], 120)
        self.assertEqual(m["long_pauses"], 2)
        self.assertGreater(m["wpm"], 100)
        self.assertEqual(m["longest_pause_sec"], 2.1)  

    def test_fillers(self):
        m = compute_metrics(make_words(["saya", "eee", "anu", "kayak", "apa", "namanya", "makan", "eeee"]))
        self.assertEqual(m["hard_fillers"], 3) 
        self.assertEqual(m["soft_fillers"], 2)  

    def test_empty(self):
        self.assertTrue(compute_metrics([])["empty"])
        self.assertIsNone(score_presentation(compute_metrics([]))["total"])


class TestScoring(unittest.TestCase):
    def test_functions(self):
        self.assertEqual(band_score(130, 110, 160, 60, 230), 100)
        self.assertEqual(band_score(60, 110, 160, 60, 230), 0)
        self.assertEqual(band_score(230, 110, 160, 60, 230), 0)
        self.assertEqual(falling_score(0.5, 1, 8), 100)
        self.assertEqual(falling_score(8, 1, 8), 0)
        self.assertEqual(rising_score(0.92, 0.6, 0.92), 100)

    def test_good_beats_bad(self):
        good = compute_metrics(make_words(["kata"] * 150, step=0.42))
        bad = compute_metrics(make_words(["eee", "anu"] * 75, step=0.2, gaps={i: 1.5 for i in range(0, 150, 5)}, prob=0.5))
        self.assertGreater(score_presentation(good)["total"], score_presentation(bad)["total"])

    def test_short_warning(self):
        s = score_presentation(compute_metrics(make_words(["kata"] * 10)))
        self.assertTrue(s["warnings"])


class TestApp(unittest.TestCase):
    def test_analyze_endpoint_with_fake_asr(self):
        appmod = importlib.import_module("app.app")
        words = make_words(["halo", "eee", "semuanya"] * 20)
        appmod.transcribe_audio = lambda path, language="id": ("halo eee semuanya", words, 30.0)
        import os
        client = appmod.app.test_client()
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertEqual(client.post("/analyze", data={}).status_code, 400)
        r = client.post("/analyze", data={"audio": (io.BytesIO(b"x"), "a.webm"), "language": "id"},
                        content_type="multipart/form-data")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertNotIn("feedback", d)              
        self.assertIsNotNone(d["score"]["total"])
        self.assertEqual(client.get("/").status_code, 200)


class TestVisual(unittest.TestCase):
    RAW = {"frames_total": 100, "frames_face": 90, "frames_facing": 72, "head_motion_deg": 2.4}

    def test_sanitize_ok(self):
        import json
        v = sanitize_visual(json.dumps(self.RAW))
        self.assertEqual(v["face_visible_pct"], 90.0)
        self.assertEqual(v["facing_camera_pct"], 72.0)

    def test_sanitize_rejects_bad_input(self):
        import json
        self.assertIsNone(sanitize_visual(None))
        self.assertIsNone(sanitize_visual("bukan json"))
        self.assertIsNone(sanitize_visual(json.dumps({**self.RAW, "frames_total": 5})))       
        self.assertIsNone(sanitize_visual(json.dumps({**self.RAW, "frames_facing": 95})))     
        self.assertIsNone(sanitize_visual(json.dumps({**self.RAW, "frames_face": 101})))    
        self.assertIsNone(sanitize_visual(json.dumps({"frames_total": 100})))                  

    def test_scoring_with_visual(self):
        m = compute_metrics(make_words(["kata"] * 150, step=0.42))
        good = sanitize_visual({"frames_total": 100, "frames_face": 98, "frames_facing": 95, "head_motion_deg": 1})
        bad = sanitize_visual({"frames_total": 100, "frames_face": 50, "frames_facing": 10, "head_motion_deg": 9})
        sg, sb = score_presentation(m, visual=good), score_presentation(m, visual=bad)
        self.assertIn("eye_contact", sg["components"])
        self.assertGreater(sg["total"], sb["total"])
        self.assertAlmostEqual(sum(c["weight"] for c in sg["components"].values()), 1.0)
        self.assertTrue(any("terdeteksi" in w for w in sb["warnings"]))  
        self.assertNotIn("eye_contact", score_presentation(m)["components"])

    def test_endpoint_with_visual(self):
        import json, os
        appmod = importlib.import_module("app.app")
        words = make_words(["halo", "semuanya", "apa", "kabar"] * 20)
        appmod.transcribe_audio = lambda path, language="id": ("halo", words, 30.0)
        client = appmod.app.test_client()
        r = client.post("/analyze", data={"audio": (io.BytesIO(b"x"), "a.webm"), "visual": json.dumps(self.RAW)},
                        content_type="multipart/form-data")
        d = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertTrue(d["visual_used"])
        self.assertIn("eye_contact", d["score"]["components"])
        r2 = client.post("/analyze", data={"audio": (io.BytesIO(b"x"), "a.webm"), "visual": "{rusak"},
                         content_type="multipart/form-data")
        self.assertFalse(r2.get_json()["visual_used"])
        self.assertEqual(client.get("/static/pose.js").status_code, 200)




class TestScratchASR(unittest.TestCase):
    def test_tokenizer_and_model_forward_save_load(self):
        import tempfile, torch, numpy as np
        from src.asr_scratch import CharTokenizer, ScratchCTCASR, ScratchASREngine, extract_log_mel

        tok = CharTokenizer()
        ids = tok.encode("selamat pagi")
        self.assertEqual(tok.decode_ids(ids), "selamat pagi")

        audio = (0.1 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)).astype(np.float32)
        feats = extract_log_mel(audio)
        self.assertEqual(feats.shape[1], 80)

        model = ScratchCTCASR(n_mels=80, vocab_size=tok.vocab_size, hidden_size=32, num_layers=1)
        out = model(feats.unsqueeze(0))
        self.assertEqual(out.shape[0], 1)
        self.assertEqual(out.shape[2], tok.vocab_size)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
            torch.save({
                "state_dict": model.state_dict(),
                "model_config": {"n_mels": 80, "hidden_size": 32, "num_layers": 1},
                "tokenizer": tok.to_dict(),
                "trained_from_scratch": True,
            }, tmp.name)
            engine = ScratchASREngine(tmp.name, device="cpu")
            text, words, dur = engine.transcribe_array(audio)
            self.assertAlmostEqual(dur, 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
