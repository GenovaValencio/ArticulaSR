import threading
import time
import unittest

import numpy as np

from src.align import align_free_end, script_metrics, words_of
from src.live import FRAME, LiveManager, LiveSession, LiveTranscriber, SR
from src.presentation_metrics import compute_metrics
from src.scoring import score_presentation


def pcm(seconds, amp=0.0, freq=220):
    """Audio int16 sintetis: amp=0 -> hening, amp>0 -> nada (dianggap 'ucapan' oleh VAD energi)."""
    t = np.arange(int(seconds * SR)) / SR
    x = amp * np.sin(2 * np.pi * freq * t) if amp else np.zeros_like(t)
    return (x * 32767).astype("<i2").tobytes()


class TestAlign(unittest.TestCase):
    def ops(self, ref, hyp):
        o, c = align_free_end(words_of(ref), words_of(hyp))
        return [x[0] for x in o], c

    def test_perfect(self):
        self.assertEqual(self.ops("saya makan nasi", "saya makan nasi"), (["ok", "ok", "ok"], 3))

    def test_substitution(self):
        self.assertEqual(self.ops("saya makan nasi", "saya makan nasib"), (["ok", "ok", "sub"], 3))

    def test_deletion(self):
        self.assertEqual(self.ops("saya makan nasi goreng", "saya nasi goreng"), (["ok", "del", "ok", "ok"], 4))

    def test_insertion(self):
        self.assertEqual(self.ops("saya makan", "saya sudah makan"), (["ok", "ins", "ok"], 2))

    def test_free_end_not_said_yet(self):
        self.assertEqual(self.ops("saya makan nasi goreng enak sekali", "saya makan nasi"), (["ok", "ok", "ok"], 3))

    def test_empty_hyp(self):
        self.assertEqual(self.ops("saya makan", ""), ([], 0))

    def test_script_metrics(self):
        m = script_metrics("Saya makan nasi goreng, enak sekali!", "saya makan nasi enak sekali")
        self.assertEqual((m["substitutions"], m["deletions"], m["insertions"]), (0, 1, 0))
        self.assertEqual(m["covered_words"], 6)
        self.assertAlmostEqual(m["wer_pct"], 16.7, places=1)
        self.assertIsNone(script_metrics("", "apa saja"))


class TestScoringScript(unittest.TestCase):
    def setUp(self):
        words = [{"word": "kata", "start": i * 0.42, "end": i * 0.42 + 0.3, "probability": 0.95} for i in range(150)]
        self.m = compute_metrics(words)

    def test_script_component_and_weights(self):
        good = {"script_words": 50, "covered_words": 50, "coverage_pct": 100.0, "substitutions": 1,
                "deletions": 0, "insertions": 0, "wer_pct": 2.0}
        bad = {**good, "substitutions": 12, "deletions": 10, "insertions": 3, "wer_pct": 50.0}
        sg, sb = score_presentation(self.m, script=good), score_presentation(self.m, script=bad)
        self.assertIn("script_accuracy", sg["components"])
        self.assertGreater(sg["total"], sb["total"])
        self.assertAlmostEqual(sum(c["weight"] for c in sg["components"].values()), 1.0)

    def test_script_too_short_ignored(self):
        s = {"script_words": 30, "covered_words": 4, "coverage_pct": 13.3, "substitutions": 0,
             "deletions": 0, "insertions": 0, "wer_pct": 0.0}
        r = score_presentation(self.m, script=s)
        self.assertNotIn("script_accuracy", r["components"])
        self.assertTrue(any("Naskah" in w for w in r["warnings"]))

    def test_all_components_weights_sum_to_one(self):
        v = {"frames_total": 100, "face_visible_pct": 95.0, "facing_camera_pct": 80.0, "head_motion_deg": 1.0}
        s = {"script_words": 50, "covered_words": 50, "coverage_pct": 100.0, "wer_pct": 5.0}
        r = score_presentation(self.m, visual=v, script=s)
        self.assertEqual(len(r["components"]), 6)
        self.assertAlmostEqual(sum(c["weight"] for c in r["components"].values()), 1.0)


class TestLiveTranscriber(unittest.TestCase):
    def make(self, fn=None, **kw):
        self.calls = []

        def default(audio):
            self.calls.append(len(audio) / SR)
            return "halo semuanya"

        return LiveTranscriber(fn or default, **kw)

    def test_silence_only_no_events_and_buffer_trimmed(self):
        lt = self.make()
        for _ in range(5):
            lt.feed(pcm(1.0))
            self.assertEqual(lt.step(), [])
        self.assertEqual(self.calls, [])                   
        self.assertLess(len(lt._buf) / SR, 2.0)               

    def test_partial_then_final(self):
        lt = self.make(partial_every=1.0, silence_end=0.6)
        lt.feed(pcm(0.3))                                    
        lt.feed(pcm(1.6, amp=0.1))                           
        ev = lt.step()
        self.assertEqual([e["type"] for e in ev], ["partial"])
        self.assertEqual(ev[0]["text"], "halo semuanya")
        lt.feed(pcm(0.8))                                
        ev = lt.step()
        self.assertEqual([e["type"] for e in ev], ["final"])
        self.assertAlmostEqual(ev[0]["audio_start"], 0.3, delta=0.05)
        self.assertAlmostEqual(ev[0]["audio_end"], 1.9, delta=0.05)
        self.assertLess(len(lt._buf), FRAME * 5)             

    def test_forced_final_at_max_segment(self):
        lt = self.make(max_segment=3.0, partial_every=100)
        lt.feed(pcm(3.2, amp=0.1))
        self.assertEqual([e["type"] for e in lt.step()], ["final"])

    def test_audio_arriving_during_transcription_is_kept(self):
        holder = {}

        def slow(audio):
            holder["lt"].feed(pcm(1.0, amp=0.1))          
            return "teks"

        lt = self.make(fn=slow, silence_end=0.5)
        holder["lt"] = lt
        lt.feed(pcm(1.0, amp=0.1))
        lt.feed(pcm(0.7))
        self.assertEqual([e["type"] for e in lt.step()], ["final"])
        self.assertAlmostEqual(len(lt._buf) / SR, 1.0, delta=0.01)  

    def test_flush_finalizes_remaining(self):
        lt = self.make(partial_every=100)
        lt.feed(pcm(1.0, amp=0.1))
        self.assertEqual(lt.step(), [])                      
        self.assertEqual([e["type"] for e in lt.flush()], ["final"])

    def test_buffer_cap_drops_oldest(self):
        lt = self.make(max_buffer=5.0)
        lt.feed(pcm(8.0, amp=0.1))
        self.assertAlmostEqual(len(lt._buf) / SR, 5.0, delta=0.01)
        self.assertAlmostEqual(lt.dropped_seconds, 3.0, delta=0.01)

    def test_empty_text_gives_no_event(self):
        lt = self.make(fn=lambda a: "   ", silence_end=0.5)
        lt.feed(pcm(1.0, amp=0.1)); lt.feed(pcm(0.7))
        self.assertEqual(lt.step(), [])


class TestLiveSession(unittest.TestCase):
    def test_session_lifecycle(self):
        events = []
        mgr = LiveManager()
        mgr.start("s1", lambda a: "halo dunia", events.append, prepare=lambda: None)
        mgr.feed("s1", pcm(1.2, amp=0.1))
        mgr.feed("s1", pcm(1.0))
        deadline = time.time() + 5
        while time.time() < deadline and not any(e["type"] == "final" for e in events):
            time.sleep(0.1)
        mgr.feed("s1", b"")                                  
        mgr.stop("s1")
        types = [e["type"] for e in events]
        self.assertEqual(types[:2], ["loading", "ready"])
        self.assertIn("final", types)
        self.assertEqual(types[-1], "stopped")
        mgr.stop("tidak-ada")                       

    def test_asr_error_does_not_kill_session(self):
        events = []

        def boom(audio):
            raise RuntimeError("model rusak")

        s = LiveSession(boom, events.append, silence_end=0.3)
        s.start()
        s.feed(pcm(0.8, amp=0.1)); s.feed(pcm(0.6))
        deadline = time.time() + 5
        while time.time() < deadline and not any(e["type"] == "error" for e in events):
            time.sleep(0.1)
        s.stop()
        self.assertTrue(any(e["type"] == "error" and "model rusak" in e["message"] for e in events))
        self.assertEqual(events[-1]["type"], "stopped")


class TestEndpointScript(unittest.TestCase):
    def test_analyze_with_script(self):
        import importlib, io, os
        appmod = importlib.import_module("app.app")
        text = "selamat pagi semuanya hari ini saya akan menjelaskan proyek kami dengan sangat jelas"
        words = [{"word": w, "start": i * 0.42, "end": i * 0.42 + 0.3, "probability": 0.95}
                 for i, w in enumerate((text.split() * 10))]
        appmod.transcribe_audio = lambda path, language="id": (text, words, 30.0)
        client = appmod.app.test_client()
        script = "Selamat pagi semuanya, hari ini saya akan menjelaskan proyek kami dengan jelas."  
        r = client.post("/analyze", data={"audio": (io.BytesIO(b"x"), "a.webm"), "script": script},
                        content_type="multipart/form-data")
        d = r.get_json()
        self.assertEqual(r.status_code, 200)
        self.assertTrue(d["script_used"])
        sc = d["metrics"]["script"]
        self.assertEqual((sc["substitutions"], sc["deletions"], sc["insertions"]), (0, 0, 1))  
        self.assertIn("script_accuracy", d["score"]["components"])
        # tanpa naskah -> komponen tidak ada
        r2 = client.post("/analyze", data={"audio": (io.BytesIO(b"x"), "a.webm")}, content_type="multipart/form-data")
        self.assertFalse(r2.get_json()["script_used"])
        self.assertEqual(client.get("/health").get_json()["live_model"], appmod.LIVE_ASR_MODEL)


if __name__ == "__main__":
    unittest.main()
