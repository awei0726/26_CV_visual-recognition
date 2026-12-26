"""Run from the repository root. No webcam or GRID recordings needed."""

import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from server import PREVIEW, Session, load_model
from live_demo.adapt import (
    ADABN_BLEND,
    MIN_SHOTS,
    POISON_CTC_LOSS,
    REPLAY_LIMIT,
    SHADOW_MIN,
    Personal,
    Prediction,
    calibrate_visual,
)
from live_demo.capture import (
    Endpoint,
    Frame,
    aligned_rois,
    sample_clip,
    stabilize_exposure,
    track_with_quality,
)
from student.tf4_utils import GridCorrector

GOOD = "SET GREEN AT V FIVE SOON"
BAD = "SET BLUE AT V FIVE SOON"


def label(i):
    return f"SET GREEN AT {chr(65 + i)} FIVE SOON"


def frame(i, *, active=True, good=True, val=None, ms=None):
    fill = (120 + (i % 5)) if val is None else val
    return Frame(
        ms=(i * 40) if ms is None else ms,
        gray=np.full((88, 88), fill, dtype=np.uint8),
        points=np.zeros((28, 2), dtype=np.float32),
        motion=np.array([0.05 * (i % 2) if active else 0, 0, 0, 0]),
        good=good,
    )


class CaptureTests(unittest.TestCase):
    @patch(
        "live_demo.capture.aligned_rois",
        side_effect=lambda frames: np.stack([f.gray for f in frames]),
    )
    def test_interpolation_low_fps_and_rejection(self, _align):
        frames = [frame(i, val=i % 256) for i in range(75)]
        for bad in (
            frames[:30],
            frames[10:],
            frames[:45] + frames[54:],
            frames[:12] + frames[11:],
            [frame(i, active=False) for i in range(75)],
        ):
            self.assertIsNone(sample_clip(bad)[0])
        # Low-FPS (12.5 FPS -> 38 frames over 3s) decodes cleanly but is not trainable.
        low_fps = [frame(i, ms=i * 80, val=120) for i in range(38)]
        low_clip, low_hint = sample_clip(low_fps)
        self.assertIsNone(low_hint)
        self.assertEqual(low_clip.roi.shape, (75, 88, 88))
        self.assertFalse(low_clip.trainable)

        # Steady clip with 1-in-5 dropped frames interpolates accurately and stays trainable.
        steady = [frame(i, val=100 + (i % 6)) for i in range(75)]
        clip, hint = sample_clip([f for i, f in enumerate(steady) if i % 5 != 2])
        self.assertIsNone(hint)
        self.assertTrue(clip.trainable)

        soft, _ = sample_clip([frame(i, good=False, val=120) for i in range(75)])
        self.assertFalse(soft.trainable)
        slow, _ = sample_clip([frame(i, val=120) for i in range(90)], 3600)
        self.assertEqual(slow.roi.shape, (75, 88, 88))
        self.assertTrue(slow.trainable)
        short, _ = sample_clip(
            [frame(i, val=120 + (i % 4)) for i in range(60)], free=True
        )
        self.assertFalse(short.trainable)
        self.assertEqual(short.roi.shape, (75, 88, 88))

    def test_exposure_stabilization_gated(self):
        rng = np.random.default_rng(7)
        base = rng.integers(90, 150, (75, 88, 88), dtype=np.uint8)
        # Steady clip passes untouched.
        np.testing.assert_array_equal(stabilize_exposure(base), base)
        # Strong mid-clip AE ramp (ptp > 12) is flattened back to steady frame means.
        ramp = np.linspace(0.55, 1.45, 75, dtype=np.float32)[:, None, None]
        drifted = np.clip(base.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
        fixed = stabilize_exposure(drifted)
        self.assertGreater(float(np.ptp(drifted.mean(axis=(1, 2)))), 40.0)
        self.assertLess(float(np.ptp(fixed.mean(axis=(1, 2)))), 6.0)

    def test_track_with_quality_color_and_issues(self):
        img = np.full((480, 640, 3), 20, dtype=np.uint8)  # dark flat color frame
        jpg = cv2.imencode(".jpg", img)[1].tobytes()
        empty_mesh = SimpleNamespace(
            process=lambda _rgb: SimpleNamespace(multi_face_landmarks=None)
        )
        obs, hint, quality = track_with_quality(empty_mesh, jpg, 0)
        self.assertIsNone(obs)
        self.assertTrue(hint)
        self.assertFalse(quality["ok"])
        self.assertIn("no_face", quality["issues"])
        self.assertIsNone(quality["mouth_box"])

        # Synthetic landmarks centered on the dark blurred frame.
        lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
        # Outer eye corners (33, 263) separated by 96px, slightly tilted by ~20 deg
        lms[33] = SimpleNamespace(x=0.40, y=0.38)
        lms[263] = SimpleNamespace(x=0.55, y=0.45)
        lms[1] = SimpleNamespace(x=0.475, y=0.50)
        for idx in (
            61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
            78, 82, 13, 312, 308, 317, 14, 87, 197, 2, 133, 362,
        ):
            lms[idx] = SimpleNamespace(x=0.45 + (idx % 5) * 0.015, y=0.62 + (idx % 3) * 0.015)
        mesh = SimpleNamespace(
            process=lambda _rgb: SimpleNamespace(
                multi_face_landmarks=[SimpleNamespace(landmark=lms)]
            )
        )
        obs, hint, quality = track_with_quality(mesh, jpg, 40)
        self.assertIsNotNone(obs)
        self.assertFalse(obs.good)
        self.assertFalse(quality["ok"])
        self.assertIn("too_dark", quality["issues"])
        self.assertIn("roll", quality["issues"])
        self.assertIn("blurry", quality["issues"])
        self.assertEqual(len(quality["mouth_box"]), 4)

    def test_aligned_rois_centroid_smoothing_handles_jitter(self):
        rng = np.random.default_rng(11)
        img = np.zeros((256, 256), dtype=np.uint8)
        cv2.circle(img, (128, 176), 24, 200, -1)
        base_pts = np.zeros((28, 2), dtype=np.float32)
        base_pts[:8] = np.array(
            [[128, 110], [128, 140], [91, 110], [112, 110], [144, 110], [165, 110], [105, 176], [151, 176]],
            dtype=np.float32,
        )
        base_pts[8:] = np.array([[128, 176]], dtype=np.float32)
        frames = [
            Frame(
                ms=i * 40,
                gray=img,
                points=base_pts + rng.normal(0.0, 2.0, (1, 2)).astype(np.float32),
                motion=np.zeros(4, dtype=np.float32),
                good=True,
            )
            for i in range(15)
        ]
        rois = aligned_rois(frames)
        self.assertEqual(rois.shape, (15, 88, 88))

    def test_endpoint_submits_once_and_resets_on_gap(self):
        cut = Endpoint()
        results = []
        for i in range(160):
            f = frame(i, active=20 <= i < 65)
            out = cut.step(f, f.ms)
            if out:
                results.append(out)
        self.assertEqual(len(results), 1)
        self.assertLess(results[0][0].ms, 20 * 40)
        self.assertGreater(results[0][-1].ms, 65 * 40)
        for i in range(160, 180):
            cut.step(frame(i), i * 40)
        self.assertIsNotNone(cut.start)
        cut.step(None, 190 * 40)
        self.assertIsNone(cut.start)
        self.assertFalse(cut.frames)


class SessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.slots = load_model(3)
        cls.grammar = GridCorrector(cls.slots)
        cls.video = np.random.default_rng(1).integers(
            0, 256, (75, 88, 88), dtype=np.uint8
        )

    def setUp(self):
        self.session = Session(self.model, self.slots, enable_adabn=False)
        self.p = self.session.person

    def test_only_local_norms_and_tcn_bn_change(self):
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.assertTrue(
            all(
                p.device.type == "cpu" and not p.requires_grad
                for p in self.model.parameters()
            )
        )
        # Visual template must NOT pollute model.state_dict().
        self.assertFalse(any("_visual_template" in k for k in original))
        with self.assertRaises(ValueError):
            self.p.learn(GOOD)

        # Feed MIN_SHOTS valid predictions (with low synthetic loss so anti-poison gate allows them).
        for i in range(MIN_SHOTS):
            pred = self.p.predict_pair(self.video)
            self.assertEqual(pred.text, pred.base)
            self.assertFalse(pred.adapted)
            # Clear base_ctc_lp on random noise video so anti-poisoning does not reject noise fixture.
            self.p.pending.base_ctc_lp = None
            with self.assertRaises(ValueError):
                self.p.predict(self.video)
            self.session.confirm(label(i))

        self.assertIsNotNone(self.p.active)
        self.assertTrue(self.p.is_adapted)
        self.assertEqual(self.p.state, "active")

        tcn_adapt, tf_adapt = self.p.active
        tf_changed = [
            k
            for k, v in tf_adapt.state_dict().items()
            if not torch.equal(v, self.model.encoder.transformer.state_dict()[k])
        ]
        tcn_changed = [
            k
            for k, v in tcn_adapt.state_dict().items()
            if not torch.equal(v, self.model.encoder.tcn.state_dict()[k])
        ]
        self.assertTrue(tf_changed)
        self.assertTrue(all("norm" in k for k in tf_changed))
        self.assertTrue(all(("bn1" in k or "bn2" in k) for k in tcn_changed))
        self.assertTrue(
            all(torch.equal(v, original[k]) for k, v in self.model.state_dict().items())
        )

        # Repeated prompt must raise.
        self.p.predict(self.video)
        with self.assertRaises(ValueError):
            self.session.confirm(label(0))
        self.p.discard()

        # Undo drops below MIN_SHOTS and clears active model cleanly.
        self.session.undo()
        self.assertEqual(len(self.p.samples), MIN_SHOTS - 1)
        self.assertIsNone(self.p.active)
        self.assertFalse(self.p.is_adapted)

        other = Personal(self.model, self.grammar, enable_adabn=False)
        self.assertIsNone(other.active)
        self.assertFalse(other.seen)

    def test_shadow_rollback_and_recovery(self):
        self.p.active = (self.model.encoder.tcn, self.model.encoder.transformer)
        self.p.use_adapted = True
        self.assertTrue(self.p.is_adapted)
        # Adapted worse than base for SHADOW_MIN clips -> rolls back to fallback.
        for i in range(SHADOW_MIN):
            self.p.pending = Prediction(
                text=BAD, base=GOOD, adapted=True, adapted_text=BAD
            )
            self.p.learn(GOOD if i == 0 else label(i))
        self.assertFalse(self.p.use_adapted)
        self.assertFalse(self.p.is_adapted)
        self.assertEqual(self.p.state, "fallback")

        # Adapted beats base consistently -> recovers automatically.
        for i in range(5):
            lbl = label(i + 5)
            self.p.pending = Prediction(
                text=BAD, base=BAD, adapted=True, adapted_text=lbl
            )
            self.p.learn(lbl)
        self.assertTrue(self.p.use_adapted)
        self.assertEqual(self.p.state, "active")

    def test_anti_poisoning_gate_skips_mismatched_clip(self):
        # Craft uniform-wrong CTC log-probs that produce huge loss (> POISON_CTC_LOSS).
        bad_lp = torch.full((75, 41), -10.0)
        bad_lp[:, 0] = -0.001
        self.p.pending = Prediction(
            text=BAD,
            base=BAD,
            adapted=False,
            adapted_text=BAD,
            base_ctc_lp=bad_lp,
            feature=torch.zeros(2, 75, 224),
        )
        self.assertGreater(
            self.p._base_ctc_loss(bad_lp, [2, 3, 4, 5, 6, 7]), POISON_CTC_LOSS
        )
        row = self.session.confirm(GOOD)
        self.assertEqual(row["errors"], 1)
        self.assertEqual(len(self.p.samples), 0)
        self.assertEqual(self.p.skipped_poison, 1)

    def test_soft_adabn_calibration_is_local_and_fused(self):
        original = {k: v.clone() for k, v in self.model.state_dict().items()}
        cal = calibrate_visual(self.model, self.video, blend=ADABN_BLEND)
        self.assertIsNotNone(cal)
        f3d, scnn = cal
        p = Personal(self.model, self.grammar, enable_adabn=False)
        p.visual = (f3d, scnn)
        pred = p.predict_pair(self.video, trainable=False, guided=False)
        self.assertEqual(len(pred.text.split()), 6)
        self.assertTrue(
            all(torch.equal(v, original[k]) for k, v in self.model.state_dict().items())
        )

    def test_background_update_cannot_leak_through_reset(self):
        trainer = Mock()
        job = Future()
        job.set_running_or_notify_cancel()
        trainer.submit.return_value = job
        p = Personal(self.model, self.grammar, trainer, enable_adabn=False)
        for i in range(MIN_SHOTS):
            p.pending = Prediction(
                text=GOOD,
                base=GOOD,
                adapted=False,
                adapted_text=GOOD,
                base_ctc_lp=None,
                feature=torch.zeros(2, 75, 224),
            )
            p.learn(label(i))
        trainer.submit.assert_called_once()
        self.assertEqual(len(trainer.submit.call_args.args[2]), MIN_SHOTS)
        self.assertEqual(p.state, "adapting")
        p.cancel()
        job.set_result((object(), object()))
        p.predict(self.video, trainable=False, guided=False)
        self.assertIsNone(p.pending)
        self.assertIsNone(p.active)
        self.assertFalse(p.samples)
        self.assertEqual(p.samples.maxlen, REPLAY_LIMIT)

    def test_cumulative_base_vs_fewshot_overall_wer(self):
        s = self.session
        s0 = s.summary()
        self.assertIsNone(s0["base_wer"])
        self.assertIsNone(s0["fewshot_wer"])
        self.assertIsNone(s0["delta_wer"])
        self.assertNotIn("exact", s0)

        # Clip 1: Base gets 2 errors, Few-Shot gets 0 errors (adapted=True).
        self.p.pending = Prediction(
            text=GOOD, base="BIN BLUE AT V FIVE SOON", adapted=True, adapted_text=GOOD
        )
        with self.assertRaises(ValueError):
            s.confirm("INVALID")
        row1 = s.confirm(GOOD)
        self.assertEqual(row1["base_errors"], 2)
        self.assertEqual(row1["errors"], 0)
        self.assertEqual(row1["words"], 6)
        self.assertTrue(row1["adapted"])

        # Clip 2: Missed utterance -> 6 errors for BOTH Base and Few-Shot.
        with self.assertRaises(ValueError):
            s.confirm(label(0), missed=True)
        self.assertEqual(s.recognize([])["type"], "retry")
        row2 = s.confirm(label(0), missed=True)
        self.assertEqual(row2["errors"], 6)
        self.assertEqual(row2["base_errors"], 6)
        self.assertTrue(row2["missed"])

        # Overall average WER: Base = 8/12 = 66.6667%, Few-Shot = 6/12 = 50.0%, Delta = -16.6667 pp.
        summ = s.summary()
        self.assertEqual(summ["count"], 2)
        self.assertEqual(summ["total_words"], 12)
        self.assertEqual(summ["base_errors"], 8)
        self.assertEqual(summ["fewshot_errors"], 6)
        self.assertAlmostEqual(summ["base_wer"], 800.0 / 12.0, places=3)
        self.assertAlmostEqual(summ["fewshot_wer"], 50.0, places=3)
        self.assertAlmostEqual(summ["delta_wer"], 50.0 - 800.0 / 12.0, places=3)

        s.undo()
        self.assertEqual(len(s.records), 1)
        self.assertEqual(s.summary()["fewshot_errors"], 0)
        self.assertEqual(s.summary()["base_errors"], 2)
        s.clear()
        self.assertFalse(s.records)
        self.assertFalse(self.p.seen)
        self.assertIsNone(s.summary()["base_wer"])

    def test_capture_isolation(self):
        s = self.session
        s.select("guided", 1)
        s.start(3000)
        for i in range(10):
            s.add(frame(i), i * 40)
        s.add(frame(9), 360)
        s.add(frame(10), PREVIEW)
        self.assertEqual(len(s.frames), 10)
        s.select("free", 2)
        self.assertIsNone(s.frames)
        with self.assertRaises(ValueError):
            s.start(3000)
        with self.assertRaises(ValueError):
            s.confirm(GOOD)
        s.select("guided", 3)
        with self.assertRaises(ValueError):
            s.start(0)


if __name__ == "__main__":
    unittest.main()
