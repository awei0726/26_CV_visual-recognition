"""Run with python live_demo/test_adapt.py. No webcam or GRID video needed."""

import unittest
import numpy as np
import torch

from server import net, grammar
from adapt import Personal, sample_clip


class GuidedTests(unittest.TestCase):
    def test_capture_quality(self):
        frames = [
            (i * 40, np.full((88, 88), i, dtype=np.uint8), [i / 500, 0])
            for i in range(75)
        ]
        for bad in [
            frames[:30],
            frames[:30] + frames[45:],
            [(t, x, [0, 0]) for t, x, _ in frames],
        ]:
            self.assertIsNone(sample_clip(bad)[0])
        clip, error = sample_clip(frames)
        self.assertIsNone(error)
        np.testing.assert_array_equal(clip[:, 0, 0], np.arange(75))

    def test_post_prediction_update(self):
        person = Personal(net, grammar)
        state = {k: v.clone() for k, v in net.state_dict().items()}
        rng = np.random.default_rng(11)
        with self.assertRaises(ValueError):
            person.learn("SET GREEN AT V FIVE SOON")
        for letter in "ABCDE":
            arr = rng.integers(0, 256, (75, 88, 88), dtype=np.uint8)
            result = person.predict(arr)
            self.assertEqual(result["base"], result["personal"])
            self.assertEqual(result["shots"], 0)
            with self.assertRaises(ValueError):
                person.predict(arr)
            person.learn(f"SET GREEN AT {letter} FIVE SOON")
        self.assertEqual(person.predict(arr)["shots"], 5)
        with self.assertRaises(ValueError):
            person.learn("SET GREEN AT A FIVE SOON")
        self.assertEqual(len(person.samples), 5)
        changed = [
            name
            for name, v in person.transformer.state_dict().items()
            if not torch.equal(v, net.encoder.transformer.state_dict()[name])
        ]
        self.assertTrue(changed)
        self.assertTrue(all("norm" in name for name in changed))
        self.assertTrue(
            all(torch.equal(v, state[k]) for k, v in net.state_dict().items())
        )
        self.assertEqual(Personal(net, grammar).shots, 0)


if __name__ == "__main__":
    unittest.main()
