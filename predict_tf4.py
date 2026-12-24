"""Predict a GRID utterance from video or an aligned uint8 ROI."""
import argparse
from pathlib import Path

import numpy as np
import torch

from student.tf4 import StudentCTripleKD
from student.student_d import ROOT, greedy_decode_batch, normalize_per_clip


@torch.inference_mode()
def predict(path, device):
    if path.suffix.lower() == ".npy":
        roi = np.load(path, allow_pickle=False)
    else:
        from student.roi88 import extract_roi
        roi = extract_roi(path)
    if roi.dtype != np.uint8 or roi.ndim != 3 or roi.shape[1:] != (88, 88) or not len(roi):
        raise ValueError("Expected uint8 [T,88,88] ROI")
    weights = torch.load(ROOT / "models/tf4/final.pt", map_location="cpu", weights_only=True)
    model = StudentCTripleKD(num_tf_layers=4)
    model.load_state_dict(weights["model"], strict=True)
    model.eval().to(device)
    video = torch.from_numpy(roi).to(device)[None, :, None].float() / 255
    mask = torch.ones(video.shape[:2], dtype=torch.bool, device=device)
    encoded = model.encoder.encode(normalize_per_clip(video, mask), mask)
    memory = model.decoder.project_memory(encoded)
    return greedy_decode_batch(model.decoder, memory, ~mask)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    print(predict(args.input, args.device))
