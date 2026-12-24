"""Predict a GRID utterance from video or an aligned uint8 ROI."""
import argparse
from pathlib import Path

import numpy as np
import torch

from student.student_d import ROOT, build_model_from_ckpt, greedy_decode_batch, normalize_per_clip


@torch.inference_mode()
def predict(path, device):
    if path.suffix.lower() == ".npy":
        roi = np.load(path, allow_pickle=False)
    else:
        from student.roi88 import extract_roi
        roi = extract_roi(path)
    if roi.dtype != np.uint8 or roi.ndim != 3 or roi.shape[1:] != (88, 88) or not len(roi):
        raise ValueError("Expected uint8 [T,88,88] ROI")
    weights = torch.load(ROOT / "models/student_d/final.pt", map_location="cpu", weights_only=True)
    model = build_model_from_ckpt(weights).eval().to(device)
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
