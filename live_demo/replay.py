"""Paired, offline CPU replay. Never reads a webcam or writes videos or models."""

import argparse
import importlib.util
import random
from pathlib import Path

import cv2
import numpy as np
from mediapipe.python.solutions.face_mesh import FaceMesh

from server import ROOT, Session, load_model
from live_demo.capture import sample_clip, track
from student.tf4_utils import ErrorTotals, read_jsonl

SPEAKERS = ("s1", "s2", "s20", "s22")


def held_out(rows, speaker, start, count):
    pool = [r for r in rows if r["id"].startswith(speaker + "/") and r["length"] == 75]

    def shuffled(seed):
        order = pool.copy()
        random.Random(seed).shuffle(order)
        return order

    # Keep the initial pilot runs (three draws of 40 per speaker) out of these sessions.
    pilot = {r["id"] for seed in (42, 43, 44) for r in shuffled(seed)[:40]}
    pool = [r for r in shuffled(174) if r["id"] not in pilot]
    selection = pool[start : start + count]
    if len(selection) != count:
        raise ValueError(f"Requested range exceeds available clips for {speaker}")
    return selection


def load_old(path, name):
    """Explicit opt-in to the two modules from a trusted local baseline checkout."""
    spec = importlib.util.spec_from_file_location(
        "baseline_" + name, path / "live_demo" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frames(path, free):
    reader = cv2.VideoCapture(str(path))
    video = []
    try:
        while True:
            ok, img = reader.read()
            if not ok:
                break
            video.append(
                cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            )
    finally:
        reader.release()
    if not video:
        raise ValueError(f"Cannot read {path}")
    return [video[0]] * 20 + video + [video[-1]] * 25 if free else video


class SharedFace:
    """Both pipelines must use the exact same face tracking observations."""

    def process(self, _img):
        return self.result


def recognize(video, session, baseline, old_person, free, drop):
    shared = SharedFace()
    tracker = baseline[0].Stream() if baseline else None
    old_frames, new_frames = [], []
    old_words, new_words, base_words = [], [], []
    session.select("free" if free else "guided", 1)
    with FaceMesh(min_detection_confidence=0.4, min_tracking_confidence=0.4) as mesh:
        for i, jpg in enumerate(video):
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            shared.result = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            obs, _ = track(shared, jpg, i * 40)
            prior = tracker.track(shared, jpg) if tracker else None
            # This simulates missing aligned frames, not a different tracker.
            if drop and i % 5 == 2:
                continue
            if free:
                segment = session.add(obs, i * 40)
                if segment:
                    result = session.recognize(segment)
                    if result["type"] == "result":
                        new_words.append(result["text"])
                        base_words.append(result.get("base_text", result["text"]))
                if tracker and tracker.step(prior)[1]:
                    text, ms = baseline[0].infer(np.stack(tracker.frames), "ctc")
                    if tracker.accept(tracker.n, text, ms).get("final"):
                        old_words.append(text)
            else:
                if obs is not None:
                    new_frames.append(obs)
                if prior is not None:
                    old_frames.append((i * 40, prior[0], prior[1]))
    if free:
        # An empty output scores six deletions. Extra submissions are insertions.
        return " ".join(new_words), " ".join(base_words), " ".join(old_words)

    clip, _ = sample_clip(new_frames)
    if clip is None:
        return None
    old = None
    if baseline:
        array, _ = baseline[1].sample_clip(old_frames)
        if array is None:
            return None
        old = old_person.predict(array)["personal"]
    pred = session.person.predict_pair(clip.roi, trainable=clip.trainable)
    return pred.text, pred.base, old


def report(name, stats):
    if not stats.words:
        print(f"{name}: no scored clips")
        return
    print(
        f"{name}: {stats.samples} clips, {stats.word_errors}/{stats.words} word errors, "
        f"WER {stats.word_errors * 100 / stats.words:.3f}%  "
        f"CER {stats.char_errors * 100 / stats.chars:.3f}%"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "video_root", type=Path, help="directory containing s1/*.mpg, s2/*.mpg, ..."
    )
    parser.add_argument(
        "--baseline", type=Path, help="trusted local tree at revision 8ac4aff"
    )
    parser.add_argument("--mode", choices=("guided", "drop", "free"), default="guided")
    parser.add_argument("--limit", type=int, help="clips per speaker")
    args = parser.parse_args()
    free = args.mode == "free"
    start, count = (300, 40) if free else (190, 100)
    if args.limit is not None:
        if not 1 <= args.limit <= count:
            parser.error(f"--limit must be between 1 and {count}")
        count = args.limit
    baseline = None
    if args.baseline:
        baseline = (load_old(args.baseline, "server"), load_old(args.baseline, "adapt"))
    model, slots = load_model()
    rows = read_jsonl(ROOT / "data/tf4/grid_test.jsonl")
    old_total, base_total, total = ErrorTotals(), ErrorTotals(), ErrorTotals()
    rejected = 0
    for speaker in SPEAKERS:
        session = Session(model, slots)
        old_person = (
            baseline[1].Personal(baseline[0].net, baseline[0].grammar)
            if baseline
            else None
        )
        local_base, local = ErrorTotals(), ErrorTotals()
        for row in held_out(rows, speaker, start, count):
            video = frames(args.video_root / (row["id"] + ".mpg"), free)
            triple = recognize(
                video, session, baseline, old_person, free, args.mode == "drop"
            )
            if triple is None:
                rejected += 1
                print("Retry:", row["id"])
                continue
            current, base_text, prior = triple
            # No reference enters either pipeline until both outputs are fixed.
            truth = row["text"]
            total.add(truth, current)
            base_total.add(truth, base_text)
            local.add(truth, current)
            local_base.add(truth, base_text)
            if baseline:
                old_total.add(truth, prior)
            if not free:
                session.confirm(truth)
                if old_person:
                    old_person.learn(truth)
        report(f"{speaker} Base", local_base)
        report(f"{speaker} FewShot", local)
    print(f"{args.mode}: {rejected} requests to re-record")
    if baseline:
        report("8ac4aff", old_total)
    report("Base", base_total)
    report("FewShot", total)
    if base_total.words:
        base_wer = base_total.word_errors * 100 / base_total.words
        fs_wer = total.word_errors * 100 / total.words
        print(f"Delta (FewShot - Base): {fs_wer - base_wer:+.3f} pp")


if __name__ == "__main__":
    main()
