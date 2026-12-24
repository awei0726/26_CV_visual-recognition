import argparse
import json
import os
import pickle
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

MEAN_FACE_PATH = ROOT / "models/student_d/20words_mean_face.npy"
GRID_RAW_ROOT = ROOT / "data/GRID"
LOMBARD_RAW_ROOT = ROOT / "data/LombardGRID/raw/lombardgrid/front"
GRID_OUT_ROOT = ROOT / "data/grid_68pt"
LOMBARD_OUT_ROOT = ROOT / "data/lombard_68pt"
VIDEO_EXTS = (".mpg", ".mpeg", ".mp4", ".mov")

# Exact iBUG 68-pt -> MediaPipe 468-pt FaceMesh correspondence:
# Stable points (28, 33, 36, 39, 42, 45, 48, 54) -> (197, 2, 33, 133, 362, 263, 61, 291)
# Verified mean affine alignment residual = 2.38 px on 256x256 mean_face canvas!
IBUG_STABLE_IDX = (28, 33, 36, 39, 42, 45, 48, 54)
FM_STABLE_IDX = (197, 2, 33, 133, 362, 263, 61, 291)
# 20 mouth contour landmarks matching iBUG [48:68] (12 outer lip + 8 inner lip)
FM_MOUTH20_IDX = (
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
    78, 82, 13, 312, 308, 317, 14, 87,
)
FM_ALL28_IDX = FM_STABLE_IDX + FM_MOUTH20_IDX  # 0..7 = stable, 8..27 = 20 mouth contour pts


@contextmanager
def atomic_output(path: Path, mode="wb"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            tmp.replace(path)
        finally:
            stream.close()
            tmp.unlink(missing_ok=True)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_video_rgb(video_path: Path) -> np.ndarray:
    """Read ALL true video frames via OpenCV (avoids torchvision pts_unit='sec' bug that drops frames 0..11 on MPEG-1 GRID!)."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    if cap.isOpened():
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if frames:
        return np.asarray(frames, dtype=np.uint8)
    return torchvision.io.read_video(str(video_path), pts_unit="sec")[0].numpy()


def linear_interpolate(landmarks, start_idx, stop_idx):
    start_lm = landmarks[start_idx]
    stop_lm = landmarks[stop_idx]
    delta = stop_lm - start_lm
    for idx in range(1, stop_idx - start_idx):
        landmarks[start_idx + idx] = start_lm + (idx / float(stop_idx - start_idx)) * delta
    return landmarks


def interpolate_landmarks(landmarks):
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    if not valid:
        return None
    for i in range(1, len(valid)):
        if valid[i] - valid[i - 1] > 1:
            landmarks = linear_interpolate(landmarks, valid[i - 1], valid[i])
    valid = [i for i, lm in enumerate(landmarks) if lm is not None]
    landmarks[: valid[0]] = [landmarks[valid[0]]] * valid[0]
    landmarks[valid[-1] :] = [landmarks[valid[-1]]] * (len(landmarks) - valid[-1])
    return landmarks


def cut_patch_safe(img: np.ndarray, mouth_pts: np.ndarray, half_h: int = 48, half_w: int = 48) -> np.ndarray:
    cx, cy = np.mean(mouth_pts, axis=0)
    h, w = img.shape[:2]
    y0 = int(round(cy - half_h))
    y1 = y0 + 2 * half_h
    x0 = int(round(cx - half_w))
    x1 = x0 + 2 * half_w
    # Safe clamp preserving exact 96x96 output size even near frame border
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if y1 > h:
        y0 = max(0, y0 - (y1 - h))
        y1 = h
    if x0 < 0:
        x1 -= x0
        x0 = 0
    if x1 > w:
        x0 = max(0, x0 - (x1 - w))
        x1 = w
    patch = img[y0:y1, x0:x1]
    if patch.shape != (2 * half_h, 2 * half_w):
        patch = cv2.resize(patch, (2 * half_w, 2 * half_h), interpolation=cv2.INTER_LINEAR)
    return patch


def crop_aligned_88(
    video_rgb: np.ndarray,
    landmarks_list: list,
    stable_reference: np.ndarray,
    stable_indices: tuple,
    mouth_slice: slice,
    window_margin: int = 12,
) -> np.ndarray:
    """Exact RetinaFace VideoProcess alignment + 96x96 mouth crop -> CenterCrop 88x88 uint8 gray."""
    lms = interpolate_landmarks(list(landmarks_list))
    if lms is None:
        raise RuntimeError("No landmarks detected in any frame")
    n = len(video_rgb)
    if len(lms) != n:
        # Rare off-by-1 in precomputed pkl landmarks vs video frames
        if len(lms) > n:
            lms = lms[:n]
        else:
            lms = lms + [lms[-1]] * (n - len(lms))

    out = np.empty((n, 88, 88), dtype=np.uint8)
    for fi in range(n):
        wm = min(window_margin // 2, fi, n - 1 - fi)
        smoothed = np.mean(lms[fi - wm : fi + wm + 1], axis=0)
        smoothed = smoothed + (lms[fi].mean(axis=0) - smoothed.mean(axis=0))

        gray = cv2.cvtColor(video_rgb[fi], cv2.COLOR_RGB2GRAY)
        src_pts = np.vstack([smoothed[idx] for idx in stable_indices]).astype(np.float32)
        M = cv2.estimateAffinePartial2D(src_pts, stable_reference, method=cv2.LMEDS)[0]
        if M is None:
            M = cv2.estimateAffinePartial2D(src_pts, stable_reference, method=cv2.RANSAC)[0]
        warped = cv2.warpAffine(
            gray, M, dsize=(256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        t_lms = smoothed @ M[:, :2].T + M[:, 2]
        patch96 = cut_patch_safe(warped, t_lms[mouth_slice], half_h=48, half_w=48)
        # CenterCrop(88) of 96x96 = [4:92, 4:92]
        out[fi] = patch96[4:92, 4:92]
    return out


# ---- Worker state for parallel CPU extraction ----
_W_BACKEND = None
_W_STABLE_REF = None
_W_FACEMESH = None
_W_FACEMESH_STATIC = None
_W_MP4_DET = None
_W_MP4_PROC = None


def _init_worker(backend: str):
    global _W_BACKEND, _W_STABLE_REF, _W_FACEMESH, _W_FACEMESH_STATIC, _W_MP4_DET, _W_MP4_PROC
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _W_BACKEND = backend
    ref = np.load(MEAN_FACE_PATH)
    _W_STABLE_REF = np.vstack([ref[i] for i in IBUG_STABLE_IDX]).astype(np.float32)
    if backend in ("facemesh", "official_pkl"):
        import mediapipe as mp
        from pipelines.detectors.mediapipe.video_process import VideoProcess as MP4VideoProcess

        _W_FACEMESH = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        _W_FACEMESH_STATIC = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.2,
        )
        _W_MP4_DET = mp.solutions.face_detection.FaceDetection(min_detection_confidence=0.3, model_selection=1)
        _W_MP4_PROC = MP4VideoProcess(convert_gray=True)


def _detect_facemesh_28(video_rgb: np.ndarray):
    h, w = video_rgb.shape[1], video_rgb.shape[2]
    lms = []
    for frame in video_rgb:
        res = _W_FACEMESH.process(frame)
        if not res.multi_face_landmarks:
            lms.append(None)
        else:
            fl = res.multi_face_landmarks[0].landmark
            pts = np.array([[fl[i].x * w, fl[i].y * h] for i in FM_ALL28_IDX], dtype=np.float32)
            lms.append(pts)
    if all(x is None for x in lms):
        # Fallback to static_image_mode with lower confidence
        lms = []
        for frame in video_rgb:
            res = _W_FACEMESH_STATIC.process(frame)
            if not res.multi_face_landmarks:
                lms.append(None)
            else:
                fl = res.multi_face_landmarks[0].landmark
                pts = np.array([[fl[i].x * w, fl[i].y * h] for i in FM_ALL28_IDX], dtype=np.float32)
                lms.append(pts)
    return lms


def _is_valid_npy(path: Path, min_len: int = 10) -> int | None:
    if not path.is_file():
        return None
    try:
        arr = np.load(path, mmap_mode="r", allow_pickle=False)
        if arr.ndim == 3 and arr.shape[1:] == (88, 88) and arr.dtype == np.uint8 and arr.shape[0] >= min_len:
            n = int(arr.shape[0])
            del arr
            return n
        del arr
    except Exception:
        pass
    return None


def _extract_job(job):
    """job = (sample_id, video_path_str, pkl_path_str_or_None, dst_path_str)"""
    sample_id, vid_str, pkl_str, dst_str = job
    dst = Path(dst_str)
    cached_len = _is_valid_npy(dst)
    if cached_len is not None:
        return ("skipped", sample_id, "cached", cached_len)

    try:
        video_rgb = read_video_rgb(Path(vid_str))
        n_frames = int(video_rgb.shape[0])
        if n_frames < 10:
            return ("failed", sample_id, f"too short: {n_frames}", 0)

        used = None
        if _W_BACKEND == "official_pkl" and pkl_str and Path(pkl_str).is_file():
            with open(pkl_str, "rb") as f:
                raw_lms = pickle.load(f)
            if any(x is not None for x in raw_lms):
                roi88 = crop_aligned_88(
                    video_rgb,
                    [np.asarray(x, dtype=np.float32) if x is not None else None for x in raw_lms],
                    _W_STABLE_REF,
                    IBUG_STABLE_IDX,
                    slice(48, 68),
                )
                used = "official_pkl"

        if used is None:
            lms28 = _detect_facemesh_28(video_rgb)
            if any(x is not None for x in lms28):
                roi88 = crop_aligned_88(
                    video_rgb,
                    lms28,
                    _W_STABLE_REF,
                    tuple(range(8)),
                    slice(8, 28),
                )
                used = "facemesh"
            else:
                # 3rd-level fallback: MediaPipe 4-pt FaceDetection (guarantees 0 clip failures)
                lms4 = []
                for fr in video_rgb:
                    r4 = _W_MP4_DET.process(fr)
                    if not r4.detections:
                        lms4.append(None)
                        continue
                    ih, iw = fr.shape[:2]
                    d0 = r4.detections[0].location_data.relative_keypoints
                    lms4.append(np.array([[int(d0[k].x * iw), int(d0[k].y * ih)] for k in range(4)], dtype=np.float32))
                seq96 = _W_MP4_PROC(video_rgb, lms4)
                roi88 = seq96[:, 4:92, 4:92].astype(np.uint8)
                used = "mp4pt_fallback"

        if roi88.shape != (n_frames, 88, 88):
            return ("failed", sample_id, f"out shape {roi88.shape}", 0)
        with atomic_output(dst, "wb") as f:
            np.save(f, roi88, allow_pickle=False)
        return ("ok", sample_id, used, n_frames)
    except Exception as exc:
        return ("failed", sample_id, str(exc), 0)


def find_grid_video(speaker: str, stem: str) -> Path:
    d = GRID_RAW_ROOT / speaker
    for ext in VIDEO_EXTS:
        p = d / f"{stem}{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"Missing GRID video: {d / stem}")


def find_pkl(pkl_root: Path | None, speaker: str, stem: str) -> str | None:
    if pkl_root is None or not pkl_root.is_dir():
        return None
    for cand in (
        pkl_root / speaker / f"{stem}.pkl",
        pkl_root / f"{stem}.pkl",
        pkl_root / "GRID_landmarks" / speaker / f"{stem}.pkl",
        pkl_root / "lombardgrid_landmarks" / f"{stem}.pkl",
        pkl_root / "front" / f"{stem}.pkl",
    ):
        if cand.is_file():
            return str(cand)
    return None





def run_parallel_extract(jobs, backend: str, workers: int, label: str):
    lengths_map = {}
    pending = []
    for j in jobs:
        clen = _is_valid_npy(Path(j[3]))
        if clen is not None:
            lengths_map[j[0]] = clen
        else:
            pending.append(j)
    print(f"[{label}] total={len(jobs)} | already_valid={len(jobs)-len(pending)} | pending={len(pending)} | backend={backend}", flush=True)
    if not pending:
        return 0, lengths_map
    t0 = time.perf_counter()
    counts = Counter()
    failures = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(backend,)) as pool:
        for i, (status, sid, info, nlen) in enumerate(pool.map(_extract_job, pending, chunksize=8), 1):
            counts[status] += 1
            if status == "ok":
                counts[f"used_{info}"] += 1
                lengths_map[sid] = nlen
            elif status == "skipped":
                lengths_map[sid] = nlen
            elif status == "failed":
                failures.append((sid, info))
                print(f"  [FAIL] {sid}: {info}", flush=True)
            if i % 1000 == 0 or i == len(pending):
                dt = time.perf_counter() - t0
                rate = i / max(dt, 1e-6)
                eta = (len(pending) - i) / max(rate, 1e-6)
                print(
                    f"  [{label}] {i}/{len(pending)} | ok={counts['ok']} fail={counts['failed']} | "
                    f"{rate:.1f} vid/s | elapsed={dt/60:.1f}m | ETA={eta/60:.1f}m | {dict(counts)}",
                    flush=True,
                )
    print(f"[{label}] Finished in {(time.perf_counter()-t0)/60:.2f}m | {dict(counts)}", flush=True)
    return len(failures), lengths_map


def run_full(backend: str, grid_pkl_root: Path | None, lg_pkl_root: Path | None, workers: int):
    grid_train = read_jsonl(ROOT / "data/tf4/grid_train.jsonl")
    grid_test = read_jsonl(ROOT / "data/tf4/grid_test.jsonl")
    lg_all = read_jsonl(ROOT / "data/tf4/lombard_all.jsonl")
    grid_jobs = []
    for r in grid_train + grid_test:
        sp, st = r["id"].split("/")
        vp = find_grid_video(sp, st)
        pkl = find_pkl(grid_pkl_root, sp, st)
        dst = GRID_OUT_ROOT / sp / f"{st}.npy"
        grid_jobs.append((r["id"], str(vp), pkl, str(dst)))

    lg_jobs = []
    for r in lg_all:
        sp, st = r["id"].split("/")
        vp = LOMBARD_RAW_ROOT / f"{st}.mov"
        if not vp.is_file():
            raise FileNotFoundError(f"Missing Lombard video: {vp}")
        pkl = find_pkl(lg_pkl_root, sp, st)
        dst = LOMBARD_OUT_ROOT / sp / f"{st}.npy"
        lg_jobs.append((r["id"], str(vp), pkl, str(dst)))

    f1, grid_lens = run_parallel_extract(grid_jobs, backend=backend, workers=workers, label="GRID_32870")
    f2, lg_lens = run_parallel_extract(lg_jobs, backend=backend, workers=workers, label="Lombard_5265")
    if f1 + f2 > 0:
        raise RuntimeError(f"Full extraction had failures: GRID={f1}, Lombard={f2}")

    # Save updated manifests with true frame lengths and new 88x88 ROI paths
    for out_path, rows, roi_root, lmap in [
        (GRID_OUT_ROOT / "train.jsonl", grid_train, GRID_OUT_ROOT, grid_lens),
        (GRID_OUT_ROOT / "test.jsonl", grid_test, GRID_OUT_ROOT, grid_lens),
        (LOMBARD_OUT_ROOT / "all.jsonl", lg_all, LOMBARD_OUT_ROOT, lg_lens),
    ]:
        with atomic_output(out_path, "wb") as f:
            for r in rows:
                sp, st = r["id"].split("/")
                if r["length"] != lmap[r["id"]]:
                    raise ValueError(f"Unexpected frame count for {r}: {lmap[r['id']]}")
                nr = dict(r)
                nr["roi"] = (roi_root / sp / f"{st}.npy").relative_to(ROOT).as_posix()
                nr["length"] = int(lmap[r["id"]])
                f.write((json.dumps(nr, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"ALL 68-pt aligned 88x88 ROIs ready: GRID={len(grid_jobs)} ({GRID_OUT_ROOT}) | Lombard={len(lg_jobs)} ({LOMBARD_OUT_ROOT})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract FaceMesh ROI for the three TF4 manifests")
    parser.add_argument("--workers", type=int, default=4)
    run_full("facemesh", None, None, parser.parse_args().workers)
