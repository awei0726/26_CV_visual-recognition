"""Single-video FaceMesh alignment for Student-D."""
from pathlib import Path

import cv2
import numpy as np

MEAN_FACE_PATH = Path(__file__).resolve().parents[1] / "models/student_d/20words_mean_face.npy"
IBUG_STABLE_IDX = (28, 33, 36, 39, 42, 45, 48, 54)
FM_STABLE_IDX = (197, 2, 33, 133, 362, 263, 61, 291)
# 20 mouth contour landmarks matching iBUG [48:68] (12 outer lip + 8 inner lip)
FM_MOUTH20_IDX = (
    61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91,
    78, 82, 13, 312, 308, 317, 14, 87,
)
FM_ALL28_IDX = FM_STABLE_IDX + FM_MOUTH20_IDX  # 0..7 = stable, 8..27 = 20 mouth contour pts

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
    raise ValueError(f"Cannot read {video_path}")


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
def _detect_facemesh_28(video_rgb, tracker, detector):
    h, w = video_rgb.shape[1], video_rgb.shape[2]
    lms = []
    for frame in video_rgb:
        res = tracker.process(frame)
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
            res = detector.process(frame)
            if not res.multi_face_landmarks:
                lms.append(None)
            else:
                fl = res.multi_face_landmarks[0].landmark
                pts = np.array([[fl[i].x * w, fl[i].y * h] for i in FM_ALL28_IDX], dtype=np.float32)
                lms.append(pts)
    return lms



def extract_roi(path):
    from mediapipe.python.solutions.face_mesh import FaceMesh

    reference = np.load(MEAN_FACE_PATH)[list(IBUG_STABLE_IDX)].astype(np.float32)
    frames = read_video_rgb(path)
    with FaceMesh(min_detection_confidence=0.4, min_tracking_confidence=0.4) as tracker, FaceMesh(
        static_image_mode=True, min_detection_confidence=0.2
    ) as detector:
        landmarks = _detect_facemesh_28(frames, tracker, detector)
    if not any(x is not None for x in landmarks):
        raise ValueError("No face detected")
    return crop_aligned_88(frames, landmarks, reference, tuple(range(8)), slice(8, 28))
