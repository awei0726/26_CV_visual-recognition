"""Bounded, in-memory capture for guided clips and pause-delimited speech."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from student.roi88 import FM_ALL28_IDX, IBUG_STABLE_IDX, MEAN_FACE_PATH, cut_patch_safe

REFERENCE = np.load(MEAN_FACE_PATH)[list(IBUG_STABLE_IDX)].astype("f")
POINT_IDS = FM_ALL28_IDX + (13, 14, 61, 291, 0, 17, 82, 87)
FRAMES = 75
STEP_MS = 40
POST_ROLL_MS = 800
MOTION_WEIGHTS = np.array([1.0, 0.65, 0.8, 1.0], dtype=np.float64)


@dataclass(frozen=True)
class Frame:
    ms: int
    gray: np.ndarray
    points: np.ndarray
    motion: np.ndarray
    good: bool
    quality: dict | None = None


@dataclass(frozen=True)
class Clip:
    roi: np.ndarray
    trainable: bool


def _quality(
    *,
    ok: bool,
    issues: list[str],
    brightness: float | None = None,
    contrast: float | None = None,
    sharpness: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    pitch: float | None = None,
    face_scale: float | None = None,
    eye_px: float | None = None,
    mouth_box: list[float] | None = None,
) -> dict:
    return {
        "ok": ok,
        "issues": issues,
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "yaw": yaw,
        "roll": roll,
        "pitch": pitch,
        "face_scale": face_scale,
        "eye_px": eye_px,
        "mouth_box": mouth_box,
    }


def track_with_quality(mesh, jpeg, ms):
    """Track single face in full-color RGB; extract grayscale ROI + classroom quality cues."""
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, "没有读到画面", _quality(ok=False, issues=["no_frame"])
    h, w = img.shape[:2]
    if w > 1280 or h > 1280:
        return None, "请降低摄像头分辨率", _quality(ok=False, issues=["high_res"])
    faces = mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).multi_face_landmarks
    if not faces:
        return None, "请正对镜头", _quality(ok=False, issues=["no_face"])
    lm = faces[0].landmark
    pts = np.array([(lm[i].x * w, lm[i].y * h) for i in POINT_IDS], dtype=np.float32)
    if not np.isfinite(pts).all():
        return None, "请正对镜头", _quality(ok=False, issues=["no_face"])

    # FM_STABLE_IDX entries 2 and 5 are the outer eye corners.
    eye = float(np.linalg.norm(pts[5] - pts[2]))
    face_scale = float(eye / max(min(h, w), 1))
    if eye < 24.0:
        return (
            None,
            "请靠近镜头",
            _quality(
                ok=False,
                issues=["too_far"],
                face_scale=round(face_scale, 3),
                eye_px=round(eye, 1),
            ),
        )

    lips = pts[8:28]
    margin = min(w, h) * 0.03
    x, y, bw, bh = cv2.boundingRect(lips)
    mouth_box = [
        round(max(0.0, min(1.0, x / w)), 4),
        round(max(0.0, min(1.0, y / h)), 4),
        round(max(0.0, min(1.0, bw / w)), 4),
        round(max(0.0, min(1.0, bh / h)), 4),
    ]
    if (lips < margin).any() or (lips > (w - margin, h - margin)).any():
        return (
            None,
            "请将嘴部移到画面内",
            _quality(
                ok=False,
                issues=["mouth_edge"],
                face_scale=round(face_scale, 3),
                eye_px=round(eye, 1),
                mouth_box=mouth_box,
            ),
        )

    # Convert to BT.601 grayscale strictly for internal ROI & lighting telemetry.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    py0, py1 = max(0, y - bh), min(h, y + 2 * bh)
    px0, px1 = max(0, x - bw // 4), min(w, x + bw + bw // 4)
    patch = gray[py0:py1, px0:px1]
    if patch.size == 0:
        patch = gray
    brightness = float(patch.mean())
    contrast = float(patch.std())
    p64 = cv2.resize(patch, (64, 64), interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(p64, cv2.CV_64F).var())

    eye_mid = 0.5 * (pts[2] + pts[5])
    nose_pt = np.array([lm[1].x * w, lm[1].y * h], dtype=np.float32)
    chin_pt = np.array([lm[152].x * w, lm[152].y * h], dtype=np.float32)
    face_h = max(float(np.linalg.norm(chin_pt - eye_mid)), 1.0)
    yaw = float(abs(nose_pt[0] - eye_mid[0]) / eye)
    roll = float(
        abs(math.degrees(math.atan2(float(pts[5, 1] - pts[2, 1]), float(pts[5, 0] - pts[2, 0]))))
    )
    pitch = float((nose_pt[1] - eye_mid[1]) / face_h)

    issues: list[str] = []
    hints: list[str] = []
    if eye < max(52.0, 0.11 * min(h, w)):
        issues.append("too_far")
        hints.append("请稍微靠近镜头")
    if yaw > 0.24:
        issues.append("yaw")
        hints.append("请转向正前方")
    if roll > 15.0:
        issues.append("roll")
        hints.append("请摆正头部")
    if pitch < 0.20:
        issues.append("pitch")
        hints.append("请抬高镜头至与视线平齐")
    elif pitch > 0.54:
        issues.append("pitch")
        hints.append("请正视镜头")
    if brightness < 45.0:
        issues.append("too_dark")
        hints.append("请增加面部光线")
    elif brightness > 215.0:
        issues.append("too_bright")
        hints.append("请避开强光")
    if contrast < 14.0:
        issues.append("low_contrast")
        hints.append("嘴部对比度偏低，请改善照明")
    if sharpness < 18.0:
        issues.append("blurry")
        hints.append("画面略模糊，请保持稳定")

    hint = hints[0] if hints else ""
    quality = _quality(
        ok=not issues,
        issues=issues,
        brightness=round(brightness, 1),
        contrast=round(contrast, 1),
        sharpness=round(sharpness, 1),
        yaw=round(yaw, 3),
        roll=round(roll, 1),
        pitch=round(pitch, 3),
        face_scale=round(face_scale, 3),
        eye_px=round(eye, 1),
        mouth_box=mouth_box,
    )
    motion = np.linalg.norm(pts[28::2] - pts[29::2], axis=1) / eye
    return Frame(ms, gray, pts[:28], motion, not issues, quality), hint, quality


def track(mesh, jpeg, ms):
    """Single face track. Returns (Frame | None, hint) for offline/test callers."""
    obs, hint, _ = track_with_quality(mesh, jpeg, ms)
    return obs, hint


def aligned_rois(frames):
    """88px mouth alignment with ±6-frame shape smoothing, ±2-frame centroid smoothing, and downscale AA."""
    pts = np.stack([f.points for f in frames])
    n = len(frames)
    rois = []
    for i, frame in enumerate(frames):
        radius = min(6, i, n - 1 - i)
        avg = pts[i - radius : i + radius + 1].mean(axis=0)
        # Centered ±2-frame centroid smoothing eliminates webcam landmark jitter without lagging head motion.
        cr = min(2, i, n - 1 - i)
        c_target = pts[i - cr : i + cr + 1].mean(axis=(0, 1))
        avg = avg + (c_target - avg.mean(axis=0))
        matrix = cv2.estimateAffinePartial2D(avg[:8], REFERENCE, method=cv2.LMEDS)[0]
        if matrix is None:
            matrix = cv2.estimateAffinePartial2D(avg[:8], REFERENCE, method=cv2.RANSAC)[0]
        if matrix is None or not np.isfinite(matrix).all():
            raise ValueError("无法稳定定位嘴部，请正对镜头再试")
        scale = math.hypot(float(matrix[0, 0]), float(matrix[0, 1]))
        src = (
            cv2.GaussianBlur(frame.gray, (0, 0), 0.5 / scale)
            if 0.0 < scale < 0.75
            else frame.gray
        )
        warp = cv2.warpAffine(src, matrix, (256, 256), flags=cv2.INTER_LINEAR)
        mouth = avg[8:] @ matrix[:, :2].T + matrix[:, 2]
        rois.append(cut_patch_safe(warp, mouth)[4:92, 4:92])
    return np.stack(rois)


def resample(times, rois, target):
    """Interpolate short gaps on the clock, clamp only at either end."""
    hi = np.searchsorted(times, target).clip(1, len(times) - 1)
    lo = hi - 1
    frac = np.clip((target - times[lo]) / (times[hi] - times[lo]), 0, 1)
    frac = frac[:, None, None].astype(np.float32)
    return np.rint(rois[lo] * (1 - frac) + rois[hi] * frac).astype(np.uint8)


def stabilize_exposure(rois):
    """Gated mid-clip AE drift / AC flicker compensation (no-op on steady clips)."""
    if len(rois) < 4:
        return rois
    f = rois.astype(np.float32)
    fm = f.mean(axis=(1, 2))
    ptp = float(fm.max() - fm.min())
    if ptp > 12.0:
        clip_m = float(fm.mean())
        clip_s = max(float(f.std()), 8.0)
        fs = np.maximum(f.std(axis=(1, 2)), 8.0)
        out = (f - fm[:, None, None]) * (clip_s / fs[:, None, None]) + clip_m
        return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    t = np.linspace(-0.5, 0.5, len(fm), dtype=np.float32)
    denom = float(np.dot(t, t))
    if denom > 0.0:
        base_m = float(fm.mean())
        slope = float(np.dot(t, fm - base_m) / denom)
        if abs(slope) > 6.0:
            trend = base_m + slope * t
            gain = np.clip(base_m / np.maximum(trend, 12.0), 0.75, 1.35)
            out = f * gain[:, None, None]
            return np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return rois


def speech_active_end(frames) -> float | None:
    """Return last timestamp (ms) with sustained mouth-aperture activity."""
    if len(frames) < 2:
        return None
    motions = np.stack([f.motion for f in frames]).astype(np.float64)
    times = np.array([f.ms for f in frames], dtype=np.float64)
    active_end = None
    left = 0
    for i in range(len(frames)):
        while times[i] - times[left] > 135.0:
            left += 1
        if i > left:
            change = np.ptp(motions[left : i + 1], axis=0)
            if float(np.max(change * MOTION_WEIGHTS)) >= 0.014:
                active_end = float(times[i])
    return active_end


def sample_clip(frames, duration=3000, *, free=False):
    """Distinguish capture failures from valid speech; protect Word 6 via conditional post-roll."""
    min_decode = 18 if free else round(duration * 0.012)
    if len(frames) < min_decode:
        return None, "有效画面不足，请正对镜头并保持嘴部可见"
    times = np.array([f.ms for f in frames], dtype=np.float64)
    gaps = np.diff(times)
    if (gaps <= 0).any() or gaps.max() > 240:
        return None, "画面中断，请保持嘴部可见"
    if not free and (times[0] > 250 or times[-1] < duration - 250):
        return None, "开头或结尾未拍全，请在提示结束前保持正脸"
    movement = np.ptp([f.motion for f in frames], axis=0)
    if movement[0] < 0.018 and movement[1] < 0.035:
        return None, "没有检测到完整口型，请读完六个词"
    good = float(np.mean([f.good for f in frames]))
    if free:
        # 460 ms of pre-roll include ~120 ms of onset detection history.
        # Preserve the 25 Hz speech rate for short utterances; only stretch the
        # interval for a long one. Missing trailing silence uses the last frame.
        start = times[0] + 3 * STEP_MS
        end = max(start + (FRAMES - 1) * STEP_MS, times[-1])
        target = np.linspace(start, end, FRAMES)
    else:
        win_end = float(duration)
        # Only extend past `duration` when post-roll frames exist AND active speech
        # extends past 2500ms (scaled for 3600ms slow pace). Never trim leading silence.
        tail_gate = float(duration) * (2500.0 / 3000.0)
        if times[-1] > duration:
            active_end = speech_active_end(frames)
            if active_end is not None and active_end > tail_gate:
                win_end = min(float(times[-1]), max(float(duration), active_end + 500.0))
        target = np.arange(FRAMES, dtype=np.float64) * (win_end / FRAMES)
    try:
        aligned = aligned_rois(frames)
    except (cv2.error, ValueError):
        return None, "无法稳定定位嘴部，请正对镜头再试"
    resampled = stabilize_exposure(resample(times, aligned, target))
    min_train = round(duration * 0.015)
    reliable = (
        not free
        and len(frames) >= min_train
        and good >= 0.75
        and gaps.max() <= 160
        and times[0] <= 160
        and times[-1] >= duration - 160
    )
    return Clip(resampled, bool(reliable)), None


class Endpoint:
    """Visual activity detector. Decode once per utterance, retaining both margins."""

    def __init__(self):
        self.frames = deque(maxlen=130)
        self.votes = deque(maxlen=5)
        self.start = self.last = None

    def clear(self):
        self.votes.clear()
        self.frames.clear()
        self.start = self.last = None

    def step(self, obs, ms):
        if self.frames and ms - self.frames[-1].ms > 240:
            self.clear()
        if obs is None:
            return None
        self.frames.append(obs)
        recent = [f.motion for f in reversed(self.frames) if ms - f.ms <= 135]
        change = np.ptp(recent, axis=0)
        active = float(np.max(change * MOTION_WEIGHTS)) >= 0.014
        self.votes.append(active)
        if self.start is None and sum(self.votes) >= 3:
            self.start = ms - 100
            self.last = ms
        if self.start is None:
            return None
        if active:
            self.last = ms
        if ms - self.last < 440 and ms - self.start < 4100:
            return None
        frames = None
        if self.last - self.start >= 760:
            frames = [f for f in self.frames if f.ms >= self.start - 460]
        self.clear()
        return frames
