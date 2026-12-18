"""Video / audio / IMU decoding helpers (PyAV + NumPy). CPU only, run before any GPU."""
from __future__ import annotations

import numpy as np


def _resize_short(img, short: int):
    from PIL import Image

    w, h = img.size
    s = short / min(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def center_crop(img, size: int):
    w, h = img.size
    left, top = (w - size) // 2, (h - size) // 2
    return img.crop((left, top, left + size, top + size))


def video_info(path: str) -> dict:
    import av

    with av.open(path) as c:
        v = c.streams.video[0]
        fps = float(v.average_rate) if v.average_rate else float(v.guessed_rate)
        dur = float(v.duration * v.time_base) if v.duration else float(c.duration / 1e6)
        return {"fps": fps, "duration": dur, "frames": v.frames, "has_audio": len(c.streams.audio) > 0}


def iter_frames(path: str, every_s: float | None = None, short: int = 256):
    """Yield (frame_index, t_seconds, PIL image) — every frame, or one per ``every_s``."""
    import av

    nxt = 0.0
    with av.open(path) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(stream)):
            t = float(fr.pts * fr.time_base) if fr.pts is not None else i / float(stream.average_rate)
            if every_s is not None and t + 1e-6 < nxt:
                continue
            nxt = t + (every_s or 0)
            yield i, t, _resize_short(fr.to_image(), short)


def clips_at(path: str, starts: np.ndarray, dur: float, n_frames: int = 16, size: int = 224) -> np.ndarray:
    """Decode ``n_frames`` evenly spaced frames from each window [start, start+dur).

    One sequential decode pass over the file (windows must be sorted), so a long video is
    read once. Returns uint8 (N, n_frames, size, size, 3); centre-cropped squares.
    """
    import av

    starts = np.asarray(starts, float)
    targets = starts[:, None] + (np.arange(n_frames) + 0.5) * dur / n_frames  # (N, F)
    flat = targets.ravel()
    order = np.argsort(flat)
    out = np.zeros((len(flat), size, size, 3), np.uint8)
    j = 0
    last = None
    with av.open(path) as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        for fr in c.decode(stream):
            last = fr
            if flat[order[j]] > float(fr.pts * fr.time_base):
                continue
            img = np.asarray(center_crop(_resize_short(fr.to_image(), size), size))
            t = float(fr.pts * fr.time_base)
            while j < len(order) and flat[order[j]] <= t:  # first frame at/after each target
                out[order[j]] = img
                j += 1
            if j >= len(order):
                break
    if j < len(order) and last is not None:  # targets past the end of the video
        out[order[j:]] = np.asarray(center_crop(_resize_short(last.to_image(), size), size))
    return out.reshape(len(starts), n_frames, size, size, 3)


def audio_track(path: str, rate: int = 16000) -> np.ndarray:
    """Whole audio track as mono float32 at ``rate``."""
    import av

    chunks = []
    with av.open(path) as c:
        if not c.streams.audio:
            raise ValueError(f"{path} has no audio stream")
        res = av.AudioResampler(format="flt", layout="mono", rate=rate)
        for fr in c.decode(c.streams.audio[0]):
            for r in res.resample(fr):
                chunks.append(r.to_ndarray().reshape(-1))
        for r in res.resample(None):
            chunks.append(r.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32)


def resample_series(t: np.ndarray, v: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """Linear interpolation of a (T, C) series onto new timestamps."""
    return np.stack([np.interp(t_new, t, v[:, c]) for c in range(v.shape[1])], axis=1)
