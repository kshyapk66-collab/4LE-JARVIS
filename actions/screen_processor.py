"""
Screen & webcam capture for JARVIS vision.

Provides the capture entry points main.py uses — `_capture_screen()` and
`_capture_camera()` for a single frame on demand, and `capture_live_frame()`
for the continuous live-video stream — plus their helpers (compression,
camera auto-detection, config access). Live frames go into the main Gemini
Live session as realtime video input; there is no separate vision session
here. Each live frame carries a tiny grayscale signature so main.py can tell
locally whether the picture changed before spending a frame on the model.
"""

from __future__ import annotations

import io
import threading
import time

import numpy as np

from core.lazyimport import LazyModule, installed

# OpenCV is 224 ms and is only ever touched by the webcam path — see
# core/lazyimport.py. Screen capture, which is what this action does on almost
# every call, never reaches it. numpy above stays eager: main.py already
# imports it for audio, so it is in memory before this file is read.
_CV2 = installed("cv2")

cv2 = LazyModule("cv2")

try:
    import mss
    import mss.tools

    _MSS = True
except ImportError:
    _MSS = False

try:
    import PIL.Image

    _PIL = True
except ImportError:
    _PIL = False


def _get_os() -> str:
    from memory.config_manager import get_os_system

    return get_os_system()


_IMG_MAX_W = 1280
_IMG_MAX_H = 720
_JPEG_Q = 82


def _compress(img_bytes: bytes, source_format: str = "PNG") -> tuple[bytes, str]:
    if not _PIL:
        return img_bytes, f"image/{source_format.lower()}"

    try:
        img = PIL.Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img.thumbnail((_IMG_MAX_W, _IMG_MAX_H), PIL.Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_JPEG_Q, optimize=False)
        return buf.getvalue(), "image/jpeg"
    except Exception as e:
        print(f"[Vision] ⚠️  Image compress failed: {e}")
        return img_bytes, f"image/{source_format.lower()}"


def _capture_screen() -> tuple[bytes, str]:

    if not _MSS:
        raise RuntimeError("mss is not installed. Run: pip install mss")

    with mss.mss() as sct:
        monitors = sct.monitors  # [0] = all combined, [1..n] = real screens
        target = monitors[1] if len(monitors) > 1 else monitors[0]
        shot = sct.grab(target)
        png = mss.tools.to_png(shot.rgb, shot.size)

    return _compress(png, "PNG")


def _cv2_backend() -> int:
    """Return the best OpenCV camera backend for the current OS."""
    if not _CV2:
        return 0
    os_name = _get_os()
    if os_name == "windows":
        return cv2.CAP_DSHOW
    if os_name == "mac":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def _probe_camera(index: int, backend: int, warmup: int = 5) -> bool:
    """Probe through the shared camera manager instead of stealing the webcam."""
    if not _CV2:
        return False

    from core.cameras import Camera

    camera = Camera(index)
    try:
        if not camera.open():
            return False
        frame = None
        deadline = time.monotonic() + max(1.0, warmup * 0.25)
        while time.monotonic() < deadline and frame is None:
            frame = camera.read()
        return frame is not None and bool(np.mean(frame) > 8)
    finally:
        camera.close()


def _detect_camera_index() -> int:

    backend = _cv2_backend()
    print("[Vision] 🔍 Auto-detecting camera...")
    for idx in range(6):
        if _probe_camera(idx, backend):
            print(f"[Vision] ✅ Camera found at index {idx}")
            _remember_camera_index(idx)
            return idx
        print(f"[Vision] ⚠️  Camera index {idx}: no usable frame")

    print("[Vision] ⚠️  No camera found — defaulting to index 0")
    _remember_camera_index(0)
    return 0


def _remember_camera_index(index: int) -> None:
    """Persist the detected camera without making capture depend on storage."""
    from memory.config_manager import save_camera_index

    try:
        save_camera_index(index)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"[Vision] Could not save camera selection: {type(exc).__name__}")


def _get_camera_index() -> int:
    from memory.config_manager import get_camera_index

    index = get_camera_index()
    if index is not None:
        return index
    return _detect_camera_index()


def _capture_camera() -> tuple[bytes, str]:
    if not _CV2:
        raise RuntimeError(
            "OpenCV (cv2) is not installed. Run: pip install opencv-python"
        )

    from core.cameras import Camera

    index = _get_camera_index()
    camera = Camera(index)
    frame = None
    try:
        if not camera.open():
            reason = camera.last_error or "the device is unavailable"
            raise RuntimeError(f"Camera index {index} could not be opened: {reason}")

        # Warm up with fresh frames from the shared stream. Other consumers
        # keep their leases and continue reading from the same physical device.
        deadline = time.monotonic() + 3.0
        for _ in range(5):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            candidate = camera.read()
            if candidate is not None:
                frame = candidate
        if frame is None:
            frame = camera.read()
        if frame is None:
            frame = camera.read()
    finally:
        camera.close()

    if frame is None:
        raise RuntimeError("Camera opened but returned no frame.")

    if _PIL:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(rgb)
        img.thumbnail((_IMG_MAX_W, _IMG_MAX_H), PIL.Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=_JPEG_Q)
        return buf.getvalue(), "image/jpeg"

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_Q])
    return buf.tobytes(), "image/jpeg"


# ── Live video frames ────────────────────────────────────────────────────────
# Two rates, kept separate on purpose:
#
# * Capture runs locally at up to 60 FPS at native resolution — 4K or 8K
#   when the display/camera actually provides it, never upscaled, because
#   upscaling invents no detail and only burns CPU and bandwidth. A
#   dedicated thread keeps only the newest frame, so the frame handed to
#   the model is always the current picture, not a stale queue entry.
# * Sending is capped at the Live API's 1 FPS video limit. Every captured
#   frame is reduced to a small grayscale signature in the capture thread;
#   main.py sends the sharpest latest frame only when the signature moved
#   (or a heartbeat is due). Quality and width adapt to motion: a still
#   screen goes out at full width and high JPEG quality so small text
#   stays readable, a fast-moving scene slightly smaller and softer so it
#   arrives sooner.

_SIGNATURE_SIZE = (160, 90)
_live_lock = threading.Lock()
_live_workers: dict = {}  # source -> _LiveCaptureWorker


def _signature_from_array(arr) -> np.ndarray:
    """HxWx3 uint8 frame -> 160x90 grayscale signature, by stride sampling.

    Sampling instead of resizing keeps the 60 FPS capture thread cheap even
    at 8K: it touches ~14k pixels, not 33 million.
    """
    h, w = arr.shape[0], arr.shape[1]
    ys = np.linspace(0, h - 1, _SIGNATURE_SIZE[1]).astype(np.intp)
    xs = np.linspace(0, w - 1, _SIGNATURE_SIZE[0]).astype(np.intp)
    sampled = arr[ys][:, xs].astype(np.float32)
    return sampled.mean(axis=2).astype(np.uint8)


def _encode_live_frame(img, quality: int, max_width: int):
    """PIL image -> (jpeg_bytes, signature)."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width > max_width:
        img = img.resize(
            (max_width, max(1, round(img.height * max_width / img.width))),
            PIL.Image.LANCZOS,
        )
    signature = np.asarray(
        img.resize(_SIGNATURE_SIZE, PIL.Image.BILINEAR).convert("L"),
        dtype=np.uint8,
    )
    buf = io.BytesIO()
    quality = max(40, min(98, int(quality)))
    # 4:4:4 chroma at high quality: coloured small text stays crisp.
    img.save(
        buf,
        format="JPEG",
        quality=quality,
        subsampling=0 if quality >= 90 else 1,
    )
    return buf.getvalue(), signature


def frame_change_score(before, after) -> float:
    """How much the picture changed between two signatures, 0-255.

    Mean absolute pixel change, with the share of strongly-changed pixels
    folded in so a small but important change (a dialog opening, a new
    message) is not averaged away by a large static background.
    """
    if before is None or after is None:
        return 255.0
    a = np.asarray(before, dtype=np.int16)
    b = np.asarray(after, dtype=np.int16)
    if a.shape != b.shape or a.size == 0:
        return 255.0
    diff = np.abs(a - b)
    strong = float(np.mean(diff >= 32)) * 64.0
    return float(diff.mean()) + strong


class _LiveCaptureWorker(threading.Thread):
    """Captures one source at a target FPS, keeping only the newest frame."""

    def __init__(self, source: str, fps: float):
        super().__init__(daemon=True, name=f"live-capture-{source}")
        self.source = source
        self.fps = max(1.0, min(60.0, float(fps)))
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest = None  # (raw_bytes, size, mode, signature, taken_at, seq)
        self._seq = 0
        self._measured_fps = 0.0
        self._last_taken_at = 0.0
        self.error = ""

    def stop(self) -> None:
        self._stop_event.set()

    def _store(self, raw: bytes, size, mode: str, signature) -> None:
        now = time.monotonic()
        with self._lock:
            if self._last_taken_at:
                interval = now - self._last_taken_at
                if interval > 0:
                    instant = 1.0 / interval
                    self._measured_fps = (
                        instant
                        if not self._measured_fps
                        else self._measured_fps * 0.9 + instant * 0.1
                    )
            self._last_taken_at = now
            self._seq += 1
            self._latest = (raw, size, mode, signature, now, self._seq)
            self.error = ""

    def latest(self, timeout: float = 2.0):
        deadline = time.monotonic() + timeout
        while True:
            with self._lock:
                if self._latest is not None:
                    return self._latest
                error = self.error
            if error:
                raise RuntimeError(error)
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Live {self.source} capture produced no frame."
                )
            time.sleep(0.01)

    def stats(self) -> dict:
        with self._lock:
            latest = self._latest
            return {
                "source": self.source,
                "target_fps": self.fps,
                "measured_fps": round(self._measured_fps, 1),
                "resolution": (
                    f"{latest[1][0]}x{latest[1][1]}" if latest else ""
                ),
                "frames_captured": self._seq,
                "frame_age_s": (
                    round(time.monotonic() - latest[4], 3) if latest else None
                ),
                "error": self.error,
            }

    def run(self) -> None:
        interval = 1.0 / self.fps
        try:
            if self.source == "camera":
                self._run_camera(interval)
            else:
                self._run_screen(interval)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def _pace(self, deadline: float) -> float:
        now = time.monotonic()
        if deadline > now:
            self._stop_event.wait(deadline - now)
            return deadline
        return now  # behind schedule: drop the backlog, stay current

    def _run_screen(self, interval: float) -> None:
        if not _MSS:
            raise RuntimeError("mss is not installed. Run: pip install mss")
        with mss.mss() as sct:
            monitors = sct.monitors
            target = monitors[1] if len(monitors) > 1 else monitors[0]
            deadline = time.monotonic()
            while not self._stop_event.is_set():
                shot = sct.grab(target)
                raw = shot.rgb
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(
                    shot.size[1], shot.size[0], 3
                )
                self._store(raw, shot.size, "RGB", _signature_from_array(arr))
                deadline = self._pace(deadline + interval)

    def _run_camera(self, interval: float) -> None:
        if not _CV2:
            raise RuntimeError(
                "OpenCV (cv2) is not installed. Run: pip install opencv-python"
            )
        from core.cameras import Camera

        camera = Camera(_get_camera_index())
        try:
            deadline = time.monotonic()
            while not self._stop_event.is_set():
                frame = camera.read()
                if frame is None:
                    self.error = "Camera returned no frame."
                    self._stop_event.wait(0.25)
                    deadline = time.monotonic()
                    continue
                signature = _signature_from_array(frame)
                self._store(
                    frame.tobytes(),
                    (frame.shape[1], frame.shape[0]),
                    "BGR",
                    signature,
                )
                deadline = self._pace(deadline + interval)
        finally:
            try:
                camera.close()
            except Exception:
                pass


def _ensure_live_worker(source: str, capture_fps: float) -> _LiveCaptureWorker:
    with _live_lock:
        worker = _live_workers.get(source)
        if worker is not None and (
            not worker.is_alive() or abs(worker.fps - capture_fps) > 0.01
        ):
            worker.stop()
            worker = None
        if worker is None:
            worker = _LiveCaptureWorker(source, capture_fps)
            _live_workers[source] = worker
            worker.start()
        return worker


def capture_live_frame(
    source: str = "screen",
    quality: int = 92,
    max_width: int = 3840,
    capture_fps: float = 60.0,
):
    """Newest live frame: (jpeg_bytes, mime_type, signature, source).

    The capture thread runs continuously at ``capture_fps``; this encodes
    its latest native-resolution frame (downscaled only past ``max_width``,
    never upscaled) at the requested JPEG quality.
    """
    if not _PIL:
        raise RuntimeError("Pillow is not installed. Run: pip install pillow")
    source = "camera" if str(source).lower() == "camera" else "screen"
    worker = _ensure_live_worker(source, capture_fps)
    raw, size, mode, signature, _taken_at, _seq = worker.latest()
    if mode == "BGR":
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(size[1], size[0], 3)
        img = PIL.Image.fromarray(arr[:, :, ::-1].copy())
    else:
        img = PIL.Image.frombytes("RGB", size, raw)
    jpeg, _sig = _encode_live_frame(img, quality, max_width)
    return jpeg, "image/jpeg", signature, source


def live_capture_stats() -> dict:
    """Per-source capture stats: target/measured FPS, resolution, age."""
    with _live_lock:
        workers = dict(_live_workers)
    return {source: w.stats() for source, w in workers.items()}


def close_live_frame_source() -> None:
    """Stop all live capture threads and release the webcam."""
    with _live_lock:
        workers = list(_live_workers.values())
        _live_workers.clear()
    for worker in workers:
        worker.stop()
