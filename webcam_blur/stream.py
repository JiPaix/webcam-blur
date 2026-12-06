"""Stream subprocess: webcam -> person matting -> blurred or replaced background -> virtual camera.

The tray starts it (see worker.py) when an app opens a virtual camera and stops it when
the app is gone, so OpenCV, onnxruntime and the models are only in memory while a camera
is in use. It writes frames through the virtual camera's file descriptor, which the tray
opened and configured and hands over (the format cannot change under a reading app).

Protocol, as JSON lines:
- stdin, first line: {"camera": path, "fd": n, "mode": {width, height, fps, fourcc}, "settings": {…}}
- stdin, then: updated settings {"blur" (effect on), "sigma", "quality", "gpu" (bool), "cpu_reason",
  "background" ([file, stamp]: the image or video shown instead of the background, read again
  when the stamp changes, see files.py; or null to blur the background), "background_blur" (blur that file
  too)}, or {"stop": true}
- stdout: {"engine": …} whenever it changes; {"background_error": bool, "unreadable": [file,
  stamp] or null} about the chosen file: whether the background is blurred instead of showing
  it, and what could not be read, if that is why ("unreadable" is left out when no file is
  to be shown); {"error": <translation key>} before failing
"""

import gc
import json
import sys
import threading
import time

import cv2
import numpy as np

from . import matting, ncnn, v4l2
from .background import Background, BackgroundError, stop_all
from .files import UNKNOWN
from .models import QUALITY_MODELS


class StreamError(Exception):
    """Error whose message is a translation key."""


def blur_background(frame, alpha, sigma):
    h, w = frame.shape[:2]
    # Background-weighted blur: the person does not bleed into the blurred background.
    q = cv2.resize(frame, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    bg_w = 1.0 - cv2.resize(alpha, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(q * bg_w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(bg_w, (0, 0), sigma)[..., None] + 1e-4
    bg = cv2.resize(np.clip(num / den, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.blendLinear(frame, bg, alpha, 1.0 - alpha)


def replace_background(frame, alpha, background):
    return cv2.blendLinear(frame, background, alpha, 1.0 - alpha)


READ_PATIENCE = 5.0  # seconds a background file may take to read before the blur counts as what is shown


class Reading:
    """A background file being read, in a thread: a file on a network folder that stopped
    answering, or on a disk that has to wake up, must not freeze the camera's picture."""

    def __init__(self, asked, width, height, fps=30.0):
        self.asked = asked  # [file, stamp]
        self.done = threading.Event()
        self.lock = threading.Lock()
        self.background = None  # once done; None if the file cannot be read
        self.dropped = False
        self.thread = threading.Thread(target=self._read, args=(asked[0], width, height, fps), daemon=True,
                                       name="background-read")
        self.thread.start()

    def _read(self, path, width, height, fps):
        background = None
        try:
            background = Background(path, width, height, fps)
        except BackgroundError:
            pass
        except Exception as e:  # e.g. not enough memory for a huge picture
            print(f"reading the background {path}: {e!r}", file=sys.stderr, flush=True)
        with self.lock:
            if not self.dropped:
                self.background, background = background, None
        if background is not None:
            background.close(1)  # read too late: another file was chosen meanwhile
        self.done.set()

    def drop(self, wait=0):
        """Nobody wants this file any more. ``wait``: seconds given to the read to end (when
        the stream ends: see ChosenBackground.close())."""
        with self.lock:
            self.dropped = True
            background, self.background = self.background, None
        if background is not None:
            background.close(wait)
        if wait:
            self.thread.join(wait)


class ChosenBackground:
    """The image or video the settings ask for, read when what they ask for changes."""

    def __init__(self, width, height, stop=None, fps=30.0):
        self.size = (width, height, fps)  # the camera's: a video is not played faster
        self.stop = stop        # set when the stream has to end: nothing waits for a file past that
        self.asked = None       # [file, stamp], or None: no file to show
        self.reading = None     # the file asked for, while it is read
        self.since = 0.0        # since when
        self.background = None  # what is shown; None with no file, or one that cannot be read
        self.shown = None       # the file it is
        self.error = False      # a file is asked for and the blur is shown instead
        self.unreadable = None  # [file, stamp] that could not be read, if that is why

    def ask(self, asked, wait=False):
        """Called for every frame. True if this changed anything (reading a file takes time:
        not per-frame work). ``wait``: nothing was shown yet (the stream's first picture), so
        it waits for the file rather than starting with the blurred room for a moment."""
        changed = asked != self.asked
        if (changed and asked and self.asked and asked[0] == self.asked[0]
                and self.asked[1] == UNKNOWN and asked[1] is not None):
            # The disk had to wake up, and tells the file's stamp only now: this is the file
            # that was read, or is being read, not one to read again.
            if self.reading is not None:
                self.reading.asked = asked
            if self.unreadable is not None and self.unreadable[0] == asked[0]:
                self.unreadable = asked
            self.asked = asked
        elif changed:
            self.asked = asked
            if not asked:
                self.close()
                self.error, self.unreadable = False, None
            elif self.reading is None or self.reading.asked[0] != asked[0]:
                if self.reading is not None:
                    self.reading.drop()  # another file was chosen meanwhile
                self._read()
            # Else the file was written again while it is read (it is being copied, say): that
            # read goes on, and another follows. Starting over each time, a file that changes
            # every second and takes two to read would never be shown.
        if self.reading is not None:
            if wait and self.background is None:
                self._wait()
            if self.reading.done.is_set():
                # What was on show stayed until now, be it another background or the blur:
                # nothing stalls.
                reading, self.reading = self.reading, None
                previous, self.background, self.shown = self.background, reading.background, reading.asked[0]
                if previous is not None:
                    previous.close()
                self.error = self.background is None
                self.unreadable = reading.asked if self.error else None
                if self.error:
                    print(f"cannot read the background {asked[0]}", file=sys.stderr, flush=True)
                if reading.asked != self.asked:
                    self._read()  # written again meanwhile
                changed = True
            elif (not self.error and time.monotonic() - self.since >= READ_PATIENCE
                  and (self.background is None or self.shown != asked[0])):
                # Too long: the blur is what the camera shows for now, and the tray says so,
                # rather than the file chosen before going on for ever. The file is shown once
                # it is read. (The same file written again: its last version stays meanwhile.)
                if self.background is not None:
                    self.background.close()
                    self.background = None
                self.error = changed = True
                print(f"still reading the background {asked[0]}", file=sys.stderr, flush=True)
        return changed

    def _read(self):
        self.reading, self.since = Reading(self.asked, *self.size), time.monotonic()

    def _wait(self):
        deadline = self.since + READ_PATIENCE
        while not self.reading.done.wait(0.05):
            if time.monotonic() >= deadline or (self.stop is not None and self.stop.is_set()):
                return

    def close(self, wait=0):
        """``wait``: seconds given to a video's player, and to a file being read, to end. Asked
        for when the stream ends: a thread still inside OpenCV while Python ends makes Python
        before 3.14 abort."""
        if self.reading is not None:
            self.reading.drop(wait)
            self.reading = None
        if self.background is not None:
            self.background.close(wait)
            self.background = None


MAX_INTERVAL = 6


def matting_interval(fps, quality):
    """Run the model on every n-th frame: "low" updates the cut-out at least about 30 times a
    second, reusing it in between; the others run it on every frame. ``fps`` is the rate the
    webcam really delivers: many lower it in dim light (e.g. 60 -> 30)."""
    return max(1, int(fps * 1.1 / 30)) if quality == "low" else 1


def adapt_interval(n, base, load, model_time, rest_time, fps):
    """Run the model less often when it cannot keep up (e.g. "high" on a slow CPU): the video
    keeps the webcam's frame rate and the cut-out updates less often, instead of frames being
    dropped. ``load``: share of the last second spent processing; times in seconds."""
    n = max(n, base)
    if load > 0.95:  # no time left between frames: falling behind (two capture buffers absorb less)
        return min(n + 1, MAX_INTERVAL)
    if n > base and (model_time / (n - 1) + rest_time) * fps < 0.92:
        return n - 1  # room again, e.g. after a busy moment or switching to a lighter quality
    return n


def send(**message):
    print(json.dumps(message), flush=True)


def run(camera, out, mode, settings, stop):
    w, h = mode.width, mode.height
    cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)
    gpu = None
    chosen = ChosenBackground(w, h, stop, mode.fps)
    written = False  # no picture sent yet
    try:
        if not cap.isOpened():
            raise StreamError("error.open_camera")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*mode.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, mode.fps)
        # Two buffers: a frame where the model runs longer than a frame lasts (e.g. "high" on the
        # CPU) does not lose the next one; frames are still at most ~20 ms old when processed.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        cpu = None
        engine = None
        next_check = 0.0
        a, frame_no, interval = None, 0, 1
        frames, counted_since, fps, busy = 0, time.monotonic(), mode.fps, 0.0
        model_time = rest_time = 0.0  # moving averages, seconds per frame
        while not stop.is_set():
            now = time.monotonic()
            if now >= next_check:
                next_check = now + 1.0
                quality, use_gpu = settings.get("quality", "low"), settings.get("gpu", False)
                if frames >= 10:
                    elapsed = now - counted_since
                    fps, load = frames / elapsed, busy / elapsed
                    frames, counted_since, busy = 0, now, 0.0
                    interval = adapt_interval(interval, matting_interval(fps, quality), load,
                                              model_time, rest_time, fps)
                interval = max(interval, matting_interval(fps, quality))
                # The GPU model loads in a thread; the CPU covers the first frames.
                model = QUALITY_MODELS[quality]
                size = matting.gpu_input_size(w, h, quality)
                if gpu is not None and (not use_gpu or (gpu.model, gpu.width, gpu.height) != (model, *size)):
                    gpu.close()  # GPU turned off, or quality changed
                    gpu = None
                if use_gpu and gpu is None:
                    gpu = ncnn.GpuMatter(*size, model)
                if gpu is None:
                    current = settings.get("cpu_reason", "cpu")
                else:
                    current = "gpu" if gpu.ready() else "gpu_" + gpu.status
                if current != engine:
                    engine = current
                    send(engine=engine)
                if current == "gpu" and cpu is not None:
                    cpu = None  # the GPU took over: free the CPU model (~80 MB)
                    gc.collect()
                    matting.release_memory()
            if not cap.grab():  # waits for the next frame
                raise StreamError("error.read_camera")
            started, matted = time.monotonic(), 0.0  # busy from here: decoding, matting, background
            ok, frame = cap.retrieve()
            if not ok:
                raise StreamError("error.read_camera")
            frames += 1
            if frame.shape[1] != w or frame.shape[0] != h:
                frame = cv2.resize(frame, (w, h))
            reading = time.monotonic()
            if chosen.ask(settings.get("background") if settings["blur"] else None, wait=not written):
                waited = time.monotonic() - reading  # left out of the load, and of the frame rate
                started += waited
                counted_since += waited
                if chosen.asked:
                    send(background_error=chosen.error, unreadable=chosen.unreadable)
                else:  # no file to show now: what is known of the chosen one still holds
                    send(background_error=False)
            background = chosen.background
            if settings["blur"]:
                if a is None or frame_no % interval == 0:
                    matting_started = time.monotonic()
                    a = gpu.alpha(frame) if gpu is not None and gpu.ready() else None
                    if a is None:
                        model = QUALITY_MODELS[quality]
                        if cpu is None or cpu.model != model:  # first frames, GPU failed, quality changed
                            loading = time.monotonic()
                            cpu = matting.CpuMatter(matting.CpuMatter.create_session(model=model),
                                                    model=model)
                            loaded = time.monotonic() - loading  # not per-frame work: left out of the load
                            started += loaded
                            matting_started += loaded
                            counted_since += loaded  # nor a slower webcam
                        cpu.set_width(matting.CPU_WIDTH[quality])
                        a = cpu.alpha(frame)
                    matted = time.monotonic() - matting_started
                    model_time = 0.8 * model_time + 0.2 * matted
                frame_no += 1
                if background is None:
                    frame = blur_background(frame, a, settings["sigma"])
                else:
                    sigma = settings["sigma"] if settings.get("background_blur") else None
                    frame = replace_background(frame, a, background.frame(sigma))
            else:
                a = None  # the cut-out of a moment ago must not serve when the effect comes back
            out.write(frame)
            written = True
            spent = time.monotonic() - started
            busy += spent
            rest_time = 0.8 * rest_time + 0.2 * (spent - matted)
    finally:
        cap.release()
        if gpu is not None:
            gpu.close()
        stop_all()  # an ffmpeg stuck on a file would stay behind, and hold the thread that waits for it
        chosen.close(1)


def main():
    cv2.setNumThreads(matting.CV_THREADS)
    init = json.loads(sys.stdin.readline())
    settings = dict(init["settings"])
    stop = threading.Event()

    def read_commands():
        for line in sys.stdin:
            message = json.loads(line)
            if message.get("stop"):
                break
            settings.update(message)
        stop.set()  # asked to stop, or the tray went away (end of stdin)

    threading.Thread(target=read_commands, daemon=True).start()
    mode = v4l2.Mode(**init["mode"])
    out = v4l2.LoopbackOutput.attach(init["fd"], mode.width, mode.height)
    try:
        run(init["camera"], out, mode, settings, stop)
    except StreamError as e:
        send(error=str(e))
        sys.exit(2)
    finally:
        out.close()


if __name__ == "__main__":
    main()
