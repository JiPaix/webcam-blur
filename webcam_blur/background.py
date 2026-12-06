"""The picture shown instead of the real background: an image, or a video played in a loop.

OpenCV reads both, with FFmpeg behind it: video files (MP4, MKV, WebM, MOV, AVI…),
animations (GIF, WebP, APNG) and images (JPEG, PNG, WebP, AVIF, JPEG XL…). What a file is
comes from reading it, not from its name.

Needs OpenCV: stream subprocess only. The settings window runs this module as a throwaway
process to check a chosen file and get its preview:

    python -m webcam_blur.background FILE WIDTH HEIGHT

prints {"ok": true, "video": bool, "preview": <PNG in base64>}, or {"ok": false}.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

# FFmpeg starts one decoding thread per core by default: about 60 MB more on a 1080p video,
# for a speed a background does not need.
DECODER_THREADS = 2
DEFAULT_FPS = 25.0  # for files that do not say theirs
LONGEST_PICTURE = 60.0  # seconds; a longer gap between two pictures is taken for a wrong timestamp
REOPEN_EVERY = 1.0  # seconds between two attempts to play again a video that cannot be opened at its end
STILL_TIMEOUT = 30  # seconds the ffmpeg command gets to read a photo
HEIF_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"mif1", b"mif2", b"msf1",
               b"avif", b"avis"}
# FFmpeg draws text files as on a terminal of old, a few characters more per picture: any
# notes.txt would be a video.
TEXT_CODECS = (b"ansi", b"bint", b"xbin", b"idf ", b"idf\0")


class BackgroundError(Exception):
    """The file is missing, or is not an image or a video OpenCV can read."""


def cover(image, width, height, aspect=1.0):
    """``image`` scaled to fill ``width``x``height``; what sticks out is cropped, centred.
    ``aspect``: how much wider than high its pixels are shown (camcorder and DVD videos)."""
    h, w = image.shape[:2]
    scale = max(width / (w * aspect), height / h)
    cw, ch = max(1, min(w, round(width / scale / aspect))), max(1, min(h, round(height / scale)))
    x, y = (w - cw) // 2, (h - ch) // 2
    image = image[y:y + ch, x:x + cw]  # cropped first: what is thrown away is not scaled
    if (cw, ch) == (width, height):
        return image.copy()
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def blur(image, sigma):
    """Blurred like the real background is: ``sigma`` in quarter-resolution pixels."""
    h, w = image.shape[:2]
    small = cv2.resize(image, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma), (w, h), interpolation=cv2.INTER_LINEAR)


def open_video(path):
    """With FFmpeg and nothing else. OpenCV's other readers are no help here: GStreamer takes
    over a minute to give up on a subtitle file, and the reader of numbered pictures takes
    photo_0001.jpg for the start of a video made of the folder's photo_0002.jpg, photo_0003.jpg…"""
    threads = getattr(cv2, "CAP_PROP_N_THREADS", None)  # OpenCV >= 4.6
    if threads is not None:
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG, [threads, DECODER_THREADS])
    else:
        cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
    if cap.isOpened() and codec_of(cap) in TEXT_CODECS:
        cap.release()
    return cap


def is_heif(path):
    """HEIC and AVIF photos, by the brands in their first bytes (MP4 and MOV videos come in
    the same box, with other brands)."""
    try:
        with open(path, "rb") as file:
            head = file.read(64)
    except OSError:
        return False
    if head[4:8] != b"ftyp":
        return False
    end = min(int.from_bytes(head[:4], "big"), len(head))
    return bool(HEIF_BRANDS & ({head[8:12]} | {head[i:i + 4] for i in range(16, end - 3, 4)}))


def puts_tiles_together(version):
    """Whether the ffmpeg command that answers ``version`` to -version puts a photo's tiles
    together: from 7.0 on. Before, it gives the first tile, like OpenCV."""
    number = re.match(r"ffmpeg version n?(\d+)\.", version)
    return number is None or int(number.group(1)) >= 7  # no number: built from the development branch


def ffmpeg_still(path):
    """A HEIC or AVIF photo read with the ffmpeg command, or None. Phones save them cut in
    tiles: the command puts the tiles together and the photo upright, where OpenCV's FFmpeg
    reader gives the first tile for the whole picture."""
    command = shutil.which("ffmpeg")
    if command is None:
        return None
    try:
        version = subprocess.run([command, "-version"], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                 timeout=STILL_TIMEOUT).stdout
        if not puts_tiles_together(version):
            return None
        picture = subprocess.run(
            [command, "-v", "error", "-nostdin", "-i", "file:" + os.path.abspath(path), "-frames:v", "1",
             "-f", "image2pipe", "-c:v", "bmp", "-pix_fmt", "bgr24", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=STILL_TIMEOUT).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR) if picture else None


def is_photo(path):
    """A JPEG, by its first bytes. One may hold a second picture (the light map of HDR photos,
    a depth map), which FFmpeg reads as the next picture of a video, unless the file is
    named .jpg: the photo would flicker. Motion JPEG videos begin the same, hence their names."""
    if path.lower().endswith((".mjpeg", ".mjpg")):
        return False
    try:
        with open(path, "rb") as file:
            return file.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False


def codec_of(cap):
    return (int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF).to_bytes(4, "little")


class Background:
    """An image or a video file, scaled to the camera's size. A video plays in its own
    thread, at its own frame rate, and starts again at the end."""

    def __init__(self, path, width, height):
        self.path, self.size = path, (width, height)
        self.sigma = None  # blur asked for by the last frame() call
        self.reblurred = None  # (picture, sigma, result): a blur the picture on show did not come with
        self.stop = threading.Event()
        self.wanted = threading.Event()  # the stream took the last picture: the next one is worth making
        self.thread = None
        self.aspect = 1.0  # of a video's pixels
        if not os.path.isfile(path):  # also keeps out what would never finish reading: pipes, devices
            raise BackgroundError(path)
        try:
            cap, frames, times = open_video(path), [], []
            while cap.isOpened() and len(frames) < 2 and not (frames and is_photo(path)):
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            self.video = len(frames) == 2
            if self.video:
                # The average time per picture: used where the file gives no time for a picture.
                fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
                self.period = 1 / (fps if 0 < fps <= 240 else DEFAULT_FPS)
                # How long a GIF lasts tells how long its last picture stays (they often pause
                # there). Not for videos: the file may last longer than its pictures (the sound
                # goes on, the file was cut short), and the last one would freeze for that long.
                self.length = count / fps if codec_of(cap) == b"gif " and fps > 0 and 0 < count < 1e9 else None
                wide, high = cap.get(cv2.CAP_PROP_SAR_NUM), cap.get(cv2.CAP_PROP_SAR_DEN)
                if wide > 0 and high > 0 and 0.2 < wide / high < 5:
                    self.aspect = wide / high
                    # OpenCV turns the pictures of a video filmed sideways: their pixels with them.
                    if cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) and cap.get(cv2.CAP_PROP_ORIENTATION_META) in (90, 270):
                        self.aspect = high / wide
                self._show(frames[0])
            else:
                cap.release()
                # Photos say which way up they are; imread turns them, FFmpeg does not.
                image = cv2.imread(path, cv2.IMREAD_COLOR)
                if image is None and is_heif(path):
                    image = ffmpeg_still(path)  # not the frame read above: it may be one tile of the photo
                elif image is None and frames:
                    image = frames[0]  # formats only FFmpeg reads
                if image is None:
                    raise BackgroundError(path)
                self._show(image)
        except cv2.error as e:  # e.g. more pixels than OpenCV accepts
            raise BackgroundError(path) from e
        if self.video:
            self.thread = threading.Thread(target=self._play, args=(cap, frames[1], times), daemon=True,
                                           name="background")
            self.thread.start()

    def _show(self, image):
        image = cover(image, *self.size, self.aspect)
        sigma = self.sigma
        self.current = (image, sigma, blur(image, sigma) if sigma else image)

    def frame(self, sigma=None):
        """The background right now (BGR, the camera's size), blurred if ``sigma``."""
        self.sigma = sigma
        self.wanted.set()
        image, blurred, shown = self.current
        if blurred != sigma:
            # The blur was changed since this picture was made (a video's next pictures come
            # with it): done here, once per picture.
            again = self.reblurred
            if again is None or again[0] is not image or again[1] != sigma:
                again = self.reblurred = (image, sigma, blur(image, sigma) if sigma else image)
            shown = again[2]
        return shown

    def _play(self, cap, frame, times):
        """Show each picture when the file says it is due (animations may hold some longer than
        others). ``frame``: the second one, already read; ``times``: the first two's, in seconds."""
        due = time.monotonic()  # when the picture on show was due
        first, pending = times
        at = first  # the time, in the file, of the picture on show
        try:
            while True:
                gap = None
                if frame is None:
                    if not cap.grab():  # the end: play it again
                        cap.release()
                        cap = open_video(self.path)
                        while not cap.grab():
                            # The file cannot be read right now (a network folder's hiccup): the
                            # last picture stays, until it can. If the file is gone for good, the
                            # stream is told so and closes this.
                            cap.release()
                            if self.stop.wait(REOPEN_EVERY):
                                return
                            cap = open_video(self.path)
                            due = time.monotonic()
                        # A GIF's last picture stays until the end of the file.
                        gap = first + self.length - at if self.length else 0.0
                        first = pending = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                    else:
                        pending = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if gap is None:
                    gap = pending - at
                if not 0 < gap <= LONGEST_PICTURE:
                    gap = self.period  # the file does not say
                at = pending
                due += gap
                now = time.monotonic()
                if due < now - gap:
                    due = now  # decoding slower than the video plays: it slows down, nothing piles up
                if self.stop.wait(due - now):
                    return
                # Nobody took the last picture (a video faster than the webcam): this one is
                # decoded, since the next ones build on it, but not converted and scaled.
                if frame is None and not self.wanted.is_set():
                    continue
                self.wanted.clear()  # before making it: a request that comes meanwhile is for the next one
                if frame is None:
                    ok, frame = cap.retrieve()
                    if not ok:
                        frame = None
                        continue
                try:
                    self._show(frame)
                except Exception as e:  # one picture that cannot be shown (damaged file) does not end the video
                    print(f"background {self.path}: {e!r}", file=sys.stderr, flush=True)
                frame = None
        finally:
            cap.release()

    def close(self, wait=0):
        """Stops the player. Without waiting for it, unless asked: the stream closes a
        background between two frames, and a player stuck on a network folder would hold
        the camera's picture."""
        self.stop.set()
        if wait and self.thread is not None:
            self.thread.join(wait)


def main():
    path, width, height = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    try:
        background = Background(path, width, height)
    except BackgroundError:
        print(json.dumps({"ok": False}))
        return
    image = background.frame()
    background.close(1)  # see stream.py: not left running while Python ends
    preview = base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()
    print(json.dumps({"ok": True, "video": background.video, "preview": preview}))


if __name__ == "__main__":
    main()
