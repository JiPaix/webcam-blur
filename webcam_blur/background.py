"""The picture shown instead of the real background: an image, or a video played in a loop.

Images (JPEG, PNG, WebP, TIFF…) are read by OpenCV. Videos (MP4, MKV, WebM, MOV, AVI…),
animations (GIF, WebP, APNG) and the photos OpenCV does not read (HEIC, AVIF) are read by
the ffmpeg command, in a process of its own:
- OpenCV reads videos or not depending on how the distribution built it (Arch builds it
  without FFmpeg), the command reads them everywhere, the same way;
- a file that hangs (a network folder that stopped answering) or that crashes its decoder
  takes that process with it, not the camera's stream.
What a file is comes from reading it, not from its name.

Needs OpenCV: stream subprocess only. The settings window runs this module as a throwaway
process to check a chosen file and get its preview:

    python -m webcam_blur.background FILE WIDTH HEIGHT

prints {"ok": true, "video": bool, "preview": <PNG in base64>}, or {"ok": false}.
"""

import base64
import fcntl
import json
import os
import re
import select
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
SLOWEST = 0.1       # pictures a second: a slideshow that changes every 10 s
REOPEN_EVERY = 1.0  # seconds between two attempts to play again a video that cannot be read at its end
FFMPEG_TIMEOUT = 30  # seconds ffprobe gets to tell what a file is, and ffmpeg to give a first picture
HEIF_BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"hevm", b"hevs", b"mif1", b"mif2", b"msf1",
               b"avif", b"avis"}
# FFmpeg draws text files as on a terminal of old, a few characters more per picture: any
# notes.txt would be a video.
TEXT_CODECS = {"ansi", "bintext", "xbin", "idf"}


class BackgroundError(Exception):
    """The file is missing, or is not an image or a video that can be read."""


def cover(image, width, height):
    """``image`` scaled to fill ``width``x``height``; what sticks out is cropped, centred."""
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    cw, ch = max(1, min(w, round(width / scale))), max(1, min(h, round(height / scale)))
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
    together: from 7.0 on. Before, it gives the first tile for the whole photo."""
    number = re.match(r"ffmpeg version n?(\d+)\.", version)
    return number is None or int(number.group(1)) >= 7  # no number: built from the development branch


def source(path):
    """The file, as ffmpeg and ffprobe are told: never taken for an option or an address."""
    return "file:" + os.path.abspath(path)


def rate_of(text):
    """Pictures a second from ffprobe's "30000/1001"; 0 if it does not say."""
    try:
        number, _, per = text.partition("/")
        rate = float(number) / float(per or 1)
    except (ValueError, ZeroDivisionError, AttributeError):
        return 0.0
    return rate if 0 < rate < float("inf") else 0.0


def probe(path):
    """What ffprobe makes of the file: {"codec", "pictures" (1, or 2 for any more), "rate"
    (pictures a second, 0 if unknown)}. None if it sees no picture in it, or is not installed."""
    command = shutil.which("ffprobe")
    if command is None:
        return None
    try:
        answer = subprocess.run(
            [command, "-v", "error", "-select_streams", "v:0", "-count_packets", "-read_intervals", "%+#2",
             "-show_entries", "stream=codec_name,r_frame_rate,avg_frame_rate,nb_read_packets", "-of", "json",
             source(path)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            timeout=FFMPEG_TIMEOUT).stdout
        stream = json.loads(answer)["streams"][0]
        # The smallest step between two pictures (animations hold some longer than others)
        # rather than the average.
        return {"codec": str(stream.get("codec_name", "")), "pictures": int(stream.get("nb_read_packets", 0)),
                "rate": max(rate_of(stream.get("r_frame_rate")), rate_of(stream.get("avg_frame_rate")))}
    except (OSError, subprocess.SubprocessError, ValueError, LookupError, TypeError, AttributeError):
        return None


def ffmpeg_still(path):
    """A picture read with the ffmpeg command, or None: the formats OpenCV does not read. HEIC
    and AVIF photos are saved cut in tiles by phones: the command puts them together, and
    the photo upright."""
    command = shutil.which("ffmpeg")
    if command is None:
        return None
    try:
        if is_heif(path):
            version = subprocess.run([command, "-version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, timeout=FFMPEG_TIMEOUT).stdout
            if not puts_tiles_together(version):
                return None  # rather than the first tile shown for the whole photo
        picture = subprocess.run(
            [command, "-v", "error", "-nostdin", "-i", source(path), "-frames:v", "1",
             "-f", "image2pipe", "-c:v", "bmp", "-pix_fmt", "bgr24", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=FFMPEG_TIMEOUT).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR) if picture else None


def play_command(command, path, width, height, rate):
    """ffmpeg writing the video's pictures one after the other, once through: ``rate`` a
    second, upright, scaled to fill ``width``x``height`` (what sticks out is cropped, centred),
    as raw BGR. ``dar`` is the shape the picture is shown in: camcorder and DVD videos have
    pixels that are not square."""
    fill = (f"fps={rate:.6g},scale=w='max({width},ceil({height}*dar))':h='max({height},ceil({width}/dar))',"
            f"setsar=1,crop={width}:{height}")
    return [command, "-v", "error", "-nostdin", "-threads", str(DECODER_THREADS), "-i", source(path),
            "-map", "0:v:0", "-an", "-sn", "-dn", "-vf", fill, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]


class Background:
    """An image or a video file, scaled to the camera's size. A video plays in its own
    thread, at its own pace (at most ``fps`` pictures a second: the camera's), and starts
    again at the end."""

    def __init__(self, path, width, height, fps=30.0):
        self.path, self.size = path, (width, height)
        self.sigma = None  # blur asked for by the last frame() call
        self.reblurred = None  # (picture, sigma, result): a blur the picture on show did not come with
        self.stop = threading.Event()
        self.wanted = threading.Event()  # the stream took the last picture: the next one is worth making
        self.thread = None
        self.proc = None  # ffmpeg, playing the video
        self.lock = threading.Lock()  # for ``proc``
        if not os.path.isfile(path):  # also keeps out what would never finish reading: pipes, devices
            raise BackgroundError(path)
        seen = None if is_photo(path) else probe(path)
        if seen is not None and seen["codec"] in TEXT_CODECS:
            raise BackgroundError(path)
        self.video = seen is not None and seen["pictures"] >= 2
        if self.video:
            self.rate = min(max(seen["rate"] or DEFAULT_FPS, SLOWEST), fps if fps > 0 else 30.0)
            first = self._start() and self._read(time.monotonic() + FFMPEG_TIMEOUT)
            if first is None or first is False:
                self._end()
                raise BackgroundError(path)
            self._show(first)
            self.thread = threading.Thread(target=self._play, daemon=True, name="background")
            self.thread.start()
        else:
            try:
                # Photos say which way up they are: imread turns them.
                image = cv2.imread(path, cv2.IMREAD_COLOR)
                if image is None and (seen is not None or is_heif(path) or is_photo(path)):
                    image = ffmpeg_still(path)  # never a file ffprobe sees no picture in: see TEXT_CODECS
                if image is None:
                    raise BackgroundError(path)
                self._show(cover(image, width, height))
            except cv2.error as e:  # e.g. more pixels than OpenCV accepts
                raise BackgroundError(path) from e

    def _show(self, image):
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

    def _start(self):
        """Start ffmpeg on the file, from its first picture. False if that cannot be."""
        command = shutil.which("ffmpeg")
        if command is None:
            return False
        try:
            proc = subprocess.Popen(play_command(command, self.path, *self.size, self.rate), bufsize=0,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError:
            return False
        try:  # a larger pipe: fewer round trips per picture
            fcntl.fcntl(proc.stdout.fileno(), getattr(fcntl, "F_SETPIPE_SZ", 1031), 1 << 20)
        except OSError:
            pass
        with self.lock:
            self.proc = proc
        return True

    def _end(self):
        """Stop ffmpeg, if it runs."""
        with self.lock:
            proc, self.proc = self.proc, None
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass
            proc.stdout.close()
            proc.wait()

    def _read(self, deadline=None):
        """The next picture from ffmpeg; None at the end of the video, when asked to stop, or
        past ``deadline``."""
        with self.lock:
            proc = self.proc
        if proc is None:
            return None
        width, height = self.size
        picture = bytearray(width * height * 3)
        view, got, pipe = memoryview(picture), 0, proc.stdout
        try:
            while got < len(picture):
                if self.stop.is_set() or (deadline is not None and time.monotonic() > deadline):
                    return None
                if not select.select([pipe], [], [], 0.25)[0]:
                    continue  # nothing yet: ffmpeg is decoding, or waits for a disk
                count = pipe.readinto(view[got:])
                if not count:
                    return None
                got += count
        except (OSError, ValueError):  # closed meanwhile
            return None
        return np.frombuffer(picture, np.uint8).reshape(height, width, 3)

    def _play(self):
        """Show a picture every 1/rate second. ffmpeg decodes ahead by one: it waits for its
        pictures to be taken."""
        period = 1 / self.rate
        due = time.monotonic()  # when the picture on show was due
        try:
            while True:
                due += period
                now = time.monotonic()
                if due < now - period:
                    due = now  # decoding slower than the video plays: it slows down, nothing piles up
                if self.stop.wait(max(0.0, due - now)):
                    return
                frame = self._read()
                while frame is None:  # the end: play it again
                    self._end()
                    if self.stop.is_set():
                        return
                    frame = self._start() and self._read(time.monotonic() + FFMPEG_TIMEOUT)
                    if frame is None or frame is False:
                        # The file cannot be read right now (a network folder's hiccup): the
                        # last picture stays, until it can. If the file is gone for good, the
                        # stream is told so and closes this.
                        frame = None
                        self._end()
                        if self.stop.wait(REOPEN_EVERY):
                            return
                        due = time.monotonic()
                # Nobody took the last picture (a video faster than the webcam): this one is
                # not worth blurring.
                if not self.wanted.is_set():
                    continue
                self.wanted.clear()  # before making it: a request that comes meanwhile is for the next one
                try:
                    self._show(frame)
                except Exception as e:  # one picture that cannot be shown does not end the video
                    print(f"background {self.path}: {e!r}", file=sys.stderr, flush=True)
        finally:
            self._end()

    def close(self, wait=0):
        """Stops the player. Without waiting for it, unless asked: the stream closes a
        background between two frames."""
        self.stop.set()
        if self.thread is None:
            return
        with self.lock:
            proc = self.proc
        if proc is not None:
            try:
                proc.kill()  # the player, waiting for a picture, sees the end at once
            except OSError:
                pass
        if wait:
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
