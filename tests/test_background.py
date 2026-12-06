"""Images and videos shown instead of the background (no kernel module needed)."""

import base64
import json
import os
import shutil
import signal
import struct
import subprocess
import time

import cv2
import numpy as np
import pytest

from webcam_blur.background import Background, BackgroundError, blur, cover
from webcam_blur.cameras import Camera
from webcam_blur.config import Config
from webcam_blur.files import UNKNOWN, Stamps, file_stamp
from webcam_blur.proc import module_command
from webcam_blur import stream
from webcam_blur.stream import ChosenBackground
from webcam_blur.worker import CameraWorker

RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)  # BGR


def halves(width, height, left=RED, right=BLUE):
    image = np.empty((height, width, 3), np.uint8)
    image[:, :width // 2] = left
    image[:, width // 2:] = right
    return image


def checkerboard(width, height, square=32):
    yy, xx = np.mgrid[0:height, 0:width]
    grey = np.where((yy // square + xx // square) % 2 == 0, 40, 220).astype(np.uint8)
    return np.repeat(grey[..., None], 3, axis=2)


def sharpness(image):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0)).mean())


def write_image(path, image):
    assert cv2.imwrite(str(path), image)
    return str(path)


def write_video(path, frames, fps, *options):
    """A video of these pictures, made by the ffmpeg command (which videos need anyway)."""
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("videos need the ffmpeg and ffprobe commands")
    h, w = frames[0].shape[:2]
    made = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "mjpeg", "-q:v", "2", *options, str(path)],
                          input=b"".join(frame.tobytes() for frame in frames))
    assert made.returncode == 0
    return str(path)


def grey(level, width=64, height=36):
    return np.full((height, width, 3), level, np.uint8)


def close_to(image, colour, tolerance=12):
    return bool((np.abs(image.astype(np.int16) - colour) <= tolerance).all())


# --- Fitting and blurring -----------------------------------------------------------

def test_cover_crops_what_sticks_out():
    thirds = np.hstack([grey(0, 100, 100), grey(128, 100, 100), grey(255, 100, 100)])  # 300x100
    assert (cover(thirds, 100, 100) == 128).all(), "wider than the camera: the sides go"
    assert (cover(np.rot90(thirds), 100, 100) == 128).all(), "taller: top and bottom go"


def test_cover_scales_to_the_camera_size():
    small, large = halves(64, 36), halves(2560, 1440)
    for image in (small, large):
        out = cover(image, 1280, 720)
        assert out.shape == (720, 1280, 3)
        assert close_to(out[:, :600], RED) and close_to(out[:, 680:], BLUE)
    same = cover(small, 64, 36)
    assert (same == small).all() and same is not small


def test_cover_of_a_thin_strip():
    strip = np.full((500, 1, 3), 128, np.uint8)  # a gradient one pixel wide, say
    assert (cover(strip, 2560, 1080) == 128).all()
    assert cover(strip.transpose(1, 0, 2), 128, 54).shape == (54, 128, 3)


def test_blur_strengths_are_ordered():
    image = checkerboard(640, 360)
    values = [sharpness(blur(image, sigma)) for sigma in (3.0, 6.0, 12.0)]
    assert 0.5 * sharpness(image) > values[0] > values[1] > values[2]


# --- Images -------------------------------------------------------------------------

def test_image(tmp_path):
    background = Background(write_image(tmp_path / "bg.png", halves(320, 240)), 640, 360)
    assert not background.video and background.thread is None
    frame = background.frame()
    assert frame.shape == (360, 640, 3) and frame.dtype == np.uint8
    assert close_to(frame[:, :300], RED) and close_to(frame[:, 340:], BLUE)
    assert background.frame() is frame, "scaled once, not for every frame"
    background.close()


def test_image_blurred_on_request(tmp_path):
    background = Background(write_image(tmp_path / "bg.png", checkerboard(640, 360)), 640, 360)
    sharp = background.frame()
    blurred = background.frame(6.0)
    assert sharpness(blurred) < 0.3 * sharpness(sharp)
    assert background.frame(6.0) is blurred, "blurred once, not for every frame"
    assert sharpness(background.frame(12.0)) < sharpness(blurred), "the strength follows the setting"
    assert sharpness(background.frame()) == sharpness(sharp)


def with_orientation(jpeg, orientation):
    """The JPEG with the Exif note cameras write to say which way up the photo is."""
    exif = b"Exif\0\0II*\0" + struct.pack("<IHHHIHHI", 8, 1, 0x0112, 3, 1, orientation, 0, 0)
    return jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif + jpeg[2:]


def test_photo_is_shown_the_right_way_up(tmp_path):
    ok, jpeg = cv2.imencode(".jpg", halves(200, 100))
    assert ok
    path = tmp_path / "phone.jpg"
    path.write_bytes(with_orientation(jpeg.tobytes(), 6))  # held upright: to be turned a quarter clockwise
    frame = Background(str(path), 100, 200).frame()
    assert close_to(frame[:80], RED, 40) and close_to(frame[120:], BLUE, 40), "what was left is now on top"


@pytest.mark.parametrize("extension", ["jpg", "png", "webp", "bmp", "tiff"])
def test_image_formats(tmp_path, extension):
    path = write_image(tmp_path / f"bg.{extension}", halves(320, 180))
    frame = Background(path, 320, 180).frame()
    assert close_to(frame[:, :150], RED, 30) and close_to(frame[:, 170:], BLUE, 30)


def test_file_type_comes_from_its_content(tmp_path):
    png = tmp_path / "bg.png"
    write_image(png, halves(320, 180))
    renamed = png.rename(tmp_path / "holiday.mp4")
    assert not Background(str(renamed), 320, 180).video


def test_videos_do_not_go_through_opencv(tmp_path, video, monkeypatch):
    """Whether OpenCV reads videos depends on who built it (Arch's does not, through FFmpeg);
    its other readers play scan_0002, scan_0003… after a numbered photo."""
    def unused(*arguments):
        raise AssertionError("OpenCV's video reader")

    monkeypatch.setattr(cv2, "VideoCapture", unused)
    for number in (1, 2, 3):
        write_image(tmp_path / f"scan_000{number}.bmp", grey(60 * number))
    photo = Background(str(tmp_path / "scan_0001.bmp"), 64, 36)
    assert not photo.video and close_to(photo.frame(), 60)
    played = Background(video, 64, 36)
    played.close(2)
    assert played.video


def test_video_without_the_ffmpeg_commands_is_refused(video, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda command: None)
    with pytest.raises(BackgroundError):
        Background(video, 64, 36)


def test_text_is_not_a_video(tmp_path):
    """FFmpeg would draw them, as on a terminal of old."""
    notes = tmp_path / "notes.txt"
    notes.write_text("".join(f"line {i} of some notes, nothing to show\n" for i in range(80)))
    art = tmp_path / "info.nfo"
    art.write_text("\x1b[1;31m####\x1b[0m\n" * 60)
    subtitles = tmp_path / "film.srt"
    subtitles.write_text("".join(f"{i}\n00:00:{i:02d},000 --> 00:00:{i:02d},900\nHello\n\n" for i in range(1, 40)))
    for path in (notes, art, subtitles):
        start = time.monotonic()
        with pytest.raises(BackgroundError):
            Background(str(path), 320, 180)
        assert time.monotonic() - start < 5, f"{path.name} should be refused at once"


def tiled_photo(tmp_path, name):
    """A photo in four colours, cut in tiles as phones save theirs."""
    import shutil
    import subprocess
    if not shutil.which("heif-enc") or not shutil.which("ffmpeg"):
        pytest.skip("needs the heif-enc and ffmpeg commands")
    source = write_image(tmp_path / "quarters.png", np.vstack([
        np.hstack([np.full((768, 1024, 3), RED, np.uint8), np.full((768, 1024, 3), GREEN, np.uint8)]),
        np.hstack([np.full((768, 1024, 3), BLUE, np.uint8), np.full((768, 1024, 3), 255, np.uint8)])]))
    path = str(tmp_path / name)
    made = subprocess.run(["heif-enc", "--cut-tiles", "512", *(["-A"] if name.endswith(".avif") else []),
                           source, "-o", path], capture_output=True)
    if made.returncode or not os.path.exists(path):
        pytest.skip("this heif-enc cannot make the file")
    return path


@pytest.mark.parametrize("name", ["photo.heic", "photo.avif"])
def test_photo_cut_in_tiles_is_whole(tmp_path, name):
    """Not its first tile, which is all OpenCV's FFmpeg reader sees of it."""
    image = Background(tiled_photo(tmp_path, name), 640, 480).frame()
    for (x, y), colour in (((40, 40), RED), ((600, 40), GREEN), ((40, 440), BLUE), ((600, 440), (255, 255, 255))):
        assert close_to(image[y - 20:y + 20, x - 20:x + 20], colour, 40), f"{name} at {x},{y}"


def test_photo_cut_in_tiles_without_ffmpeg_is_refused(tmp_path, monkeypatch):
    """Rather than taken for readable and shown as its first tile."""
    import shutil
    path = tiled_photo(tmp_path, "photo.heic")
    if cv2.imread(path, cv2.IMREAD_COLOR) is not None:
        pytest.skip("this OpenCV reads HEIC by itself")
    monkeypatch.setattr(shutil, "which", lambda command: None)
    with pytest.raises(BackgroundError):
        Background(path, 640, 480)


def test_old_ffmpeg_is_not_trusted_with_tiles():
    from webcam_blur.background import puts_tiles_together
    assert not puts_tiles_together("ffmpeg version 6.1.1-3ubuntu5 Copyright (c) 2000-2023 the FFmpeg developers")
    assert not puts_tiles_together("ffmpeg version 4.4.2-0ubuntu0.22.04.1 Copyright")
    assert puts_tiles_together("ffmpeg version 7.0.2 Copyright")
    assert puts_tiles_together("ffmpeg version n9.1 Copyright (c) 2000-2026 the FFmpeg developers")
    assert puts_tiles_together("ffmpeg version N-118193-g2a9d5b2b0c Copyright")


def test_heif_is_told_from_mp4(tmp_path, video):
    from webcam_blur.background import is_heif
    heic = tmp_path / "photo.heic"
    heic.write_bytes(b"\x00\x00\x00\x1cftypheic\x00\x00\x00\x00mif1heic" + bytes(40))
    by_compatible_brand = tmp_path / "photo.avif"
    by_compatible_brand.write_bytes(b"\x00\x00\x00\x1cftypmiaf\x00\x00\x00\x00avifmiaf" + bytes(40))
    mp4 = tmp_path / "clip.mp4"
    mp4.write_bytes(b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + bytes(40))
    assert is_heif(str(heic)) and is_heif(str(by_compatible_brand))
    assert not is_heif(str(mp4)) and not is_heif(video) and not is_heif(str(tmp_path / "missing"))


def test_photo_with_a_second_picture_is_not_a_video(tmp_path):
    """HDR photos carry a light map, others a depth map: a second JPEG after the first. Named
    .jpg, FFmpeg reads one picture; named otherwise, two, and the photo would flicker."""
    first, second = (cv2.imencode(".jpg", grey(level, 320, 180))[1].tobytes() for level in (60, 200))
    for name in ("photo.jfif", "photo.jpe", "photo", "photo.jpg"):
        path = tmp_path / name
        path.write_bytes(first + second)
        background = Background(str(path), 320, 180)
        assert not background.video and close_to(background.frame(), 60), name


def test_video_with_pixels_wider_than_high(tmp_path):
    """A 720x576 video shown 16:9, as DVDs and camcorders make them: all of it fits a 16:9
    camera. Taken for square pixels, its top and bottom would be cropped."""
    picture = np.full((576, 720, 3), 128, np.uint8)
    picture[:48] = RED
    picture[:, :48] = BLUE
    path = write_video(tmp_path / "dvd.mkv", [picture] * 4, 10, "-vf", "setsar=64/45")
    background = Background(path, 1024, 576)
    try:
        shown = background.frame()
    finally:
        background.close(2)
    assert background.video
    assert close_to(shown[8:32, 200:800], RED, 40) and close_to(shown[100:500, 8:56], BLUE, 40), "the edges are there"
    sideways = str(tmp_path / "sideways.mp4")
    made = subprocess.run(["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", path, "-c", "copy",
                           sideways])
    if not made.returncode:  # filmed sideways: shown upright, its pixels turned with it
        background = Background(sideways, 576, 1024)
        shown = background.frame()
        background.close(2)
        edges = [shown[8:32, 100:476], shown[-32:-8, 100:476], shown[200:800, 8:32], shown[200:800, -32:-8]]
        assert sum(close_to(edge, RED, 40) for edge in edges) == 1, "the red edge is whole, along one side"
        assert sum(close_to(edge, BLUE, 40) for edge in edges) == 1


def test_unreadable_files(tmp_path):
    text = tmp_path / "notes.png"
    text.write_text("not a picture")
    pipe = tmp_path / "pipe.png"
    os.mkfifo(pipe)  # reading it would wait forever
    for path in (tmp_path / "missing.png", text, tmp_path, pipe):
        with pytest.raises(BackgroundError):
            Background(str(path), 320, 180)


# --- Videos -------------------------------------------------------------------------

LEVELS = [20, 60, 100, 140, 180, 220]


def level_of(frame):
    value = float(frame.mean())
    nearest = min(LEVELS, key=lambda level: abs(level - value))
    assert abs(nearest - value) < 10, value
    return LEVELS.index(nearest)


def watch(background, seconds, sigma=None):
    """Indices of the pictures seen, one entry per change."""
    seen, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        index = level_of(background.frame(sigma))
        if not seen or seen[-1] != index:
            seen.append(index)
        time.sleep(0.01)
    return seen


@pytest.fixture
def video(tmp_path):
    return write_video(tmp_path / "bg.avi", [grey(level) for level in LEVELS], fps=10)


@pytest.fixture
def from_the_file(monkeypatch):
    """No loop is short enough to be kept in memory: each turn is read from the file."""
    from webcam_blur import background as module
    monkeypatch.setattr(module, "KEPT_BYTES", 0)


@pytest.fixture
def long_video(tmp_path, from_the_file):
    """More than fits in the pipe: its ffmpeg is there for as long as it plays."""
    return write_video(tmp_path / "long.avi", [grey(level, 640, 360) for level in LEVELS] * 2, fps=10)


def test_video_plays_in_order_and_loops(video):
    background = Background(video, 128, 72)
    try:
        assert background.video
        assert background.frame().shape == (72, 128, 3)
        seen = watch(background, 1.6)  # 0.6 s per loop
    finally:
        background.close()
    assert seen[0] == 0, "starts with the first picture"
    assert len(seen) > len(LEVELS) + 2, "should have started again"
    steps = [(b - a) % len(LEVELS) for a, b in zip(seen, seen[1:], strict=False)]
    assert set(steps) <= {1, 2} and steps.count(1) > len(steps) // 2, seen  # 2: a busy machine missed one


def test_video_plays_at_its_own_speed(video):
    background = Background(video, 128, 72)
    try:
        seen = watch(background, 1.5)
    finally:
        background.close()
    assert 10 <= len(seen) <= 18, f"{len(seen)} pictures in 1.5 s of a 10 fps video"


def test_video_is_not_played_faster_than_the_camera(tmp_path):
    path = write_video(tmp_path / "fast.avi", [grey(level) for level in LEVELS] * 5, fps=50)
    background = Background(path, 128, 72, fps=10)
    try:
        assert background.rate == 10
        pictures, last, end = 0, None, time.monotonic() + 1.0
        while time.monotonic() < end:
            background.frame()
            if background.current[0] is not last:
                pictures, last = pictures + 1, background.current[0]
            time.sleep(0.005)
    finally:
        background.close()
    assert 7 <= pictures <= 13, f"{pictures} pictures made in a second for a 10 fps camera"


def test_video_goes_on_when_its_decoder_dies(long_video):
    """A damaged file that crashes ffmpeg: its process is started again, the stream is not touched."""
    background = Background(long_video, 640, 360)
    try:
        watch(background, 0.3)
        died = background.proc
        assert died.poll() is None
        os.kill(died.pid, signal.SIGKILL)
        assert len(watch(background, 1.0)) > 4, "still playing"
        assert background.proc is not died
    finally:
        background.close(2)


@pytest.mark.skipif(not hasattr(cv2, "imwriteanimation"), reason="this OpenCV cannot write animations")
def test_pictures_that_come_faster_later_are_all_shown(tmp_path, monkeypatch):
    """How fast a file goes is only known from its first seconds: a slideshow that ends in an
    animation shows all of it."""
    from webcam_blur import background as module
    probe = module.probe
    # As ffprobe answers when the slow part lasts longer than what it looks at.
    monkeypatch.setattr(module, "probe", lambda path: {**probe(path), "rate": 1.0})
    animation = cv2.Animation()
    animation.frames = [grey(level) for level in LEVELS]
    animation.durations = [700, 700, 100, 100, 100, 100]  # ms
    path = str(tmp_path / "slides.gif")
    if not cv2.imwriteanimation(path, animation):
        pytest.skip("this OpenCV cannot write GIF animations")
    background = Background(path, 128, 72)
    try:
        seen = watch(background, 3.6)  # 1.8 s per loop
    finally:
        background.close()
    assert seen[:2] == [0, 1] and len(set(seen)) >= len(LEVELS) - 1, seen  # a busy machine may miss one


def test_video_that_starts_after_its_sound_does_not_wait_for_it(tmp_path, from_the_file):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("videos need the ffmpeg and ffprobe commands")
    path = str(tmp_path / "late.mkv")
    frames = [grey(level) for level in LEVELS]
    made = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
                           "-itsoffset", "2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "64x36", "-r", "10",
                           "-i", "-", "-map", "0:a", "-map", "1:v", "-t", "2.6", "-c:v", "mjpeg", "-q:v", "2",
                           "-c:a", "pcm_s16le", path], input=b"".join(frame.tobytes() for frame in frames))
    if made.returncode:
        pytest.skip("this ffmpeg cannot make the file")
    background = Background(path, 128, 72)
    longest, last, since = 0.0, None, time.monotonic()
    try:
        end = since + 2.0
        while time.monotonic() < end:
            index = level_of(background.frame())
            now = time.monotonic()
            if index != last:
                last, since = index, now
            longest = max(longest, now - since)
            time.sleep(0.01)
    finally:
        background.close()
    assert longest < 0.5, f"a picture stayed {longest:.1f} s"


@pytest.mark.skipif(not hasattr(cv2, "imwriteanimation"), reason="this OpenCV cannot write animations")
@pytest.mark.parametrize("each", [20, 200])  # ms per picture; 20: the whole loop is shorter than two of the camera's
def test_short_loop_is_read_once(tmp_path, monkeypatch, each):
    """Kept in memory: not one ffmpeg started per turn."""
    from webcam_blur import background as module
    animation = cv2.Animation()
    animation.frames = [grey(LEVELS[0]), grey(LEVELS[3])]
    animation.durations = [each, each]
    path = str(tmp_path / "blink.gif")
    if not cv2.imwriteanimation(path, animation):
        pytest.skip("this OpenCV cannot write GIF animations")
    started, start = [], module.start

    def counted(command, **options):
        started.append(os.path.basename(command[0]))
        return start(command, **options)

    monkeypatch.setattr(module, "start", counted)
    background = Background(path, 128, 72)
    try:
        seen = watch(background, 1.5)
        assert background.proc is None and started.count("ffmpeg") == 1, started
        if each == 200:
            assert len(seen) >= 6 and set(seen) == {0, 3}, f"both pictures, in turn: {seen}"
    finally:
        background.close(2)
    assert not background.thread.is_alive()


def test_loop_cut_short_by_a_read_error_is_not_the_one_kept(tmp_path, video, monkeypatch):
    """A network folder's hiccup during the first turn: ffmpeg ends as on a whole file, but for
    what it says. The pictures it got are not played round and round as the whole video."""
    from webcam_blur import background as module
    real = shutil.which("ffmpeg")
    fake = tmp_path / "ffmpeg"
    fake.write_text(f'#!/bin/sh\necho "Error during demuxing: Input/output error" >&2\nexec {real} "$@"\n')
    fake.chmod(0o755)
    which, started, start = shutil.which, [], module.start

    def counted(command, **options):
        started.append(os.path.basename(command[0]))
        return start(command, **options)

    monkeypatch.setattr(shutil, "which", lambda command: str(fake) if command == "ffmpeg" else which(command))
    monkeypatch.setattr(module, "start", counted)
    background = Background(video, 128, 72)
    try:
        assert len(watch(background, 1.6)) > len(LEVELS), "still playing"
        assert started.count("ffmpeg") >= 2, "read again from the file at the next turn"
    finally:
        background.close(2)


def test_video_of_an_extreme_shape(tmp_path):
    """A strip: cropped to the camera's shape before it is scaled, not scaled to 180 000 pixels wide first."""
    strip = np.full((16, 2000, 3), 128, np.uint8)
    path = write_video(tmp_path / "strip.avi", [strip] * 4, fps=10)
    background = Background(path, 1280, 720)
    background.close(2)
    assert background.video and close_to(background.frame(), 128, 20)


def test_ffprobe_stuck_on_a_file_ends_with_the_stream(tmp_path, monkeypatch):
    """A network folder that stopped answering: what waits for it is not left behind."""
    import threading
    from webcam_blur import background as module
    fake = tmp_path / "ffprobe"
    fake.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nexec sleep 30\n")
    fake.chmod(0o755)
    which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda command: str(fake) if command == "ffprobe" else which(command))
    monkeypatch.setattr(module, "stopped", threading.Event())
    picture = write_image(tmp_path / "bg.png", grey(100))
    result = []

    def read():
        try:
            result.append(Background(picture, 64, 36))
        except BackgroundError:
            result.append(None)

    reader = threading.Thread(target=read)
    reader.start()
    deadline = time.monotonic() + 5
    while not (tmp_path / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(0.05)
    pid = int((tmp_path / "pid").read_text())
    module.stop_all()
    reader.join(3)
    assert not reader.is_alive(), "the read ends at once"
    with pytest.raises(OSError):
        os.kill(pid, 0)
    assert not module.running


def test_slow_video_keeps_its_pace(tmp_path):
    """Under one picture a second (a slideshow): not taken for a file without a frame rate."""
    path = write_video(tmp_path / "slides.avi", [grey(level) for level in LEVELS], fps=0.5)
    background = Background(path, 128, 72)
    try:
        assert watch(background, 1.0) == [0], "the first picture stays 2 s"
        assert watch(background, 2.0) == [0, 1]
    finally:
        background.close()


@pytest.mark.skipif(not hasattr(cv2, "imwriteanimation"), reason="this OpenCV cannot write animations")
def test_animation_holds_each_picture_as_long_as_it_says(tmp_path):
    animation = cv2.Animation()
    animation.frames = [grey(LEVELS[0]), grey(LEVELS[1]), grey(LEVELS[2])]
    animation.durations = [200, 1000, 200]  # ms
    path = str(tmp_path / "pause.gif")
    if not cv2.imwriteanimation(path, animation):
        pytest.skip("this OpenCV cannot write GIF animations")
    background = Background(path, 128, 72)
    seen, start = {}, time.monotonic()
    try:
        assert background.video
        while time.monotonic() - start < 1.1:  # the first picture, then the long one
            index = level_of(background.frame())
            seen[index] = seen.get(index, 0) + 1
            time.sleep(0.01)
    finally:
        background.close()
    assert set(seen) == {0, 1}, seen
    assert seen[1] > 3 * seen[0], f"the second picture is held five times as long: {seen}"


@pytest.mark.skipif(not hasattr(cv2, "imwriteanimation"), reason="this OpenCV cannot write animations")
def test_animation_pauses_on_its_last_picture(tmp_path):
    animation = cv2.Animation()
    animation.frames = [grey(LEVELS[0]), grey(LEVELS[1]), grey(LEVELS[2])]
    animation.durations = [100, 100, 1000]  # ms: 1.2 s a turn
    path = str(tmp_path / "pause.gif")
    if not cv2.imwriteanimation(path, animation):
        pytest.skip("this OpenCV cannot write GIF animations")
    background = Background(path, 128, 72)
    seen, start = {}, time.monotonic()
    try:
        while time.monotonic() - start < 2.4:  # two turns
            index = level_of(background.frame())
            seen[index] = seen.get(index, 0) + 1
            time.sleep(0.01)
    finally:
        background.close()
    assert seen[2] > 4 * seen[0] and seen[2] > 4 * seen[1], f"the last picture is held ten times as long: {seen}"


def test_video_shorter_than_its_sound_loops_without_a_pause(tmp_path):
    """The file lasts 3 s, its pictures 1 s: the last one must not stay for the other 2."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("needs the ffmpeg command to make the file")
    path = str(tmp_path / "short.mkv")
    made = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x36:rate=10:duration=1",
                           "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "mjpeg", "-c:a", "pcm_s16le", path])
    if made.returncode:
        pytest.skip("this ffmpeg cannot make the file")
    background = Background(path, 64, 36)
    try:
        assert background.video
        longest, last, since, end = 0.0, None, time.monotonic(), time.monotonic() + 2.5
        while time.monotonic() < end:
            background.frame()
            picture = background.current[0]
            if picture is not last:
                longest, last, since = max(longest, time.monotonic() - since), picture, time.monotonic()
            time.sleep(0.005)
        longest = max(longest, time.monotonic() - since)
    finally:
        background.close()
    assert longest < 0.5, f"a picture stayed {longest:.1f} s"


def test_video_that_cannot_be_opened_for_a_moment_plays_again(tmp_path, monkeypatch, from_the_file):
    """A network folder's hiccup when the video starts over: not the end of the video."""
    from webcam_blur import background as module
    path = write_video(tmp_path / "bg.avi", [grey(level) for level in LEVELS], fps=20)
    monkeypatch.setattr(module, "REOPEN_EVERY", 0.1)
    background = Background(path, 128, 72)
    try:
        away = path + ".away"
        os.rename(path, away)
        time.sleep(0.6)  # the video ends, and cannot start over
        still = watch(background, 0.3)
        assert len(still) == 1, "the last picture stays"
        os.rename(away, path)
        assert len(watch(background, 0.6)) > 2, "the file is back: the video plays again"
    finally:
        background.close(2)
    assert not background.thread.is_alive()


def test_video_blurred_on_request(tmp_path):
    path = write_video(tmp_path / "bg.avi", [checkerboard(320, 180), checkerboard(320, 180, 16)] * 2, fps=20)
    background = Background(path, 320, 180)
    try:
        sharp = sharpness(background.frame())
        assert sharpness(background.frame(6.0)) < 0.3 * sharp, "from the first frame after the change"
        time.sleep(0.3)
        played = background.frame(6.0)
        assert sharpness(played) < 0.3 * sharp
        assert background.current[1] == 6.0, "the player blurs its pictures itself from then on"
        time.sleep(0.2)
        assert sharpness(background.frame()) > 0.9 * sharp
    finally:
        background.close()


def test_request_made_while_a_picture_is_prepared_counts(video, monkeypatch):
    """A webcam as fast as the video asks while the player is busy: the next picture is still made."""
    background = Background(video, 128, 72)
    show = background._show

    def slow_show(image):
        background.frame()  # the stream takes a picture while this one is being prepared
        show(image)

    monkeypatch.setattr(background, "_show", slow_show)
    try:
        background.frame()
        time.sleep(0.35)
        made = background.current
        time.sleep(0.25)  # nobody asked since, except during the preparation
        assert background.current is not made, "the request made meanwhile is for the next picture"
    finally:
        background.close()


def test_blur_changed_on_a_held_picture_is_done_once(tmp_path):
    """A slideshow holds each picture for seconds: a blur asked meanwhile is not redone for every frame."""
    path = write_video(tmp_path / "slides.avi", [checkerboard(320, 180)] * 3, fps=0.5)
    background = Background(path, 320, 180)
    try:
        sharp = background.frame()
        blurred = background.frame(6.0)
        assert sharpness(blurred) < 0.3 * sharpness(sharp)
        assert background.frame(6.0) is blurred
        assert background.frame(12.0) is not blurred
        assert background.frame() is sharp
    finally:
        background.close()


def test_pictures_nobody_takes_are_not_made(video):
    background = Background(video, 128, 72)
    try:
        first = background.frame()
        time.sleep(0.3)
        assert background.frame() is not first
        time.sleep(0.3)  # the one after it is made, then no more until it is taken
        made = background.current
        time.sleep(0.5)  # five pictures later
        assert background.current is made, "only decoded while nobody takes them"
        assert background.frame() is made[2]
        time.sleep(0.3)
        assert background.current is not made, "taken: the player makes the next one"
    finally:
        background.close()


def test_close_stops_the_player(long_video):
    background = Background(long_video, 640, 360)
    player = background.proc
    assert player.poll() is None
    background.close(2)
    assert not background.thread.is_alive()
    assert background.proc is None and player.poll() is not None, "its ffmpeg process is gone too"


def test_video_file_removed_while_playing(tmp_path, video):
    import os
    background = Background(video, 128, 72)
    try:
        os.remove(video)
        watch(background, 1.0)  # past the end: it cannot start again
        assert background.frame().shape == (72, 128, 3), "the last picture stays"
    finally:
        background.close()


# --- The check the settings window runs ---------------------------------------------

def check(path, width=64, height=36):
    cmd, env = module_command("background")
    out = subprocess.run([*cmd, str(path), str(width), str(height)], env=env, capture_output=True, text=True,
                         check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_check_gives_a_preview(tmp_path, video):
    result = check(write_image(tmp_path / "bg.png", halves(320, 240)), 64, 48)
    assert result["ok"] and not result["video"]
    preview = cv2.imdecode(np.frombuffer(base64.b64decode(result["preview"]), np.uint8), cv2.IMREAD_COLOR)
    assert preview.shape == (48, 64, 3)
    assert close_to(preview[:, :28], RED) and close_to(preview[:, 36:], BLUE)
    result = check(video)
    assert result["ok"] and result["video"]


def test_check_of_an_unreadable_file(tmp_path):
    assert check(tmp_path / "missing.png") == {"ok": False}


# --- The stream's choice, and what it is told ---------------------------------------

def settle(chosen, asked):
    """Ask as the stream does for every frame, until the file asked for is read."""
    changed, deadline = chosen.ask(asked), time.monotonic() + 5
    while chosen.reading is not None and time.monotonic() < deadline:
        time.sleep(0.01)
        changed = chosen.ask(asked) or changed
    assert chosen.reading is None
    return changed


def test_stream_reads_the_file_when_the_request_changes(tmp_path, video):
    picture = write_image(tmp_path / "bg.png", halves(64, 36))
    chosen = ChosenBackground(128, 72)
    assert not chosen.ask(None) and chosen.background is None
    assert chosen.ask([picture, file_stamp(picture)], wait=True)
    first = chosen.background
    assert first is not None and not chosen.error, "the first picture waits for the file"
    for _ in range(3):  # every frame asks
        assert not chosen.ask([picture, file_stamp(picture)])
    assert chosen.background is first, "read once, not for every frame"
    write_image(picture, halves(640, 360))  # the same name, another picture
    assert settle(chosen, [picture, file_stamp(picture)]) and chosen.background is not first
    assert settle(chosen, [video, file_stamp(video)])
    player = chosen.background
    assert player.video and player.thread.is_alive()
    missing = str(tmp_path / "missing.png")
    assert settle(chosen, [missing, None])
    assert chosen.background is None and chosen.error, "unreadable: nothing to show, and said so"
    assert chosen.unreadable == [missing, None]
    player.thread.join(2)
    assert not player.thread.is_alive(), "the one before is closed"
    other = str(tmp_path / "other.png")
    assert settle(chosen, [other, None]) and chosen.error and chosen.unreadable == [other, None], \
        "another unreadable file: said again, about that one"
    assert settle(chosen, [picture, file_stamp(picture)]) and not chosen.error, "back: shown again"
    assert chosen.unreadable is None
    assert chosen.ask(None) and chosen.background is None and not chosen.error


def test_file_written_again_does_not_stall_the_picture(monkeypatch):
    """A file being copied changes every second: what is on show stays until it is read."""
    import threading
    release, closed = threading.Event(), []
    release.set()

    class Slow:
        def __init__(self, path, width, height, fps=30.0):
            self.path = path
            release.wait(10)
            if path.endswith(".part"):
                raise BackgroundError(path)

        def close(self, wait=0):
            closed.append(self.path)

    monkeypatch.setattr(stream, "Background", Slow)
    chosen = ChosenBackground(128, 72)
    assert chosen.ask(["/videos/a.mp4", [1, 1]], wait=True)
    shown = chosen.background
    release.clear()  # from now on files take long to read
    for size in (2, 3, 4):
        start = time.monotonic()
        assert chosen.ask(["/videos/a.mp4", [size, size]])
        assert time.monotonic() - start < 0.2, "the picture does not wait"
        assert chosen.background is shown and not chosen.error and not closed
    release.set()
    assert settle(chosen, ["/videos/a.mp4", [4, 4]])
    assert chosen.background is not shown and chosen.background.path == "/videos/a.mp4" and not chosen.error
    deadline = time.monotonic() + 5
    while len(closed) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert closed == ["/videos/a.mp4"] * 2, "the one shown before, then the one read before the last change"
    assert settle(chosen, ["/videos/b.part", [1, 1]])
    assert chosen.background is None and chosen.error, "cannot be read: the blur, and said so"
    chosen.close()


def test_file_chosen_during_a_call_does_not_stall_the_picture(monkeypatch):
    """The blur is on show: it stays until the file is read, and counts as what is shown if that takes long."""
    import threading
    release = threading.Event()

    class Slow:
        def __init__(self, path, width, height, fps=30.0):
            release.wait(10)

        def close(self, wait=0):
            pass

    monkeypatch.setattr(stream, "Background", Slow)
    monkeypatch.setattr(stream, "READ_PATIENCE", 0.3)
    chosen = ChosenBackground(128, 72)
    asked, start = ["/network/beach.jpg", [1, 2]], time.monotonic()
    assert chosen.ask(asked) and chosen.background is None and not chosen.error
    assert time.monotonic() - start < 0.2, "the picture does not wait"
    assert not chosen.ask(asked)
    time.sleep(0.35)
    assert chosen.ask(asked) and chosen.error, "it takes long: the tray is told the blur is what shows"
    assert not chosen.ask(asked)
    release.set()
    assert settle(chosen, asked) and chosen.background is not None and not chosen.error
    chosen.close()


def test_file_that_changes_faster_than_it_is_read_is_still_shown(monkeypatch):
    """A big file still being copied: starting over at every change would never finish."""
    class Slow:
        def __init__(self, path, width, height, fps=30.0):
            time.sleep(0.15)

        def close(self, wait=0):
            pass

    monkeypatch.setattr(stream, "Background", Slow)
    chosen = ChosenBackground(128, 72)
    start = time.monotonic()
    while time.monotonic() - start < 0.8:
        chosen.ask(["/downloads/big.png", [int((time.monotonic() - start) / 0.05)]])  # changes 20 times a second
        time.sleep(0.01)
    assert chosen.background is not None and not chosen.error
    chosen.close()


def test_other_file_that_is_never_read_does_not_leave_the_one_before_on_show(monkeypatch):
    """Chosen during a call, on a network folder that stopped answering."""
    import threading
    release, closed = threading.Event(), []

    class Stuck:
        def __init__(self, path, width, height, fps=30.0):
            self.path = path
            if "network" in path:
                release.wait(10)

        def close(self, wait=0):
            closed.append(self.path)

    monkeypatch.setattr(stream, "Background", Stuck)
    monkeypatch.setattr(stream, "READ_PATIENCE", 0.3)
    chosen = ChosenBackground(128, 72)
    assert chosen.ask(["/pictures/a.png", [1]], wait=True) and chosen.background.path == "/pictures/a.png"
    assert chosen.ask(["/network/b.png", [1]]) and chosen.background.path == "/pictures/a.png", "for a moment"
    time.sleep(0.35)
    assert chosen.ask(["/network/b.png", [1]]), "too long"
    assert chosen.background is None and chosen.error and closed == ["/pictures/a.png"]
    assert chosen.unreadable is None, "not known to be unreadable: still read"
    release.set()
    assert settle(chosen, ["/network/b.png", [1]]) and chosen.background.path == "/network/b.png" and not chosen.error
    release.clear()
    assert chosen.ask(["/network/b.png", [2]])  # the same file, written again: it stays, however long that takes
    time.sleep(0.35)
    assert not chosen.ask(["/network/b.png", [2]]) and chosen.background is not None and not chosen.error
    release.set()
    chosen.close()


def test_stamp_told_late_does_not_read_the_file_again(tmp_path, video):
    """A disk that had to wake up answers about the file after the stream began to read it."""
    chosen = ChosenBackground(128, 72)
    assert chosen.ask([video, UNKNOWN], wait=True)
    player = chosen.background
    assert player is not None and player.video
    assert chosen.ask([video, file_stamp(video)]), "the tray is told again"
    assert chosen.reading is None and chosen.background is player, "the same file: the video goes on"
    assert not chosen.ask([video, file_stamp(video)])
    missing = str(tmp_path / "missing.png")
    assert settle(chosen, [missing, UNKNOWN]) and chosen.unreadable == [missing, UNKNOWN]
    assert settle(chosen, [missing, None]) and chosen.error and chosen.unreadable == [missing, None]
    chosen.ask([video, UNKNOWN])
    chosen.ask([video, file_stamp(video)])  # told while the video is read
    assert chosen.unreadable == [missing, None], "what is known is about the other file"
    assert settle(chosen, [video, file_stamp(video)]) and chosen.unreadable is None and not chosen.error
    chosen.close()


def test_end_of_the_stream_waits_for_a_file_being_read(monkeypatch):
    """Not left inside OpenCV while Python ends."""
    import threading

    class Slow:
        def __init__(self, path, width, height, fps=30.0):
            time.sleep(0.3)

        def close(self, wait=0):
            pass

    monkeypatch.setattr(stream, "Background", Slow)
    chosen = ChosenBackground(128, 72)
    chosen.ask(["/pictures/big.png", [1]])
    chosen.close(2)
    assert not [thread for thread in threading.enumerate() if thread.name == "background-read"]


def test_waiting_for_a_file_ends_with_the_stream(monkeypatch):
    import threading
    release, stop = threading.Event(), threading.Event()

    class Stuck:
        def __init__(self, path, width, height, fps=30.0):
            release.wait(10)

        def close(self, wait=0):
            pass

    monkeypatch.setattr(stream, "Background", Stuck)
    chosen = ChosenBackground(128, 72, stop)
    threading.Timer(0.2, stop.set).start()
    start = time.monotonic()
    chosen.ask(["/network/beach.jpg", [1, 2]], wait=True)
    assert time.monotonic() - start < 2, "asked to stop: no more waiting for the file"
    chosen.close()
    release.set()


def test_file_that_breaks_the_reader_counts_as_unreadable(monkeypatch):
    def broken(path, width, height, fps=30.0):
        raise MemoryError("a picture of a billion pixels")

    monkeypatch.setattr(stream, "Background", broken)
    chosen = ChosenBackground(128, 72)
    start = time.monotonic()
    assert chosen.ask(["/pictures/huge.png", [1, 2]], wait=True)
    assert chosen.background is None and chosen.error and chosen.reading is None
    assert time.monotonic() - start < 2


def test_stamp_of_a_stuck_disk_does_not_block(tmp_path):
    import threading
    release, calls = threading.Event(), []

    def slow_stamp(path):
        calls.append(path)
        release.wait(10)
        return [1, 2]

    stamps = Stamps(slow_stamp)
    start = time.monotonic()
    assert stamps.get("/network/beach.jpg") == UNKNOWN, "no answer yet, and none before"
    assert 0.3 < time.monotonic() - start < 2, "waits a moment for the answer, not for ever"
    start = time.monotonic()
    assert stamps.get("/network/beach.jpg") == UNKNOWN
    assert time.monotonic() - start < 0.2 and len(calls) == 1, "still stuck: no second question, no wait"
    release.set()
    deadline = time.monotonic() + 5
    while stamps.asking and time.monotonic() < deadline:
        time.sleep(0.01)
    assert stamps.get("/network/beach.jpg") == [1, 2]


def test_stamp_asked_by_several_at_once(tmp_path):
    """The tray's window and a camera's thread ask about the same file: both get the answer."""
    import threading
    path = tmp_path / "bg.png"
    path.write_bytes(b"picture")

    def slow_stamp(p):
        time.sleep(0.05)
        return file_stamp(p)

    def ask(stamps, answers):
        answers.append(stamps.get(str(path)))

    for _ in range(20):
        stamps, answers = Stamps(slow_stamp), []
        callers = [threading.Thread(target=ask, args=(stamps, answers)) for _ in range(3)]
        for caller in callers:
            caller.start()
        for caller in callers:
            caller.join()
        assert answers == [file_stamp(str(path))] * 3


def test_file_that_takes_long_does_not_hold_the_picture(monkeypatch):
    """A network folder that answers late, a disk that has to wake up: the stream goes on with
    the blur, and shows the file once it is read."""
    import threading
    release, closed = threading.Event(), []

    class Slow:
        def __init__(self, path, width, height, fps=30.0):
            self.path = path
            release.wait(10)

        def close(self, wait=0):
            closed.append(self.path)

    monkeypatch.setattr(stream, "Background", Slow)
    monkeypatch.setattr(stream, "READ_PATIENCE", 0.3)
    chosen = ChosenBackground(128, 72)
    asked, start = ["/network/beach.jpg", [1, 2]], time.monotonic()
    assert chosen.ask(asked, wait=True) and chosen.background is None and chosen.error
    assert 0.2 < time.monotonic() - start < 2, "the first picture waits a moment for the file, not for ever"
    assert not chosen.ask(asked) and chosen.error, "still read: the blur meanwhile"
    release.set()
    deadline = time.monotonic() + 5
    while not chosen.ask(asked) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert chosen.background is not None and not chosen.error, "read at last: shown"
    assert not chosen.ask(asked)

    release.clear()  # another slow file, given up for a third before it is read
    assert chosen.ask(["/network/slow.jpg", [3, 4]]) and not chosen.error
    assert chosen.background.path == "/network/beach.jpg" and not closed, "shown until the other is read"
    release.set()
    assert settle(chosen, ["/network/third.jpg", [5, 6]]) and not chosen.error
    assert chosen.background.path == "/network/third.jpg"
    deadline = time.monotonic() + 5
    while len(closed) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert sorted(closed) == ["/network/beach.jpg", "/network/slow.jpg"], "read too late: closed, not left playing"
    chosen.close()
    assert closed[-1] == "/network/third.jpg"


def test_window_does_not_wait_for_a_slow_disk():
    def slow_stamp(path):
        time.sleep(0.4)
        return [1, 2]

    stamps = Stamps(slow_stamp)
    for answer in (UNKNOWN, [1, 2]):  # each answer serves the next call
        start = time.monotonic()
        assert stamps.get("/slow/beach.jpg", 0.05) == answer
        assert time.monotonic() - start < 0.3
        start = time.monotonic()
        for _ in range(3):  # the window asks several times per refresh: one wait for all
            stamps.get("/slow/beach.jpg", 0.05)
        assert time.monotonic() - start < 0.1
        time.sleep(0.5)


def test_stamp_tells_a_file_replaced_by_one_of_the_same_size_and_date(tmp_path):
    path, other = tmp_path / "bg.bmp", tmp_path / "restored.bmp"
    path.write_bytes(b"one picture")
    before, status = file_stamp(str(path)), os.stat(path)
    time.sleep(0.05)
    other.write_bytes(b"another one")
    os.utime(other, ns=(status.st_atime_ns, status.st_mtime_ns))  # as cp -p and rsync -t do
    os.replace(other, path)
    assert os.stat(path).st_mtime_ns == status.st_mtime_ns and os.stat(path).st_size == status.st_size
    assert file_stamp(str(path)) != before


def test_stamp_changes_with_the_file(tmp_path):
    stamps, path = Stamps(), tmp_path / "bg.png"
    assert stamps.get(str(path)) is None
    path.write_bytes(b"one")
    first = stamps.get(str(path))
    assert first is not None and stamps.get(str(path)) == first
    path.write_bytes(b"three")
    assert stamps.get(str(path)) != first

def test_stream_settings(tmp_path):
    config = Config(tmp_path / "config.json")
    worker = CameraWorker(Camera(key="cam", name="Cam", path="/dev/null"), 0, config, lambda: None)
    assert worker.stream_settings()["background"] is None
    picture = tmp_path / "beach.png"
    config.camera("cam").update(background="file", background_file=str(picture), background_blur=True)
    told = worker.stream_settings()
    assert (told["background"], told["background_blur"]) == ([str(picture), None], True), "no such file yet"
    write_image(picture, halves(64, 36))
    first = worker.stream_settings()["background"]
    assert first[0] == str(picture) and first[1] is not None
    assert worker.stream_settings()["background"] == first, "nothing to read again while the file stays the same"
    write_image(picture, halves(640, 360))
    assert worker.stream_settings()["background"] != first, "the file changed: the stream reads it again"
    config.camera("cam")["background"] = "blur"  # the file is remembered, not shown
    assert worker.stream_settings()["background"] is None
