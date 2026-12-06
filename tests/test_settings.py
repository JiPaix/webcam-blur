"""The webcam settings window, on a simulated webcam (offscreen Qt, no device needed)."""

import os
import time

import cv2
import numpy as np
import pytest
from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtWidgets import QApplication, QCheckBox, QComboBox, QFileDialog, QSlider

from webcam_blur import i18n, settings, v4l2
from webcam_blur.app import camera_state, camera_status
from webcam_blur.cameras import Camera
from webcam_blur.config import Config
from webcam_blur.files import file_stamp
from webcam_blur.v4l2 import CTRL_BOOLEAN, CTRL_INTEGER, CTRL_MENU, Control, Mode

pytestmark = pytest.mark.usefixtures("qt_app")

MODES = [Mode(1280, 720, 60.0, "MJPG"), Mode(1280, 720, 30.0, "MJPG"), Mode(640, 480, 30.0, "MJPG")]
# key: (id, type, min, max, step, default, menu)
SPECS = {
    "brightness": (1, CTRL_INTEGER, 0, 255, 1, 128, {}),
    "backlight_compensation": (2, CTRL_INTEGER, 0, 1, 1, 0, {}),
    "auto_exposure": (3, CTRL_MENU, 0, 3, 1, 3, {1: "Manual Mode", 3: "Aperture Priority Mode"}),
    "exposure_time_absolute": (4, CTRL_INTEGER, 3, 2047, 1, 250, {}),
    "exposure_dynamic_framerate": (5, CTRL_BOOLEAN, 0, 1, 1, 0, {}),
    "led1_mode": (6, CTRL_MENU, 0, 1, 1, 0, {0: "Off", 1: "On"}),
}


class FakeWebcam:
    """Controls with UVC's rule: manual exposure is inactive (and refused) while auto."""

    def __init__(self):
        self.values = {key: spec[5] for key, spec in SPECS.items()}

    def controls(self, path):
        out = []
        for key, (cid, ctype, lo, hi, step, default, menu) in SPECS.items():
            inactive = key == "exposure_time_absolute" and self.values["auto_exposure"] == 3
            out.append(Control(cid, key, key.replace("_", " ").title(), ctype, lo, hi, step, default,
                               self.values[key], v4l2.CTRL_FLAG_INACTIVE if inactive else 0, menu))
        return out

    def set(self, path, cid, value):
        key = next(k for k, spec in SPECS.items() if spec[0] == cid)
        if key == "exposure_time_absolute" and self.values["auto_exposure"] == 3:
            raise OSError(13, "Permission denied")
        self.values[key] = value


class FakeWorker:
    def __init__(self, config, key="cam", name="Test Cam"):
        self.camera = Camera(key=key, name=name, path="/dev/video-test")
        self.settings = config.camera(key)
        self.modes = MODES
        self.mode, self.error, self.in_use, self.engine = None, None, False, None
        self.mode_pending = False
        self.background_error = False
        self.unreadable = None

    def wanted_mode(self):
        return v4l2.find_mode(self.modes, self.settings.get("mode")) or v4l2.auto_mode(self.modes)


@pytest.fixture(autouse=True)
def no_check_left_running():
    yield
    settings.drop_all()


@pytest.fixture
def cam(monkeypatch, tmp_path):
    fake = FakeWebcam()
    monkeypatch.setattr(v4l2, "list_controls", fake.controls)
    monkeypatch.setattr(v4l2, "set_control", fake.set)
    config = Config(tmp_path / "config.json")
    calls = []

    def set_camera(key, setting, value):
        calls.append((key, setting, value))
        config.camera(key)[setting] = value

    worker = FakeWorker(config)
    tab = settings.CameraTab(worker, config, set_camera, lambda w: "status")
    return tab, fake, config, calls, worker


def widget(tab, key):
    return tab.rows[key][1]


def test_widget_per_control_type(cam):
    tab = cam[0]
    assert isinstance(widget(tab, "brightness"), QSlider)
    assert isinstance(widget(tab, "backlight_compensation"), QCheckBox), "0-1 integer: on/off"
    assert isinstance(widget(tab, "exposure_dynamic_framerate"), QCheckBox)
    combo = widget(tab, "auto_exposure")
    assert isinstance(combo, QComboBox)
    assert [combo.itemText(i) for i in range(combo.count())] == ["Manual", "Automatic"]  # translated
    assert combo.currentText() == "Automatic"


def test_unknown_controls_go_under_other():
    controls = FakeWebcam().controls(None)
    grouped = dict(settings.sections(controls))
    assert [c.key for c in grouped["other"]] == ["led1_mode"]
    assert [c.key for c in grouped["exposure"]] == [
        "auto_exposure", "exposure_time_absolute", "exposure_dynamic_framerate"]


def test_slider_sets_the_webcam_and_is_saved(cam):
    tab, fake, config, _, _ = cam
    widget(tab, "brightness").setValue(200)
    assert fake.values["brightness"] == 200
    assert config.camera("cam")["controls"] == {"brightness": 200}
    assert tab.rows["brightness"][2].text() == "200"
    assert tab.save_timer.isActive(), "saved shortly after, not on every slider step"


def test_manual_exposure_follows_auto_mode(cam):
    tab, fake, config, _, _ = cam
    exposure = widget(tab, "exposure_time_absolute")
    assert not exposure.isEnabled(), "inactive while exposure is automatic"
    combo = widget(tab, "auto_exposure")
    combo.setCurrentIndex(combo.findData(1))
    combo.activated.emit(combo.currentIndex())
    assert fake.values["auto_exposure"] == 1
    assert exposure.isEnabled()
    exposure.setValue(400)
    assert fake.values["exposure_time_absolute"] == 400
    assert tab.rows["exposure_time_absolute"][2].text() == "40.0 ms"
    assert config.camera("cam")["controls"] == {"auto_exposure": 1, "exposure_time_absolute": 400}


def test_exposure_hint_shows_the_frame_rate_limit(cam):
    tab, fake, config, _, worker = cam
    fake.values["auto_exposure"] = 1
    tab.controls = tab.read_controls()
    tab.show_controls()
    worker.settings["mode"] = MODES[0].to_config()  # 60 fps: one frame lasts 16.7 ms
    widget(tab, "exposure_time_absolute").setValue(150)
    assert tab.exposure_hint.text() == "Up to 16.7 ms keeps 60 fps."
    widget(tab, "exposure_time_absolute").setValue(400)
    assert tab.exposure_hint.text() == "Longer than 16.7 ms: the webcam drops below 60 fps."


def test_reset_restores_defaults_and_forgets_saved_values(cam):
    tab, fake, config, _, _ = cam
    widget(tab, "brightness").setValue(10)
    widget(tab, "exposure_dynamic_framerate").setChecked(True)
    tab.reset()
    assert fake.values == {key: spec[5] for key, spec in SPECS.items()}
    assert config.camera("cam")["controls"] == {}
    assert widget(tab, "brightness").value() == 128


def choose(tab, effect):
    """Pick a background in the list, as a click does; the tray then refreshes the window."""
    tab.effect.activated.emit(settings.EFFECTS.index(effect))
    tab.refresh()


def checked(tab):
    """Wait for the process that reads the chosen file."""
    if tab.check is not None:
        assert tab.check.waitForFinished(30000)
    QApplication.instance().processEvents()
    assert tab.check is None
    return tab.background


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "beach.png"
    assert cv2.imwrite(str(path), np.full((90, 160, 3), (200, 170, 40), np.uint8))
    return str(path)


def dialogs(tab):
    """The file dialogs the tab has open."""
    return [d for d in tab.findChildren(QFileDialog) if d.isVisible()]


def pick(tab, path):
    """Choose ``path`` in the open file dialog (None: cancel it)."""
    dialog, = dialogs(tab)
    if path is None:
        dialog.reject()
    else:
        dialog.fileSelected.emit(str(path))
        dialog.done(1)
    tab.refresh()
    assert not dialogs(tab)


def test_background_choices(cam):
    tab, _, config, calls, _ = cam
    assert [tab.effect.itemText(i) for i in range(tab.effect.count())] == ["Unchanged", "Blurred", "Image or video"]
    assert tab.effect.currentText() == "Blurred"
    assert tab.file_box.isHidden()
    choose(tab, "off")
    assert calls[-1] == ("cam", "blur", False)
    assert tab.effect.currentText() == "Unchanged"
    assert config.camera("cam")["background"] == "blur", "what the tray icon's click turns back on"
    choose(tab, "blur")
    assert calls[-1] == ("cam", "blur", True) and tab.effect.currentText() == "Blurred"


def test_choosing_an_image(cam, picture):
    tab, _, config, calls, _ = cam
    tab.show()
    choose(tab, "file")
    assert not calls and tab.effect.currentText() == "Blurred", "nothing changes before a file is chosen"
    pick(tab, picture)
    saved = config.camera("cam")
    assert (saved["blur"], saved["background"], saved["background_file"]) == (True, "file", picture)
    assert tab.effect.currentText() == "Image or video" and not tab.file_box.isHidden()
    assert tab.file_name.full == "beach.png" and picture in tab.file_name.toolTip()
    result = checked(tab)
    assert result["ok"] and not result["video"]
    preview = tab.preview.pixmap()
    assert (preview.width(), preview.height()) == (128, 72), "cropped like the 16:9 camera"
    assert tab.file_note.isHidden()
    tab.file_blur.setChecked(True)
    assert saved["background_blur"] is True


def test_cancelled_choice_changes_nothing(cam):
    tab, _, config, calls, _ = cam
    tab.show()
    tab.effect.setCurrentIndex(settings.EFFECTS.index("file"))  # as the click leaves the list
    choose(tab, "file")
    media = dialogs(tab)[0].nameFilters()[0].split("(")[1].rstrip(")").split()
    assert "*.jpg" in media and "*.JPG" in media and "*.MOV" in media, "phones and cameras write IMG_0001.JPG"
    pick(tab, None)
    assert not calls
    assert tab.effect.currentText() == "Blurred" and tab.file_box.isHidden()


def test_chosen_file_is_remembered(cam, picture):
    tab, _, config, _, _ = cam
    tab.show()
    tab.set_background(picture)
    choose(tab, "blur")
    assert config.camera("cam")["background_file"] == picture
    choose(tab, "file")
    assert not dialogs(tab), "no need to choose it again"
    assert config.camera("cam")["background"] == "file"
    tab.choose_background()  # the "Choose…" button: another file
    assert dialogs(tab)[0].directory().absolutePath() == os.path.dirname(picture), "opens where the file is"
    pick(tab, None)
    assert config.camera("cam")["background_file"] == picture


def test_unreadable_file_is_reported(cam, tmp_path):
    tab, _, config, _, _ = cam
    notes = tmp_path / "notes.txt"
    notes.write_text("not a picture\n" * 50)
    tab.set_background(str(notes))
    tab.refresh()
    assert checked(tab) == {"ok": False}
    assert tab.preview.pixmap().isNull()
    assert not tab.file_note.isHidden() and "can't be read" in tab.file_note.text()
    assert tab.worker.unreadable == [str(notes), file_stamp(str(notes))]
    assert camera_state(tab.worker)[0] == "blur on", "the status says what the camera will show"


def test_file_name_is_shown_as_written(cam, tmp_path):
    tab = cam[0]
    path = tmp_path / "<b>beach<b>.png"
    assert cv2.imwrite(str(path), np.full((90, 160, 3), 90, np.uint8))
    tab.resize(600, 400)
    tab.set_background(str(path))
    tab.refresh()
    assert checked(tab)["ok"]
    assert tab.file_name.textFormat() == Qt.TextFormat.PlainText and tab.file_name.full == "<b>beach<b>.png"
    assert "&lt;b&gt;beach&lt;b&gt;.png" in tab.file_name.toolTip()


def test_tab_deleted_during_a_check(cam, picture, monkeypatch, capfd):
    """As when the app quits with the window open: the check's end must not reach a tab that is no more."""
    from PyQt6 import sip
    tab = cam[0]
    monkeypatch.setattr(settings, "module_command", lambda name: (["/bin/sh", "-c", "exec sleep 30"], {}))
    tab.set_background(picture)
    tab.refresh()
    check = tab.check
    assert check is not None and check.waitForStarted(5000)
    sip.delete(tab)
    QApplication.instance().processEvents()
    assert check.state() == QProcess.ProcessState.Running, "not stopped at a time its slots cannot run"
    settings.drop_all()  # as when the app quits
    assert check.state() == QProcess.ProcessState.NotRunning and not settings.CHECKS
    QApplication.instance().processEvents()
    assert "Traceback" not in capfd.readouterr().err


def test_stopping_a_check_stops_what_it_waits_for(cam, picture, tmp_path, monkeypatch):
    """The ffprobe a check started, stuck on a network folder: not left behind, one more a minute."""
    import shutil
    if not shutil.which("ffprobe"):
        pytest.skip("needs the ffprobe command")
    tab = cam[0]
    fakes = tmp_path / "bin"
    fakes.mkdir()
    (fakes / "ffprobe").write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nexec sleep 30\n")
    (fakes / "ffprobe").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fakes}{os.pathsep}{os.environ['PATH']}")
    tab.set_background(picture)
    tab.refresh()
    check = tab.check
    assert check is not None
    deadline = time.monotonic() + 20
    while not (tmp_path / "pid").exists() and time.monotonic() < deadline:
        check.waitForFinished(50)
    time.sleep(0.1)
    pid = int((tmp_path / "pid").read_text())
    tab.stop_check()
    def running():
        """Not ended: one that nobody waited for (in a container, with no init to do it) stays listed."""
        try:
            with open(f"/proc/{pid}/stat") as stat:
                return stat.read().rpartition(")")[2].split()[0] != "Z"
        except OSError:
            return False

    deadline = time.monotonic() + 3
    while running() and time.monotonic() < deadline:
        time.sleep(0.05)
    if running():
        os.kill(pid, 9)
        pytest.fail("the check's ffprobe outlived it")


def test_tab_forgotten_during_a_check(cam, picture, monkeypatch, capfd):
    """A tab Python lets go of while its check runs: Qt ends the check, and tells the tab's slots
    so. Python before 3.13 ended the whole app there."""
    import gc
    _, _, config, _, worker = cam
    monkeypatch.setattr(settings, "module_command", lambda name: (["/bin/sh", "-c", "exec sleep 30"], {}))
    tab = settings.CameraTab(worker, config, lambda key, setting, value: config.camera(key).update({setting: value}),
                             lambda w: "status")
    tab.set_background(picture)
    tab.refresh()
    check = tab.check
    assert check is not None and check.waitForStarted(5000)
    del tab
    gc.collect()
    assert check.waitForFinished(5000), "its check is stopped"
    QApplication.instance().processEvents()
    assert check not in settings.CHECKS
    assert "Traceback" not in capfd.readouterr().err


def test_preview_follows_the_file(cam, picture):
    tab = cam[0]
    tab.set_background(picture)
    tab.refresh()
    assert checked(tab)["ok"]
    tab.refresh()
    assert tab.check is None, "nothing to read again while the file stays the same"
    os.remove(picture)
    tab.refresh()  # as the tray does every few seconds
    assert checked(tab) == {"ok": False} and tab.preview.pixmap().isNull()
    assert cv2.imwrite(picture, np.full((90, 160, 3), 90, np.uint8))  # back, with another picture
    tab.refresh()
    assert checked(tab)["ok"] and not tab.preview.pixmap().isNull()
    assert tab.file_note.isHidden()


def test_window_reads_each_file_once(monkeypatch, tmp_path, picture):
    monkeypatch.setattr(v4l2, "list_controls", FakeWebcam().controls)
    config = Config(tmp_path / "config.json")
    worker = FakeWorker(config)
    worker.settings.update(background="file", background_file=picture)

    class Manager:
        error = None
        workers = {"cam": worker}

    window = settings.SettingsWindow(Manager(), config, lambda *a: None, lambda w: "status")
    window.open()
    tab = window.tabs.widget(0)
    assert len(settings.CHECKS) == 1, "opening the window must not start the check again"
    assert checked(tab)["ok"]
    window.close()


def test_check_that_cannot_start_is_reported(cam, picture, monkeypatch):
    tab, module_command = cam[0], settings.module_command
    monkeypatch.setattr(settings, "module_command", lambda name: (["/nonexistent/python"], {}))
    tab.set_background(picture)
    tab.refresh()
    QApplication.instance().processEvents()
    assert tab.check is None and tab.background == settings.UNCHECKED
    assert "could not be checked" in tab.file_note.text() and "blurred" not in tab.file_note.text()
    assert tab.worker.unreadable is None, "the check failed, not the file: the status is the stream's to tell"
    monkeypatch.setattr(settings, "module_command", module_command)
    monkeypatch.setattr(settings, "CHECK_AGAIN", 0)  # a moment later
    tab.refresh()
    assert checked(tab)["ok"] and tab.file_note.isHidden(), "tried again"


@pytest.mark.parametrize("answer", ["0", "{}", '{"ok": true}', '{"ok": "yes"}', "[1]"])
def test_check_with_a_strange_answer_counts_as_no_answer(cam, picture, monkeypatch, answer):
    tab = cam[0]
    monkeypatch.setattr(settings, "module_command", lambda name: (["/bin/sh", "-c", f"echo '{answer}'"], {}))
    tab.set_background(picture)
    tab.refresh()
    assert checked(tab) == settings.UNCHECKED
    assert "could not be checked" in tab.file_note.text() and tab.worker.unreadable is None


def test_slow_check_is_stopped(cam, picture, monkeypatch):
    tab, module_command = cam[0], settings.module_command
    monkeypatch.setattr(settings, "CHECK_TIMEOUT", 200)
    monkeypatch.setattr(settings, "module_command", lambda name: (["/bin/sh", "-c", "exec sleep 30"], {}))
    tab.set_background(picture)
    tab.refresh()
    deadline = time.monotonic() + 10
    while tab.check is not None and time.monotonic() < deadline:
        QApplication.instance().processEvents()
        time.sleep(0.02)
    assert tab.background == settings.UNCHECKED
    monkeypatch.setattr(settings, "CHECK_TIMEOUT", 20000)
    monkeypatch.setattr(settings, "module_command", module_command)  # the disk woke up
    tab.refresh()
    assert tab.check is None, "not tried again at every refresh: a moment later"
    monkeypatch.setattr(settings, "CHECK_AGAIN", 0)
    tab.refresh()
    assert tab.check is not None, "a file that took too long is tried again"
    assert tab.background == settings.UNCHECKED and "could not be checked" in tab.file_note.text()
    assert checked(tab)["ok"] and tab.file_note.isHidden()


def test_choice_survives_rebuilt_tabs(monkeypatch, tmp_path, picture):
    """A webcam plugged in while the file dialog is open rebuilds the tabs: the choice still counts."""
    monkeypatch.setattr(v4l2, "list_controls", FakeWebcam().controls)
    config = Config(tmp_path / "config.json")

    class Manager:
        error = None
        workers = {"a": FakeWorker(config, "a", "A cam")}

    manager = Manager()
    window = settings.SettingsWindow(manager, config, lambda key, name, value: config.camera(key).update({name: value}),
                                     lambda w: "status")
    window.open()
    window.tabs.widget(0).choose_background()
    manager.workers = {**manager.workers, "b": FakeWorker(config, "b", "B cam")}
    window.refresh()
    QApplication.instance().sendPostedEvents(None, 52)  # QEvent.DeferredDelete: the old tabs go
    dialog, = [d for d in window.findChildren(QFileDialog) if d.isVisible()]
    dialog.fileSelected.emit(picture)
    dialog.done(1)
    assert config.camera("a")["background_file"] == picture and config.camera("a")["background"] == "file"
    assert config.camera("b")["background_file"] is None
    window.close()


def test_rebuilt_tabs_stop_their_check(monkeypatch, tmp_path, picture, capfd):
    monkeypatch.setattr(v4l2, "list_controls", FakeWebcam().controls)
    monkeypatch.setattr(settings, "module_command", lambda name: (["/bin/sh", "-c", "exec sleep 30"], {}))
    config = Config(tmp_path / "config.json")
    worker = FakeWorker(config)
    worker.settings.update(background="file", background_file=picture)

    class Manager:
        error = None
        workers = {"cam": worker}

    manager = Manager()
    window = settings.SettingsWindow(manager, config, lambda *a: None, lambda w: "status")
    old = window.tabs.widget(0)
    check = old.check
    assert check is not None and check.state() != QProcess.ProcessState.NotRunning
    manager.workers = {"cam": worker, "b": FakeWorker(config, "b", "B cam")}
    window.refresh()  # a webcam was plugged in: every tab is rebuilt
    assert check.state() == QProcess.ProcessState.NotRunning and old.check is None
    QApplication.instance().sendPostedEvents(None, 52)  # QEvent.DeferredDelete
    QApplication.instance().processEvents()
    assert "Destroyed while process" not in capfd.readouterr().err
    for i in range(window.tabs.count()):
        window.tabs.widget(i).stop_check()
    window.close()


def test_hidden_preview_is_not_made(cam, picture):
    tab, _, config, _, _ = cam
    tab.set_background(picture)
    choose(tab, "blur")  # the file is remembered, its preview hidden
    tab.checked = None
    tab.refresh()
    assert tab.check is None and tab.checked is None, "no process for a preview nobody sees"
    choose(tab, "file")
    assert checked(tab)["ok"]


def test_preview_keeps_the_scale_it_was_made_for(cam, picture):
    """The tab asks for the preview before it is on a screen; the screen may then have another scale."""
    tab = cam[0]
    tab.devicePixelRatioF = lambda: 2.0
    tab.set_background(picture)
    tab.refresh()
    tab.devicePixelRatioF = lambda: 1.25
    assert checked(tab)["ok"]
    assert tab.check is None and tab.preview_scale == 2.0
    size = tab.preview.pixmap().deviceIndependentSize()
    assert (size.width(), size.height()) == (128, 72), "fills the preview, whatever the screen's scale is by then"


def test_video_is_announced(cam, tmp_path):
    tab = cam[0]
    path = str(tmp_path / "loop.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
    for level in (40, 120, 200):
        writer.write(np.full((90, 160, 3), level, np.uint8))
    writer.release()
    tab.set_background(path)
    tab.refresh()
    assert checked(tab)["video"]
    assert tab.file_note.text() == "Video: plays in a loop, without sound."


def test_status_names_the_effect(cam, picture):
    _, _, config, _, worker = cam
    assert camera_state(worker) == ("blur on", "idle")
    assert camera_status(worker) == "Blur on · idle"
    worker.settings["blur"] = False
    assert camera_state(worker)[0] == "blur off"
    worker.settings.update(background="file", background_file=picture)
    assert camera_state(worker)[0] == "custom background off"
    worker.settings["blur"] = True
    assert camera_status(worker) == "Custom background on · idle"
    worker.background_error = True  # the stream could not read the file
    assert camera_status(worker) == "Blur on · idle", "what the camera really shows"
    worker.background_error = False
    os.rename(picture, picture + ".away")
    assert camera_status(worker) == "Blur on · idle", "no such file: said before the camera is used"
    os.rename(picture + ".away", picture)
    worker.unreadable = [picture, file_stamp(picture)]  # the last stream, or the settings' check, could not read it
    assert camera_status(worker) == "Blur on · idle"
    time.sleep(0.02)
    assert cv2.imwrite(picture, np.full((90, 160, 3), 90, np.uint8))
    assert camera_status(worker) == "Custom background on · idle", "another file by now"
    i18n.setup("fr")
    assert camera_status(worker) == "Arrière-plan personnalisé activé · inactive"


def test_resolution(cam):
    tab, _, _, calls, _ = cam
    assert tab.resolution.itemText(0) == "Automatic (1280 × 720 · 30 fps)"
    tab.resolution.activated.emit(1)  # first listed mode
    assert calls[-1] == ("cam", "mode", {"width": 1280, "height": 720, "fps": 60.0})


def test_window_has_a_tab_per_webcam(monkeypatch, tmp_path):
    monkeypatch.setattr(v4l2, "list_controls", FakeWebcam().controls)
    config = Config(tmp_path / "config.json")

    class Manager:
        error = None
        workers = {}

    manager = Manager()
    window = settings.SettingsWindow(manager, config, lambda *a: None, lambda w: "status")
    assert window.tabs.count() == 0 and not window.empty.isHidden()
    manager.workers = {"b": FakeWorker(config, "b", "B cam"), "a": FakeWorker(config, "a", "A cam")}
    window.refresh()
    assert [window.tabs.tabText(i) for i in range(window.tabs.count())] == ["A cam", "B cam"]
    assert window.empty.isHidden()
