"""Webcam settings window: one tab per webcam with the background (blurred, or replaced by an
image or a video), resolution and the webcam's own image controls (exposure, white balance,
focus…).

The image controls live in the webcam and also apply to the raw camera. The ones changed
here are saved in the config and set again whenever the webcam is plugged in (see
Manager.add), since webcams forget them when unplugged.
"""

import base64
import html
import json
import os
import signal
import time
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QProcess, QProcessEnvironment, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                             QPushButton, QScrollArea, QSizePolicy, QSlider, QTabWidget, QVBoxLayout, QWidget)

from . import v4l2
from .files import SHORT_PATIENCE, stamps
from .i18n import number, tr
from .proc import module_command

# Known controls, in display order, by section. Others follow, under "Other", as the
# webcam lists them.
SECTIONS = {
    "image": ["brightness", "contrast", "saturation", "hue", "sharpness", "gamma", "gain",
              "backlight_compensation"],
    "white_balance": ["white_balance_automatic", "white_balance_temperature"],
    "exposure": ["auto_exposure", "exposure_time_absolute", "exposure_dynamic_framerate",
                 "power_line_frequency"],
    "focus": ["focus_automatic_continuous", "focus_absolute", "zoom_absolute", "pan_absolute",
              "tilt_absolute"],
}
EXPOSURE = "exposure_time_absolute"  # in units of 100 µs

EFFECTS = ("off", "blur", "file")  # the background choices, in display order
# File types offered when choosing a background. Any other file OpenCV or FFmpeg reads works too
# ("All files"): what a file is comes from reading it (see background.py).
MEDIA = ("jpg jpeg png webp avif heic heif jxl bmp tif tiff gif apng "
         "mp4 m4v mov mkv webm avi mpg mpeg ts wmv flv ogv 3gp").split()
PREVIEW_WIDTH = 128
UNCHECKED = {"ok": False, "unchecked": True}  # the check gave no answer: nothing is known of the file
CHECK_TIMEOUT = 20000  # ms: a check that takes longer (a stalled network folder) is stopped
CHECK_AGAIN = 60       # s before a stopped check is tried again (the disk may have woken up)
# The checks that run. Kept here, not by their tab: Qt ends a running process that is deleted
# and tells its slots so, and a tab that Python's garbage collector deletes would take its
# check along at a time when slots cannot run (Python 3.11 and 3.12 end the whole app there).
CHECKS = set()


def hold(check):
    if not getattr(hold, "watched", False):
        QCoreApplication.instance().aboutToQuit.connect(drop_all)  # none is left running when the app ends
        hold.watched = True
    CHECKS.add(check)


def kill(check):
    """Stop a check, with the ffmpeg it may be waiting for: its process leads a group (see
    background.py), once it got that far."""
    pid = check.processId()
    if pid:
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:  # no such group yet: it has started nothing
            pass
    check.kill()


def drop(check):
    """End a check nobody waits for any more, without a word to its slots."""
    CHECKS.discard(check)
    if sip.isdeleted(check):
        return
    for told in (check.finished, check.errorOccurred):
        try:
            told.disconnect()
        except TypeError:  # nothing connected (any more)
            pass
    kill(check)
    check.waitForFinished(1000)
    check.deleteLater()


def drop_all():
    for check in list(CHECKS):
        drop(check)


def mode_text(mode):
    return tr("mode.label", width=mode.width, height=mode.height, fps=f"{mode.fps:g}")


def control_name(control):
    key = f"control.{control.key}"
    name = tr(key)
    return control.name if name == key else name


def menu_item_name(control, index):
    key = f"control.{control.key}.{index}"
    name = tr(key)
    return control.menu[index] if name == key else name


def value_text(control, value):
    if control.key == EXPOSURE:
        return tr("unit.ms", value=number(value / 10, 1))
    if control.key == "white_balance_temperature":
        return tr("unit.kelvin", value=value)
    if control.key in ("pan_absolute", "tilt_absolute"):  # arc seconds
        return f"{number(value / 3600)}°"
    return str(value)


def sections(controls):
    known = {key: name for name, keys in SECTIONS.items() for key in keys}
    grouped = {name: [] for name in [*SECTIONS, "other"]}
    for name, keys in SECTIONS.items():
        grouped[name] = [c for key in keys for c in controls if c.key == key]
    grouped["other"] = [c for c in controls if c.key not in known]
    return [(name, items) for name, items in grouped.items() if items]


def set_background(set_camera, key, path):
    """Show ``path`` instead of the camera's background."""
    set_camera(key, "background_file", path)
    set_camera(key, "background", "file")
    set_camera(key, "blur", True)


class ElidedLabel(QLabel):
    """A label that shortens its text with … instead of widening the window."""

    def __init__(self):
        super().__init__()
        self.full = ""
        self.setTextFormat(Qt.TextFormat.PlainText)  # a file may be named <b>beach</b>.png
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text):
        self.full = text
        self.elide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.elide()

    def elide(self):
        self.setText(self.fontMetrics().elidedText(self.full, Qt.TextElideMode.ElideMiddle, self.width()))


class CameraTab(QWidget):
    def __init__(self, worker, config, set_camera, status_text):
        super().__init__()
        self.worker, self.config = worker, config
        self.set_camera, self.status_text = set_camera, status_text
        self.key = worker.camera.key
        self.rows = {}  # control key -> (control, widget, value label or None)
        self.controls = {}
        self.save_timer = QTimer(self, singleShot=True, interval=500, timeout=config.save)

        layout = QVBoxLayout(self)
        self.status = QLabel()
        layout.addWidget(self.status)
        form = QFormLayout()
        # Whatever the desktop's style prefers (Breeze: fields at their smallest, labels to the
        # right): lists as wide as the window, labels in a column on the left.
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(form)

        self.effect = QComboBox()
        for effect in EFFECTS:
            self.effect.addItem(tr(f"settings.background.{effect}"))
        self.effect.activated.connect(self.on_effect)
        form.addRow(tr("settings.background"), self.effect)
        # The image or video shown instead of the background: preview, name, and its own blur.
        self.file_box = QWidget()
        box = QVBoxLayout(self.file_box)
        box.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.preview = QLabel()
        self.preview.setFixedSize(PREVIEW_WIDTH, PREVIEW_WIDTH * 9 // 16)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setFrameShape(QLabel.Shape.StyledPanel)
        row.addWidget(self.preview)
        names = QVBoxLayout()
        self.file_name = ElidedLabel()
        names.addWidget(self.file_name)
        self.file_note = QLabel()  # "video, plays in a loop", or why the file cannot be used
        self.file_note.setWordWrap(True)
        names.addWidget(self.file_note)
        row.addLayout(names, 1)
        choose = QPushButton(tr("settings.background.choose"))
        choose.clicked.connect(self.choose_background)
        row.addWidget(choose)
        box.addLayout(row)
        self.file_blur = QCheckBox(tr("settings.background.blur_file"))
        self.file_blur.toggled.connect(lambda on: self.set_camera(self.key, "background_blur", on))
        box.addWidget(self.file_blur)
        form.addRow("", self.file_box)
        self.checked = None      # (file, its date and size, preview size) the preview shows or is made for
        self.check = None        # the process reading that file (see background.py)
        self.background = None   # its answer
        self.preview_scale = 1.0
        self.slow = None         # what a check gave no answer for (it was stopped for taking too long, or crashed)
        self.slow_since = 0.0    # when
        self.checking = None     # [file, stamp] of the running check

        self.resolution = QComboBox()
        self.modes = [None] + v4l2.menu_modes(worker.modes)
        for _ in self.modes:
            self.resolution.addItem("")
        self.resolution.activated.connect(self.on_resolution)
        form.addRow(tr("settings.resolution"), self.resolution)
        self.pending = QLabel(tr("settings.resolution_pending"))
        self.pending.setWordWrap(True)
        self.pending.setEnabled(False)
        layout.addWidget(self.pending)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inner = QWidget()
        self.image = QVBoxLayout(inner)
        scroll.setWidget(inner)
        layout.addWidget(scroll, 1)

        note = QLabel(tr("settings.image_note"))
        note.setWordWrap(True)
        note.setEnabled(False)
        layout.addWidget(note)
        reset = QPushButton(tr("settings.reset"))
        reset.clicked.connect(self.reset)
        buttons = QHBoxLayout()
        buttons.addWidget(reset)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.build_controls()
        self.refresh()

    # --- image controls ---

    def read_controls(self):
        try:
            return {c.key: c for c in v4l2.list_controls(self.worker.camera.path)}
        except OSError:
            return None

    def build_controls(self):
        controls = self.read_controls()
        if not controls:
            self.image.addWidget(QLabel(tr("settings.no_controls")))
            return
        self.controls = controls
        for section, items in sections(list(controls.values())):
            box = QGroupBox(tr(f"settings.section.{section}"))
            form = QFormLayout(box)
            for c in items:
                label = None
                if c.type == v4l2.CTRL_BOOLEAN or (c.minimum, c.maximum) == (0, 1):
                    widget = QCheckBox(control_name(c))
                    widget.toggled.connect(lambda on, k=c.key: self.on_change(k, int(on)))
                    form.addRow(widget)
                elif c.type == v4l2.CTRL_MENU:
                    widget = QComboBox()
                    for index in c.menu:
                        widget.addItem(menu_item_name(c, index), index)
                    widget.activated.connect(lambda i, k=c.key, w=widget: self.on_change(k, w.itemData(i)))
                    form.addRow(control_name(c), widget)
                else:
                    widget = QSlider(Qt.Orientation.Horizontal)
                    widget.setRange(c.minimum, c.maximum)
                    widget.setSingleStep(c.step)
                    widget.setPageStep(max(c.step, (c.maximum - c.minimum) // 10 // c.step * c.step))
                    label = QLabel()
                    label.setMinimumWidth(label.fontMetrics().horizontalAdvance("00000,0 ms"))
                    widget.valueChanged.connect(lambda v, k=c.key: self.on_slide(k, v))
                    row = QHBoxLayout()
                    row.addWidget(widget, 1)
                    row.addWidget(label)
                    form.addRow(control_name(c), row)
                self.rows[c.key] = (c, widget, label)
                if c.key == EXPOSURE:
                    self.exposure_hint = QLabel()
                    self.exposure_hint.setWordWrap(True)
                    form.addRow(self.exposure_hint)
            self.image.addWidget(box)
        self.image.addStretch(1)
        self.show_controls()

    def show_controls(self, skip=None):
        """Show the webcam's current values and which controls are active."""
        for key, (c, widget, label) in self.rows.items():
            current = self.controls.get(key, c)
            widget.setEnabled(not current.inactive)
            if key == skip or (isinstance(widget, QSlider) and widget.isSliderDown()):
                continue
            widget.blockSignals(True)
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(current.value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(max(0, widget.findData(current.value)))
            else:
                widget.setValue(current.value)
                label.setText(value_text(c, current.value))
            widget.blockSignals(False)
        self.show_exposure_hint()

    def show_exposure_hint(self):
        if EXPOSURE not in self.rows:
            return
        c, widget, _ = self.rows[EXPOSURE]
        fps = self.worker.wanted_mode().fps if self.worker.modes else 30.0
        limit = round(10000 / fps)  # longest exposure that still fits in one frame
        too_long = widget.isEnabled() and widget.value() > limit
        self.exposure_hint.setText(tr("settings.exposure_slow" if too_long else "settings.exposure_limit",
                                      limit=value_text(c, limit), fps=f"{fps:g}"))
        self.exposure_hint.setEnabled(too_long)
        self.exposure_hint.setVisible(widget.isEnabled())

    def on_slide(self, key, value):
        c, widget, label = self.rows[key]
        value = round(value / c.step) * c.step if c.step > 1 else value
        label.setText(value_text(c, value))
        self.on_change(key, value)

    def on_change(self, key, value):
        c = self.rows[key][0]
        try:
            v4l2.set_control(self.worker.camera.path, c.id, value)
        except OSError:
            pass  # refused (e.g. inactive): the refresh below shows the real value
        self.config.camera(self.key)["controls"][key] = value
        self.save_timer.start()
        self.controls = self.read_controls() or self.controls  # auto modes change other controls
        self.show_controls(skip=key)

    def reset(self):
        saved = self.config.camera(self.key)["controls"]
        saved.clear()
        self.config.save()
        defaults = {key: c.default for key, (c, _w, _l) in self.rows.items()}
        try:
            v4l2.apply_controls(self.worker.camera.path, defaults)
        except OSError:
            pass
        self.controls = self.read_controls() or self.controls
        self.show_controls()

    # --- background, resolution, status ---

    def on_effect(self, index):
        effect = EFFECTS[index]
        if effect == "file" and not self.worker.settings["background_file"]:
            self.choose_background()  # shown once a file is chosen
            return
        if effect != "off":
            self.set_camera(self.key, "background", effect)
        self.set_camera(self.key, "blur", effect != "off")

    def choose_background(self):
        """Ask for an image or a video, without blocking the window."""
        current = self.worker.settings["background_file"]
        folder = os.path.dirname(current) if current else \
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        # In both cases: cameras and phones write IMG_0001.JPG, and some file dialogs (GTK's)
        # tell the two apart.
        patterns = " ".join(f"*.{e} *.{e.upper()}" for e in MEDIA)
        filters = "{} ({});;{} (*)".format(tr("settings.background.files"), patterns,
                                          tr("settings.background.all_files"))
        # The window's, not the tab's: tabs are rebuilt when a webcam is plugged in, and the
        # choice is for the camera, whichever tab shows it by then.
        dialog = QFileDialog(self.window(), tr("settings.background.choose_title"), folder, filters)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setOption(QFileDialog.Option.HideNameFilterDetails)  # the list of extensions is long
        dialog.fileSelected.connect(lambda path, key=self.key, set_camera=self.set_camera:
                                    set_background(set_camera, key, path))
        dialog.rejected.connect(self.refresh)  # nothing chosen: the list goes back to what it was
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def set_background(self, path):
        set_background(self.set_camera, self.key, path)

    def check_background(self):
        """Read the chosen file in a throwaway process (the tray never loads OpenCV): whether
        it can be used, and its preview, cropped as the camera will show it."""
        chosen = self.worker.settings
        if not (chosen["blur"] and chosen["background"] == "file"):
            return  # the preview is not shown
        path = chosen["background_file"]
        mode = self.worker.wanted_mode() if self.worker.modes else None
        size = (PREVIEW_WIDTH, round(PREVIEW_WIDTH * mode.height / mode.width) if mode else PREVIEW_WIDTH * 9 // 16)
        # Read again when the file changes, comes back or goes.
        asked = (path, stamps.get(path, SHORT_PATIENCE), size)
        if asked == self.checked or (asked == self.slow and time.monotonic() - self.slow_since < CHECK_AGAIN):
            return
        self.checked = asked
        # A file that took too long is tried again, and counts as unreadable until it is read.
        self.background = UNCHECKED if asked == self.slow else None
        self.slow = None
        if self.check is not None:
            kill(self.check)  # still reading the previous file; on_checked() disposes of it
            self.check = None
        self.preview.setFixedSize(*size)
        self.show_background()  # the name now, the preview when it is ready
        if not path:
            return
        # As many pixels as the screen shows. Remembered: the window may be on another screen,
        # or only then on a screen at all, when the preview arrives.
        self.preview_scale = scale = self.devicePixelRatioF()
        self.checking = list(asked[:2])  # [file, stamp], as the worker names what cannot be read
        cmd, env = module_command("background")
        self.check = check = QProcess()
        hold(check)
        environment = QProcessEnvironment()
        for name, value in env.items():
            environment.insert(name, value)
        check.setProcessEnvironment(environment)
        check.setProcessChannelMode(QProcess.ProcessChannelMode.ForwardedErrorChannel)  # why it failed: in the log
        # The check knows its tab without keeping it: the tab may go first (see CHECKS), and
        # the check is then stopped.
        tab = weakref.ref(self, lambda _: sip.isdeleted(check) or kill(check))

        def alive():
            target = tab()
            return target if target is not None and not sip.isdeleted(target) else None

        def ended(*_):
            CHECKS.discard(check)
            check.deleteLater()
            target = alive()
            if target is not None:
                target.on_checked(check)

        def too_long():
            target = alive()
            if target is not None:
                target.stop_slow_check(check)
            else:
                kill(check)

        check.finished.connect(ended)
        check.errorOccurred.connect(  # "finished" does not come for a process that could not start
            lambda error: error == QProcess.ProcessError.FailedToStart and ended())
        QTimer(check, singleShot=True, interval=CHECK_TIMEOUT, timeout=too_long).start()
        check.start(cmd[0], [*cmd[1:], path, str(round(size[0] * scale)), str(round(size[1] * scale))])

    def stop_slow_check(self, check):
        if check is self.check:
            self.slow, self.slow_since, self.checked = self.checked, time.monotonic(), None  # tried again later
        kill(check)

    def stop_check(self):
        """Before the tab goes: a check still running would report to a tab that is no more."""
        if self.check is not None:
            check, self.check = self.check, None
            drop(check)

    def on_checked(self, check):
        if sip.isdeleted(self) or sip.isdeleted(self.status):
            return  # the tab is being deleted
        if check is not self.check:
            return  # another file was chosen meanwhile
        self.check = None
        try:
            answer = json.loads(bytes(check.readAllStandardOutput()).decode().strip().splitlines()[-1])
        except (ValueError, IndexError):
            answer = None
        if isinstance(answer, dict) and answer.get("ok") is True and isinstance(answer.get("preview"), str):
            self.background = {"ok": True, "preview": answer["preview"], "video": bool(answer.get("video"))}
        elif isinstance(answer, dict) and answer.get("ok") is False:
            self.background = {"ok": False}
        else:
            # No answer: it crashed, or was stopped for taking too long. That says nothing of
            # what the stream can read: the status is left to it, and the check is tried again later.
            self.background = UNCHECKED
            if self.checked is not None:
                self.slow, self.slow_since, self.checked = self.checked, time.monotonic(), None
        # The status then says what the camera will show, before any app uses it.
        if self.background == {"ok": False}:
            self.worker.unreadable = self.checking
        elif self.background["ok"] and self.worker.unreadable == self.checking:
            self.worker.unreadable = None
        self.status.setText(self.status_text(self.worker))
        self.show_background()

    def show_background(self):
        path, result = self.worker.settings["background_file"], self.background
        self.file_name.set_full_text(os.path.basename(path) if path else tr("settings.background.none"))
        # As it is written: a tooltip would take a name with <…> in it for formatted text.
        self.file_name.setToolTip(f"<p style='white-space:pre'>{html.escape(path)}</p>" if path else "")
        pixmap = QPixmap()
        note = ""
        if result is not None and not result["ok"]:
            note = tr("settings.background.unchecked" if result.get("unchecked") else "settings.background.unreadable")
        elif result is not None:
            pixmap.loadFromData(base64.b64decode(result["preview"]))
            pixmap.setDevicePixelRatio(self.preview_scale)
            note = tr("settings.background.video") if result["video"] else ""
        self.preview.setPixmap(pixmap)
        self.file_note.setText(note)
        self.file_note.setVisible(bool(note))
        self.file_note.setEnabled(result is not None and not result["ok"])  # greyed unless it is a problem

    def on_resolution(self, index):
        mode = self.modes[index]
        self.set_camera(self.key, "mode", mode.to_config() if mode else None)

    def refresh(self):
        w = self.worker
        self.status.setText(self.status_text(w))
        effect = "off" if not w.settings["blur"] else "file" if w.settings["background"] == "file" else "blur"
        self.effect.setCurrentIndex(EFFECTS.index(effect))
        self.file_box.setVisible(effect == "file")
        self.file_blur.blockSignals(True)
        self.file_blur.setChecked(w.settings["background_blur"])
        self.file_blur.blockSignals(False)
        self.check_background()
        if w.modes:
            chosen = v4l2.find_mode(w.modes, w.settings.get("mode"))
            for i, mode in enumerate(self.modes):
                text = tr("settings.resolution_auto", mode=mode_text(v4l2.auto_mode(w.modes))) \
                    if mode is None else mode_text(mode)
                self.resolution.setItemText(i, text)
            keys = [m.key() if m else None for m in self.modes]
            chosen_key = chosen.key() if chosen else None
            self.resolution.setCurrentIndex(keys.index(chosen_key) if chosen_key in keys else 0)
        self.pending.setVisible(w.mode_pending)
        if self.isVisible() and self.rows:
            # Values changed elsewhere (another app, or the webcam's automatic modes).
            self.controls = self.read_controls() or self.controls
            self.show_controls()


class SettingsWindow(QWidget):
    def __init__(self, manager, config, set_camera, status_text):
        super().__init__()
        self.manager, self.config = manager, config
        self.set_camera, self.status_text = set_camera, status_text
        self.setWindowTitle(tr("settings.title"))
        self.resize(560, 720)
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.empty = QLabel()
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty)
        close = QPushButton(tr("settings.close"))
        close.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(close)
        layout.addLayout(buttons)
        self.layout_key = None
        self.refresh()

    def open(self):
        self.refresh()
        self.show()
        self.raise_()
        self.activateWindow()

    def refresh(self):
        workers = sorted(self.manager.workers.values(), key=lambda w: w.camera.name)
        key = tuple((w.camera.key, len(w.modes)) for w in workers)
        if key != self.layout_key:  # webcams plugged/unplugged, or their modes just listed
            self.layout_key = key
            current = self.tabs.currentWidget()
            current_key = current.key if current else None
            while self.tabs.count():
                tab = self.tabs.widget(0)
                self.tabs.removeTab(0)
                tab.stop_check()
                tab.deleteLater()
            for w in workers:
                tab = CameraTab(w, self.config, self.set_camera, self.status_text)
                self.tabs.addTab(tab, w.camera.name)
                if w.camera.key == current_key:
                    self.tabs.setCurrentWidget(tab)
        self.tabs.setVisible(bool(workers))
        self.empty.setVisible(not workers)
        self.empty.setText(self.manager.error or tr("menu.no_cameras"))
        for i in range(self.tabs.count()):
            self.tabs.widget(i).refresh()
