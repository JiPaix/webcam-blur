"""Whether a file changed, asked without ever waiting long for the disk.

The tray asks about the files chosen as backgrounds every second or so, to have them read
again when they change. A file on a network folder that stopped answering would block
whoever asks: the settings window, or the thread that has to stop the stream and release
the webcam. So the disk is asked in a thread, and the last known answer serves meanwhile.
"""

import os
import threading
import time

PATIENCE = 0.5  # seconds a caller waits for an answer (a disk gives it in microseconds)
UNKNOWN = "unknown"  # in place of a stamp: the disk never answered about this file yet (it has to wake up)
SHORT_PATIENCE = 0.1  # for the window and the menu, which must not stutter: a slow disk tells the next time


def file_stamp(path):
    """What tells a file was written again or replaced (even by one of the same size and
    date, as restored backups are), or None if it is not there."""
    try:
        status = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    return [status.st_mtime_ns, status.st_size, status.st_ctime_ns, status.st_ino]


class Stamps:
    def __init__(self, stamp=file_stamp):
        self.stamp = stamp  # tests pass a slow one
        self.known = {}     # path -> last answer
        self.asking = {}    # path -> (Event, time) of the question still without an answer
        self.lock = threading.Lock()

    def get(self, path, patience=PATIENCE):
        """The file's stamp, None if it is not there; the last known one if the disk does not
        answer within ``patience`` seconds (the answer then serves the next call), UNKNOWN if
        it never did."""
        if not path:
            return None
        with self.lock:
            if path not in self.asking:
                done = threading.Event()
                self.asking[path] = (done, time.monotonic())
                threading.Thread(target=self._ask, args=(path, done), daemon=True, name="file-stamp").start()
            done, since = self.asking[path]
        # Whoever asks waits for the answer, but only until the question is ``patience`` old:
        # after that the disk is slow or stuck, and nobody waits again for this question (the
        # window asks several times per refresh).
        done.wait(max(0.0, since + patience - time.monotonic()))
        with self.lock:
            return self.known.get(path, UNKNOWN)

    def _ask(self, path, done):
        stamp = self.stamp(path)
        with self.lock:
            self.known[path] = stamp
            del self.asking[path]
        done.set()


stamps = Stamps()
