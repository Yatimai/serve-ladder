"""serve-ladder step3_tail: a JSON-lines file written by a background thread. The hot loop of vLLM only builds one line
of text and puts it in a queue; the thread writes the queue to the file every half second; atexit writes the rest in
the API server process, which exits normally. vLLM kills the engine core process at shutdown (shutdown_timeout 0), so
its file holds the lines drained up to then: the engine is idle for seconds before a block stops, so none is lost."""
import atexit
import json
import os
import queue
import threading
import time

PERIOD_S = 0.5
CLOCK_EVERY_S = 1.0


def clocks():
    """The three clocks read together: wall (time.time), monotonic (time.monotonic), perf (time.perf_counter)."""
    return {"wall": time.time(), "mono": time.monotonic(), "perf": time.perf_counter()}


class LineWriter:
    def __init__(self, path):
        self.path = path
        self.queue = queue.SimpleQueue()
        self.stop = threading.Event()
        self.file = open(path, "a")
        self.last_clock = 0.0
        self.thread = threading.Thread(target=self._loop, name="serve-ladder-tail-writer", daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def put(self, record):
        """One record (a dict), serialised here, in the caller's thread, so the writer thread never holds the
        interpreter lock for long; a clock line is added at most once per CLOCK_EVERY_S."""
        now = time.monotonic()
        if now - self.last_clock >= CLOCK_EVERY_S:
            self.last_clock = now
            self.queue.put(json.dumps({"c": clocks()}, separators=(",", ":")))
        self.queue.put(json.dumps(record, separators=(",", ":")))

    def _drain(self):
        lines = []
        while True:
            try:
                lines.append(self.queue.get_nowait())
            except queue.Empty:
                break
        if lines:
            self.file.write("\n".join(lines) + "\n")
            self.file.flush()

    def _loop(self):
        while not self.stop.is_set():
            self._drain()
            self.stop.wait(PERIOD_S)
        self._drain()

    def close(self):
        if self.stop.is_set():
            return
        self.stop.set()
        self.thread.join(timeout=5)
        self._drain()  # anything put after the thread's last drain
        try:
            self.file.close()
        except OSError:
            pass


def out_dir():
    """The folder named by SERVE_LADDER_TAIL_DIR, or None (the plugins then do nothing)."""
    d = os.environ.get("SERVE_LADDER_TAIL_DIR")
    if not d:
        return None
    os.makedirs(d, exist_ok=True)
    return d


def file_md5(path):
    import hashlib
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()
