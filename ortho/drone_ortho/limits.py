"""Keep the process inside the memory and thread limits of a shared machine."""
import json
import os
import resource
import sys
import threading
import time


def apply_threads(threads):
    """Pin to `threads` cores and lower priority. Call before heavy work."""
    try:
        cores = sorted(os.sched_getaffinity(0))
        # The last cores: other services tend to be started on the first ones.
        os.sched_setaffinity(0, cores[-threads:])
        os.nice(10)
    except (AttributeError, OSError):
        pass
    import cv2
    cv2.setNumThreads(1)  # parallelism comes from our own thread pools
    try:                  # hand freed memory back instead of keeping a pool per thread
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-8, 2)               # M_ARENA_MAX
        libc.mallopt(-3, 1 << 20)         # M_MMAP_THRESHOLD: big arrays are unmapped at once
    except (OSError, AttributeError):
        pass


def rss_gb():
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1024**3
    except OSError:
        return peak_gb()


def peak_gb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**3 if sys.platform == "darwin" else 1024**2)


class MemoryGuard:
    """Stops the program if it ever goes over its limit, rather than slowing its neighbours.

    Finished work is on disk, so running the same command again continues.
    """

    def __init__(self, max_gb):
        self.max_gb = max_gb
        self._stop = threading.Event()

    def __enter__(self):
        threading.Thread(target=self._watch, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _watch(self):
        while not self._stop.wait(0.25):
            if rss_gb() > self.max_gb:
                sys.stderr.write(
                    f"\nStopped: memory use passed --max-memory-gb {self.max_gb}. Run the same "
                    "command again to continue, with fewer --threads or a higher limit.\n")
                sys.stderr.flush()
                os._exit(3)


def write_json(path, data):
    """Write through a temporary file so a stop never leaves half a file."""
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


class Clock:
    def __init__(self):
        self.steps = {}
        self._last = time.monotonic()

    def lap(self, name):
        now = time.monotonic()
        self.steps[name] = round(self.steps.get(name, 0) + now - self._last, 1)
        self._last = now
