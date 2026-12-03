"""Cold-SSD read time of the streamed encoder weights: evict the .bin from the page cache, then read the 32 layers
the way StreamedEncoder does (one preadv per tensor), single thread, and again warm."""
import os, sys, time
sys.path.insert(0, os.path.expanduser("~/.cache/taccuino-bench/arena/candidates/D-common"))
import numpy as np, dstream
path = sys.argv[1]
fd = os.open(path, os.O_RDONLY)
xml = path.replace(".bin", ".xml")
offs = sorted(dstream._const_offsets(xml).values())
big = [(o, s) for o, s in offs if s >= 1_000_000]
buf = bytearray(max(s for _, s in big))
for label in ("cold", "warm"):
    if label == "cold":
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    t = time.time(); n = 0
    for o, s in big:
        n += os.preadv(fd, [memoryview(buf)[:s]], o)
    dt = time.time() - t
    print(f"{label}: {n/2**20:.0f} MB in {dt:.2f} s = {n/2**20/dt:.0f} MB/s")
