"""Sum tensor bytes of a GGUF by group (encoder layers, decoder, other) from the tensor-info table.

    python gguf_sizes.py model.gguf
"""
import re
import struct
import sys
from collections import defaultdict

# ggml type -> (block size, bytes per block)
T = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
     10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 30: (1, 2)}

f = open(sys.argv[1], "rb")
rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))  # noqa: E731


def rstr():
    (n,) = rd("Q")
    return f.read(n).decode("utf-8", "replace")


def rval(t):
    fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if t in fmts:
        return rd(fmts[t])[0]
    if t == 8:
        return rstr()
    if t == 9:
        (et,) = rd("I")
        (n,) = rd("Q")
        return [rval(et) for _ in range(n)]
    raise ValueError(t)


magic, ver = f.read(4), rd("I")[0]
n_t, n_kv = rd("QQ")
for _ in range(n_kv):
    rstr()
    (t,) = rd("I")
    rval(t)
groups = defaultdict(int)
layer = defaultdict(int)
types = defaultdict(int)
for _ in range(n_t):
    name = rstr()
    (nd,) = rd("I")
    dims = rd("Q" * nd)
    (typ,) = rd("I")
    rd("Q")
    ne = 1
    for x in dims:
        ne *= x
    bs, bb = T.get(typ, (1, 4))
    nbytes = ne // bs * bb
    m = re.search(r"(enc|encoder)[^0-9]*\.(\d+)\.", name) or re.search(r"enc.*?blk\.(\d+)", name)
    g = "encoder-layers" if re.search(r"enc", name) and re.search(r"\.\d+\.", name) else \
        ("decoder" if re.search(r"dec", name) else "other(enc-pre/emb/head)")
    groups[g] += nbytes
    types[(g, typ)] += nbytes
    if g == "encoder-layers":
        n = re.search(r"\.(\d+)\.", name).group(1)
        layer[int(n)] += nbytes
for g, v in groups.items():
    print(f"{g}: {v / 2**20:.1f} MiB")
if layer:
    print(f"encoder layers: {len(layer)}, per layer {min(layer.values()) / 2**20:.1f}-{max(layer.values()) / 2**20:.1f} MiB")
print({f"{g}/t{t}": round(v / 2**20, 1) for (g, t), v in sorted(types.items())})
