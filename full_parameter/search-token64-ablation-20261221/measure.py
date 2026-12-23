import numpy as np, json, zlib, ctypes, ctypes.util, time
from pathlib import Path as P

p = P("search-distill-20261220/token64")
q = P(json.loads((p / "config.json").read_text())["parent_checkpoint"])
lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
lib.ZSTD_compress.argtypes = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int,
]
lib.ZSTD_compress.restype = ctypes.c_size_t
for a, b in [
    (p / "best", q),
    (p.parent / "hybrid/final", q),
    (p.parent / "hybrid/final", p.parent / "hybrid/best"),
]:
    files = [
        np.memmap(f / "model.safetensors", mode="r", dtype=np.uint16) for f in (a, b)
    ]
    print(a, b, [len(f) for f in files])
    n = 2**20
    x = np.hstack(
        [
            np.subtract(files[0][i : i + n], files[1][i : i + n])
            for i in range(n, min(map(len, files)) - n, 45 * n)
        ]
    )
    y = x.astype(np.int16)
    z = np.concatenate((x.astype("u1"), ((y + 128) >> 8).astype("u1"))).tobytes()
    size = len(z)
    buf = ctypes.create_string_buffer(size + 16384)
    print(
        "sampled",
        len(x),
        "different",
        np.count_nonzero(x) / len(x),
        "approx MiB",
        [
            lib.ZSTD_compress(buf, len(buf), z, size, level)
            / size
            * len(files[0])
            * 2
            / 2**20
            for level in [1, 4]
        ],
        flush=True,
    )
