"""Have libhdf5 make the same changes to a file as `oxih5::FileEditor`.

Called by h5py_edit_tests.rs:

    python3 h5py_edit.py make DIR SEED LIBVER    writes for each case X_edit.h5, to be
        changed by oxih5, and X_want.h5, a copy with the changes made by libhdf5;
        data.bin; and plan.txt with tab-separated lines:
            extend FILE PATH SHAPE
            append FILE PATH OFFSET LENGTH           a part of data.bin
            write  FILE PATH SELECTION OFFSET LENGTH
        where SELECTION is start:stride:count:block for each dimension.
    python3 h5py_edit.py check DIR        compares the two files of each case,
        then lets libhdf5 change the edited one further and compares again.
"""

import ctypes
import os
import random
import shutil
import sys

try:
    import h5py
    import numpy as np
except ImportError:
    print("no h5py")
    sys.exit(3)

from h5py import h5d, h5f, h5p, h5s, h5t, h5z

MODE, OUT = sys.argv[1:3]
C = ctypes.CDLL(h5py.defs.__file__)
C.H5Pset_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
C.H5Pset_istore_k.argtypes = [ctypes.c_int64, ctypes.c_uint]
NONE = h5s.UNLIMITED
RECORD = np.dtype({"names": ["a", "b"], "formats": ["<i2", ">f8"], "offsets": [0, 4], "itemsize": 16})

# name: dtype, shape, maximum, chunk, what else
DATASETS = {
    "ea": ("<i4", (5,), (NONE,), (2,), ""),
    "ea_empty": ("<i4", (0,), (NONE,), (3,), "fill"),
    "ea_gzip": ("<i4", (5,), (NONE,), (2,), "gzip"),
    "ea_2d": ("<i2", (3, 4), (NONE, 6), (2, 3), "fill"),
    "ea_last": (">f8", (3, 4), (5, NONE), (2, 3), "shuffle gzip"),
    "ea_record": (RECORD, (3,), (NONE,), (4,), "gzip fletcher"),
    "bt": ("<i4", (3, 3), (NONE, NONE), (2, 2), ""),
    "bt_gzip": ("<f4", (3, 3), (NONE, NONE), (2, 2), "shuffle gzip fletcher fill"),
    "bt_3d": ("i1", (2, 3, 2), (NONE, 5, NONE), (2, 2, 1), "gzip"),
    "fa": ("<i4", (5, 5), (12, 9), (2, 2), ""),
    "fa_gzip": ("<i4", (5, 5), (12, 9), (2, 2), "gzip fill"),
    "fa_paged": ("u1", (600,), (2500,), (1,), "fill"),
    "single": ("<i4", (6, 4), None, (6, 4), ""),
    "single_gzip": ("<i4", (6, 4), None, (6, 4), "gzip"),
    "single_room": ("<i4", (3, 4), (6, 4), (6, 4), "fill"),
    "implicit": ("<i4", (4, 4), (9, 8), (2, 3), "early fill"),
    "implicit_one": ("<i4", (3,), (12,), (2,), "early"),
    "edge": ("<i4", (5, 4), (NONE, 9), (3, 3), "gzip edge"),
    "edge_fa": ("<i4", (5, 4), (11, 9), (3, 3), "shuffle gzip edge fill"),
    "scaled": ("<i4", (7,), (NONE,), (4,), "scale fill"),
    "scaled_raw": ("<i4", (7,), (NONE,), (4,), "scale32"),
    "bits": ("<i2", (7,), (NONE,), (4,), "nbit"),
    "flat": ("<i4", (4, 5), None, None, "fill"),
    "small": ("<i2", (3, 4), None, None, "compact"),
}


def create(f, name, dtype, shape, limit, chunk, what, values):
    what = what.split()
    dtype = np.dtype(dtype)
    kind = h5t.py_create(dtype, logical=True)
    plist = h5p.create(h5p.DATASET_CREATE)
    if chunk:
        plist.set_chunk(chunk)
    if "compact" in what:
        plist.set_layout(h5d.COMPACT)
    if "early" in what:
        plist.set_alloc_time(h5d.ALLOC_TIME_EARLY)
    if "fill" in what:
        plist.set_fill_value(np.array(7, dtype))
    if "nbit" in what:
        kind = kind.copy()
        kind.set_precision(12)
        kind.set_offset(2)
        plist.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL)
    if "scale" in what:
        plist.set_scaleoffset(h5z.SO_INT, 0)
    if "scale32" in what:
        plist.set_scaleoffset(h5z.SO_INT, 32)
    if "shuffle" in what:
        plist.set_shuffle()
    if "gzip" in what:
        plist.set_deflate(4)
    if "fletcher" in what:
        plist.set_fletcher32()
    if "edge" in what and f.libver[0] != "earliest" and f.libver[0] != "v108":
        assert C.H5Pset_chunk_opts(plist.id, 2) >= 0
    space = h5s.create_simple(shape, limit or shape)
    d = h5d.create(f.id, name.encode(), kind, space, plist)
    if values is not None and 0 not in shape:
        d.write(h5s.ALL, h5s.ALL, values)


def some(rng, dtype, count):
    """Random elements, with zeros in the padding of records."""
    out = np.zeros(count, dtype)
    if out.dtype.names:
        out["a"] = rng.integers(-99, 99, count)
        out["b"] = rng.integers(-99, 99, count) / 4
    else:
        out[...] = rng.integers(0, 100, count)
    return out


def make(seed, libver):
    rng = np.random.default_rng(seed)
    pick = random.Random(seed)
    plan = []
    data = bytearray()
    for user_block in (0, 1024):
        case = f"{libver}_{user_block}"
        names = [os.path.join(OUT, f"{case}_{w}.h5") for w in ("edit", "want")]
        fcpl = h5p.create(h5p.FILE_CREATE)
        fcpl.set_userblock(user_block)
        if user_block:
            # A superblock of version 1, or an extension, and small nodes.
            assert C.H5Pset_istore_k(fcpl.id, 2) >= 0
        fapl = h5p.create(h5p.FILE_ACCESS)
        version = {
            "earliest": h5f.LIBVER_EARLIEST,
            "v108": h5f.LIBVER_V18,
            "v110": h5f.LIBVER_V110,
            "latest": h5f.LIBVER_LATEST,
        }[libver]
        fapl.set_libver_bounds(version, max(version, h5f.LIBVER_V110))
        fid = h5f.create(names[0].encode(), h5f.ACC_TRUNC, fcpl, fapl)
        with h5py.File(fid) as f:
            f.attrs["title"] = "unchanged"
            f["other"] = np.arange(50.0)
            f["text"] = ["one", "two", "three"]
            for name, (dtype, shape, *rest) in DATASETS.items():
                size = int(np.prod(shape))
                values = some(rng, dtype, size).reshape(shape)
                create(f, name, dtype, shape, *rest, values)
                create(f, name + "_never", dtype, shape, *rest, None)
        shutil.copy(names[0], names[1])
        with h5py.File(names[1], "r+", libver=(libver, "latest")) as f:
            paths = [n + tail for n in DATASETS for tail in ("", "_never")]
            steps = [p for p in paths for _ in range(6)]
            pick.shuffle(steps)
            for path in steps:
                step(f, case, path, rng, pick, plan, data)
    with open(os.path.join(OUT, "data.bin"), "wb") as out:
        out.write(data)
    with open(os.path.join(OUT, "plan.txt"), "w") as out:
        out.write("\n".join(plan))


def step(f, case, path, rng, pick, plan, data):
    d = f[path]
    if path.startswith("edge") and d.id.get_storage_size() == 0:
        # libhdf5 2.0.0 fails to resize these before the first write.
        d[0] = 1
        values = np.ones(d.shape[1:], d.dtype)
        selection = ";".join(["0:1:1:1"] + [f"0:1:{n}:1" for n in d.shape[1:]])
        plan.append("\t".join(["write", f"{case}_edit.h5", path, selection, str(len(data)), str(values.nbytes)]))
        data.extend(values.tobytes())
    limit = [m if m is not None else n + 40 for m, n in zip(d.maxshape, d.shape)]
    grows = [m > n for m, n in zip(limit, d.shape)]
    todo = pick.choice(["extend", "append", "write", "write"] if any(grows) else ["write"])
    file = f"{case}_edit.h5"

    def emit(kind, *fields, values):
        plan.append("\t".join([kind, file, path, *fields, str(len(data)), str(values.nbytes)]))
        data.extend(values.tobytes())

    if todo == "extend":
        shape = [pick.randint(n, min(m, n + 9)) for n, m in zip(d.shape, limit)]
        d.resize(shape)
        plan.append("\t".join(["extend", file, path, ",".join(map(str, shape))]))
        return
    if todo == "append" and grows[0]:
        rows = pick.randint(1, min(limit[0] - d.shape[0], 30))
        values = some(rng, d.dtype, rows * int(np.prod(d.shape[1:]))).reshape(rows, *d.shape[1:])
        old = d.shape[0]
        d.resize(old + rows, axis=0)
        d[old:] = values
        emit("append", values=values)
        return
    if 0 in d.shape:
        return
    selection = []
    for n in d.shape:
        start = pick.randrange(n)
        block = pick.randint(1, min(3, n - start))
        stride = block + pick.randint(0, 3)
        count = pick.randint(1, (n - start - block) // stride + 1)
        if pick.random() < 0.3:
            start, stride, count, block = 0, 1, n, 1
        selection.append((start, stride, count, block))
    counts = [s[2] * s[3] for s in selection]
    values = some(rng, d.dtype, int(np.prod(counts))).reshape(counts)
    space = d.id.get_space()
    start, stride, count, block = (tuple(s) for s in zip(*selection))
    space.select_hyperslab(start, count, stride, block)
    d.id.write(h5s.create_simple(tuple(counts)), space, values)
    emit("write", ";".join(":".join(map(str, s)) for s in selection), values=values)


def same(case, edited, wanted):
    bad = []
    assert sorted(edited) == sorted(wanted)
    assert edited.attrs["title"] == "unchanged"
    for path in wanted:
        got, want = edited[path], wanted[path]
        try:
            if got.shape != want.shape or got.maxshape != want.maxshape:
                bad.append(f"{case} {path}: shape {got.shape} for {want.shape}")
            elif path == "text":
                assert got[...].tolist() == want[...].tolist()
            elif got[...].tobytes() != want[...].tobytes():
                at = np.argwhere(np.atleast_1d(got[...] != want[...]))[:3].tolist()
                bad.append(f"{case} {path}: values differ at {at} of {got.shape}")
        except (OSError, RuntimeError) as e:
            bad.append(f"{case} {path}: {e}")
    return bad


def check():
    bad = []
    rng = np.random.default_rng(1)
    for name in sorted(os.listdir(OUT)):
        if not name.endswith("_edit.h5"):
            continue
        case = name.removesuffix("_edit.h5")
        paths = [os.path.join(OUT, f"{case}_{w}.h5") for w in ("edit", "want")]
        with h5py.File(paths[0]) as a, h5py.File(paths[1]) as b:
            bad += same(case, a, b)
        if bad:
            continue
        libver = (case.split("_")[0], "latest")
        with h5py.File(paths[0], "r+", libver=libver) as a, h5py.File(paths[1], "r+") as b:
            for path in b:
                d = b[path]
                if path in ("other", "text"):
                    continue
                shape = [
                    n + 11 if m is None else min(m, n + 2)
                    for n, m in zip(d.shape, d.maxshape)
                ]
                values = some(rng, d.dtype, int(np.prod(shape))).reshape(shape)
                for f in (a, b):
                    if d.chunks:
                        f[path].resize(shape)
                    f[path][1::2] = values[1::2]
            a["added"] = b["added"] = np.arange(1000)
        with h5py.File(paths[0]) as a, h5py.File(paths[1]) as b:
            bad += same(case + " changed by libhdf5", a, b)
    print("\n".join(bad))
    sys.exit(bool(bad))


if MODE == "make":
    make(int(sys.argv[3]), sys.argv[4])
else:
    check()
