"""Rare files: `make` writes them, `check` looks at them after changes.

usage: h5py_corners.py make|check directory
"""

import sys

import h5py
import numpy as np
from h5py import h5a, h5d, h5p, h5s, h5t, h5z

FLOATS = [1.5, -2.0, 3.0, 0.25, 0.0, -1e6, float("inf")]


def float_types():
    bias = h5t.IEEE_F32LE.copy()
    bias.set_ebias(100)
    yield "bias", bias
    fields = h5t.IEEE_F32LE.copy()
    fields.set_fields(31, 22, 9, 0, 22)
    fields.set_ebias(255)
    yield "fields", fields
    # The example of the n-bit filter in the documentation of HDF5.
    short = h5t.IEEE_F32BE.copy()
    short.set_fields(26, 20, 6, 7, 13)
    short.set_offset(7)
    short.set_precision(20)
    short.set_size(4)
    short.set_ebias(31)
    yield "short", short
    yield "ordinary", h5t.IEEE_F64BE


def part(size, count):
    space = h5s.create_simple((size,))
    space.select_hyperslab((0,), (count,))
    return space


def integers(f):
    """Integers of reduced precision inside other types, and in many bytes."""
    small = h5t.STD_I16LE.copy()
    small.set_precision(11)
    small.set_offset(3)
    lists = h5d.create(f.id, b"lists", h5t.vlen_create(small), h5s.create_simple((2,)))
    kind = h5py.vlen_dtype("i2")
    h5py.Dataset(lists)[...] = np.array([np.array([-5, 3], "i2"), np.array([100], "i2")], dtype=kind)
    names = [(b"x", -5), (b"y", 3)]
    stored, memory = h5t.enum_create(small), h5t.enum_create(h5t.NATIVE_INT16)
    for name, v in names:
        stored.enum_insert(name, np.array(v, "<i2"))
        memory.enum_insert(name, np.array(v, "<i2"))
    x = h5d.create(f.id, b"enum", stored, h5s.create_simple((3,)))
    x.write(h5s.ALL, h5s.ALL, np.array([-5, 3, 3], "<i2"), memory)
    large = h5t.STD_I64LE.copy()
    large.set_size(24)
    large.set_precision(100)
    large.set_offset(8)
    x = h5d.create(f.id, b"large", large, h5s.create_simple((2,)))
    x.write(h5s.ALL, h5s.ALL, np.array([-5, 1 << 40], "<i8"))
    x = f.create_dataset("other", data=[1])
    a = h5a.create(x.id, b"large", large, h5s.create(h5s.SCALAR))
    a.write(np.array(-5, "<i8"))
    a = h5a.create(x.id, b"lists", h5t.vlen_create(small), h5s.create(h5s.SCALAR))
    twenty = h5t.STD_I32LE.copy()
    twenty.set_precision(20)
    plist = h5p.create(h5p.DATASET_CREATE)
    plist.set_chunk((256,))
    plist.set_filter(h5z.FILTER_NBIT, 0, ())
    plist.set_scaleoffset(h5z.SO_INT, 0)
    x = h5d.create(f.id, b"packed", twenty, h5s.create_simple((256,)), plist)
    x.write(h5s.ALL, h5s.ALL, (np.arange(256, dtype="<i4") * 7919) % (1 << 20) - (1 << 19))


def make(d):
    with h5py.File(d + "/huge.h5", "w", libver="latest") as f:
        shape = dict(shape=(10, 10), maxshape=(1 << 18, 1 << 18), chunks=(1, 1))
        f.create_dataset("plain", dtype="<i4", **shape)
        f.create_dataset("gzip", dtype="<i4", compression="gzip", **shape)
    for libver in ["earliest", "latest"]:
        with h5py.File(f"{d}/emptied_{libver}.h5", "w", libver=libver) as f:
            x = f.create_dataset("x", (8,), maxshape=(None,), chunks=(4,), dtype="<i4")
            x[...] = 1
            x.resize((0,))
            f["type"] = np.dtype([("a", "<i4")])
    with h5py.File(d + "/floats.h5", "w") as f:
        values = np.array(FLOATS, "<f4")
        for name, t in float_types():
            space = h5s.create_simple((len(values),))
            x = h5d.create(f.id, name.encode(), t, space)
            x.write(h5s.ALL, h5s.ALL, values)
        record = h5t.create(h5t.COMPOUND, 12)
        record.insert(b"n", 0, h5t.STD_I32LE)
        record.insert(b"x", 4, dict(float_types())["short"])
        x = h5d.create(f.id, b"record", record, h5s.create_simple((len(values),)))
        rows = np.zeros(len(values), dtype={"names": ["n", "x"], "formats": ["<i4", "<f4"], "offsets": [0, 4], "itemsize": 12})
        rows["n"], rows["x"] = np.arange(len(values)), values
        x.write(h5s.ALL, h5s.ALL, rows)
        # Half precision has the size, but not the range.
        t = h5t.IEEE_F16LE.copy()
        t.set_fields(15, 7, 8, 0, 7)
        t.set_ebias(127)
        for name, v in [("brain", [1.5, -2.0]), ("brain_large", [1e10, 1.0])]:
            x = h5d.create(f.id, name.encode(), t, h5s.create_simple((2,)))
            x.write(h5s.ALL, h5s.ALL, np.array(v, "<f4"))
        # One such number must not make anything else unreadable.
        x = f.create_dataset("around", data=np.arange(3, dtype="<i4"))
        x.attrs["good"] = np.int32(5)
        a = h5a.create(x.id, b"odd", t, h5s.create(h5s.SCALAR))
        a.write(np.array(1e10, "<f4"))
        plist = h5p.create(h5p.DATASET_CREATE)
        plist.set_chunk((2,))
        plist.set_fill_value(np.array(1e10, "<f4"))
        x = h5d.create(f.id, b"filled", t, h5s.create_simple((4,)), plist)
        x.write(h5s.create_simple((2,)), part(4, 2), np.array([1.5, 2.5], "<f4"))
    with h5py.File(d + "/integers.h5", "w") as f:
        integers(f)
    for name, n in [("100%.h5", 6), ("part0.h5", 4), ("part1.h5", 4)]:
        with h5py.File(f"{d}/{name}", "w") as f:
            f["x"] = np.arange(n, dtype="<i4") + n


def check(d):
    with h5py.File(d + "/huge.h5", "r+") as f:
        for name in ["plain", "gzip"]:
            x = f[name]
            assert x[3, 4] == 7 and x[9, 0] == 8 and x[:].sum() == 15, name
            x[9, 9] = 5
            assert x[:].sum() == 20, name
    for libver in ["earliest", "latest"]:
        with h5py.File(f"{d}/emptied_{libver}.h5", "r+") as f:
            assert f["x"][...].tolist() == list(range(9)), f["x"][...]
            f["x"].resize((12,))
            f["x"][9:] = 9
            assert f["x"][...].tolist() == list(range(9)) + [9] * 3
            assert f["same"] == f["type"] and f[f.attrs["to"]] == f["type"]
    with h5py.File(d + "/floats.h5", "r") as f:
        for name in ["bias", "fields", "short", "ordinary"]:
            out = np.zeros(len(FLOATS), "<f8")
            f[name].id.read(h5s.ALL, h5s.ALL, out)
            assert out.tolist() == [-0.5] + FLOATS[1:], (name, out)
    with h5py.File(d + "/written.h5", "r") as f:
        assert f["percent"][...].tolist() == [6, 7, 8, 9, 10, 11]
        assert f["parts"].maxshape == (None,)
        assert f["parts"][...].tolist() == [4, 5, 6, 7] * 2, f["parts"][...]
        assert f["wide"].ndim == 32
        for name in f["names"]:
            assert f["names"][name][()] == len(name), name
        assert sorted(f["names"]) == sorted(["ascii", "名前", "é" * 200])


dict(make=make, check=check)[sys.argv[1]](sys.argv[2])
