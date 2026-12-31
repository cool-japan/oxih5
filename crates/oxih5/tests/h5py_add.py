"""Files to which h5py_add_tests.rs adds links, attributes and objects.

    h5py_add.py make  DIR LIBVER
    h5py_add.py check DIR LIBVER ROUNDS

`check` compares everything by value, then lets libhdf5 delete from and add to
what this library made.
"""

import ctypes
import sys

import h5py
import numpy as np
from h5py import h5f, h5o, h5p

# Functions that h5py does not have.
C = ctypes.CDLL(h5py.defs.__file__)
C.H5Pset_sym_k.argtypes = [ctypes.c_int64, ctypes.c_uint, ctypes.c_uint]
C.H5Pset_istore_k.argtypes = [ctypes.c_int64, ctypes.c_uint]

COUNTS = (0, 1, 7, 8, 9, 31, 300)
KINDS = [(n, track) for n in COUNTS for track in (0, 1)]

mode, path, libver = sys.argv[1:4]
# Attributes that a header of version 1 has room for.
limit = 31 if libver == "earliest" else 300


def make():
    for user_block in (0, 512):
        plist = h5p.create(h5p.FILE_CREATE)
        plist.set_userblock(user_block)
        if user_block:
            # Other sizes of nodes in symbol tables and chunk indices.
            assert C.H5Pset_sym_k(plist.id, 3, 2) >= 0
            assert C.H5Pset_istore_k(plist.id, 2) >= 0
        access = h5p.create(h5p.FILE_ACCESS)
        low = dict(
            earliest=h5f.LIBVER_EARLIEST,
            v108=h5f.LIBVER_V18,
            v110=h5f.LIBVER_V110,
            latest=h5f.LIBVER_LATEST,
        )[libver]
        access.set_libver_bounds(low, h5f.LIBVER_LATEST)
        name = f"{path}/{libver}_{user_block}.h5"
        with h5py.File(h5f.create(name.encode(), h5f.ACC_TRUNC, plist, access)) as f:
            f["target"] = np.arange(5)
            f["grid"] = np.arange(12).reshape(3, 4)
            f["text"] = ["one", "two"]
            f.attrs["title"] = "old"
            f["to_g8"] = h5py.SoftLink("/g8_0")
            for n, track in KINDS:
                g = f.create_group(f"g{n}_{track}", track_order=bool(track))
                for i in range(n):
                    g[f"old{i}"] = h5py.SoftLink("/target")
                if n:
                    g.attrs["note"] = n
                d = f.create_dataset(f"d{n}_{track}", data=[1, 2], track_order=bool(track))
                for i in range(min(n, limit)):
                    d.attrs[f"old{i}"] = np.arange(i % 13)


def check(rounds):
    for user_block in (0, 512):
        with h5py.File(f"{path}/{libver}_{user_block}.h5", "r+") as f:
            check_file(f, rounds)
        with h5py.File(f"{path}/{libver}_{user_block}.h5", "r") as f:
            for n, track in KINDS:
                assert all(f"h{i}" in f[f"g{n}_{track}"] for i in range(100))
                assert len([v for v in f[f"d{n}_{track}"].attrs.values()]) > 0


def check_file(f, rounds):
    new = [f"new{r}_{i}" for r in range(rounds) for i in range(1 + r * 9)]
    hard = 0
    for n, track in KINDS:
        at = (n, track)
        g = f[f"g{n}_{track}"]
        want = [f"old{i}" for i in range(n)] + new
        if at == (8, 0):
            want += [f"through{r}" for r in range(rounds)]
        assert sorted(g) == sorted(want), (at, len(g), len(want))
        if track:
            assert list(g) == want, at
        for name in want:
            assert name in g, (at, name)
        for name in new:
            i = int(name.split("_")[1])
            link = g.get(name, getlink=True)
            if i % 4 == 0:
                hard += 1
                assert g[name] == f["target"]
            elif i % 4 == 1:
                assert link.path == "/target"
            elif i % 4 == 2:
                assert g[name][...].tolist() == [n, i], (at, name)
            elif n == 9:
                assert link.path == "/nowhere"
            else:
                assert (link.filename, link.path) == ("other.h5", "/x" * (1 + i))
        assert g.attrs["round"] == rounds - 1

        d = f[f"d{n}_{track}"]
        values = {f"old{i}": list(range(i % 13)) for i in range(min(n, limit))}
        for r in range(rounds):
            for i in range(1 + r * 9):
                values[f"new{r}_{i}"] = [r, i] + [7] * (i * 10)
            values["old3"] = [r]
        assert {k: v.tolist() for k, v in d.attrs.items()} == values, at
        if track:
            assert list(d.attrs) == list(values), at
        assert d[...].tolist() == [1, 2]

    assert h5o.get_info(f["target"].id).rc == 1 + hard + rounds
    assert f["target"][...].tolist() == [0, 1, 2, 3, 4]
    assert f["text"].asstr()[...].tolist() == ["one", "two"]
    assert np.bytes_(f.attrs["title"]) == f"round {rounds - 1}".encode()
    for r in range(rounds):
        run = f[f"run{r}"]
        assert run["deep/alias"] == f["target"]
        assert run["again"] == run["texts"]
        assert h5o.get_info(run["texts"].id).rc == 2
        texts = [f"text {i} " + "y" * (i % 50) for i in range(300)]
        assert run["texts"].asstr()[...].tolist() == texts
        assert run["texts"].chunks == (64,) and run["texts"].compression == "gzip"
        refs = run["refs"][...]
        assert f[refs[0]] == f["grid"] and f[refs[1]] == run["texts"] and f[refs[2]] == f
        region = run["regions"][0]
        assert f[region] == f["grid"] and f["grid"][region].tolist() == [[5, 6], [9, 10]]
        assert f[run.attrs["about"]] == f["grid"]
        assert run["deep"].attrs["n"] == r

    # libhdf5 goes on from there.
    for n, track in KINDS:
        g, d = f[f"g{n}_{track}"], f[f"d{n}_{track}"]
        names = list(g)
        for name in names[::2]:
            del g[name]
        for i in range(100):
            g[f"h{i}"] = h5py.SoftLink("/target")
        assert set(g) == set(names[1::2]) | {f"h{i}" for i in range(100)}
        names = list(d.attrs)
        for name in names[::2]:
            del d.attrs[name]
        for i in range(60 if libver != "earliest" else 5):
            d.attrs[f"h{i}"] = np.arange(i)
        for name in names[1::2]:
            d.attrs[name]
    for r in range(rounds):
        run = f[f"run{r}"]
        run["texts"].resize((400,))
        run["texts"][350] = "later"
        assert run["texts"].asstr()[349] == "" and run["texts"].asstr()[350] == "later"
        del run["texts"]
        assert run["again"].asstr()[350] == "later"
        del f[f"run{r}"]
    f["target"][0] = 9


if mode == "make":
    make()
else:
    check(int(sys.argv[4]))
