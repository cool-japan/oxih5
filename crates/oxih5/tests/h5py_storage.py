"""Checks what h5py_storage_tests.rs wrote: `h5py_storage.py WHAT FILE`."""

import sys

import h5py
import numpy as np

TEXTS = [("" if i % 7 == 0 else f"text {i} " + "é" * (i % 40)) for i in range(35)]


def chunks(f):
    names = [n for n in f if n not in ("grid", "big_texts", "lists")]
    assert len(names) == 5 * 6, len(names)
    for name in names:
        kind, filters = name.split("-")
        d = f[name]
        assert d.shape == (7, 5) and d.maxshape == (None, 9), name
        assert d.chunks == (3, 4), name
        want = {
            "none": (None, False, False),
            "gzip": ("gzip", False, False),
            "shuffle": ("gzip", True, False),
            "sum": (None, False, True),
            "all": ("gzip", True, True),
            "nbit": ("unknown", False, False),
        }[filters]
        got = (d.compression, d.shuffle, d.fletcher32)
        assert got == want, (name, got)
        check_values(f, d, kind, 7)
        # The new rows are empty until something is written.
        d.resize((12, 6))
        check_values(f, d, kind, 7)
        empty = d[11, 5]
        if kind == "texts":
            assert empty == b"", name
            d[11, 5] = "new"
            assert d[11, 5] == b"new", name
        elif kind == "sequences":
            assert len(empty) == 0, name
            d[11, 5] = [1, 2, 3]
            assert d[11, 5].tolist() == [1, 2, 3], name
        elif kind == "objects":
            assert not empty, name
            d[11, 5] = f["grid"].ref
            assert f[d[11, 5]] == f["grid"], name
        elif kind == "regions":
            assert not empty, name
        else:
            assert empty["text"] == b"" and len(empty["numbers"]) == 0, name
        # And old chunks can be written again.
        d[0, 0] = d[1, 1]
        check_values(f, d, kind, 7, but=0)
    lists = f["lists"]
    lists.resize((11,))
    assert [v.tolist() for v in lists[...]] == [list(range(i)) for i in range(10)] + [[]]
    big = f["big_texts"]
    assert big.shape == (3000,) and big.chunks == (1000,)
    assert big.asstr()[...].tolist() == [f"{i}" * 30 for i in range(3000)]


def check_values(f, d, kind, rows, but=None):
    for i in range(rows * 5):
        if i == but:
            continue
        value = d[i // 5, i % 5]
        if kind == "texts":
            assert value.decode() == TEXTS[i], (d.name, i, value)
        elif kind == "sequences":
            assert value.tolist() == list(range(i % 4)), (d.name, i, value)
        elif kind == "objects":
            assert f[value] == (f["grid"] if i % 2 else f), (d.name, i)
        elif kind == "regions":
            assert f["grid"][value].tolist() == [[i % 3 * 4 + 1, i % 3 * 4 + 2]], (d.name, i)
        else:
            assert value["text"].decode() == TEXTS[i], (d.name, i)
            assert value["numbers"].tolist() == [i] * (i % 3), (d.name, i)
            assert value["id"] == i, (d.name, i)


def virtual(f):
    a, b = f["a"][...], f["b"][...]
    assert all(f[n].is_virtual for n in f if n not in ("a", "b", "text"))
    assert f["stack"][...].tolist() == [a.tolist(), b.tolist()]
    assert f["stack"].dtype == "<f8"
    assert len(f["stack"].virtual_sources()) == 2
    want = np.full((6, 8), -1)
    want[::2, 1:5] = a[:3, :4]
    want[1, :] = b[2:4, :4].ravel()
    assert f["grid"][...].tolist() == want.tolist()
    want = np.full((6, 8), -1)
    want[0:2, 0:2] = a[0, :4].reshape(2, 2)
    want[3, 5:8] = a[1:4, 0]
    # Blocks are paired in the order of their elements.
    assert f["blocks"][...].tolist() == want.tolist(), f["blocks"][...]
    assert f["endless"].maxshape == (None, 5) and f["endless"].shape == (4, 5)
    assert f["endless"][...].tolist() == a.tolist()
    assert f["other"][...].tolist() == [0, 10, 20, 9, 9, 9, 9]
    assert f["numbered"].shape == (6, 3), f["numbered"].shape
    assert f["numbered"][...].tolist() == [[i * 10 + j for j in range(3)] for i in range(2) for _ in range(3)]
    assert f["texts"].asstr()[...].tolist() == ["x", "yy", ""] * 2
    assert f["empty"][...].tolist() == [0, 0]
    assert len(f["many"].virtual_sources()) == 3000
    assert f["many"][...].tolist() == [a.ravel()[i % 20] for i in range(3000)]
    # libhdf5 changes what the virtual dataset shows.
    f["a"][0, 0] = 77
    assert f["stack"][0, 0, 0] == 77


with h5py.File(sys.argv[2], "r+") as f:
    dict(chunks=chunks, virtual=virtual)[sys.argv[1]](f)
