"""Check, and then edit, a file with dense links or attributes through libhdf5.

usage: dense_storage.py links|attrs FILE OBJECT MANIFEST tracked|untracked [edit]

The manifest has a line for every link (name, kind, target, second target) or
attribute (name, value as hex) in creation order. With "edit" the object gets
1000 more, loses half, is copied, and is emptied. The state after each step is
kept as FILE.<step> with its own manifest, for the other reader to compare.
"""

import random
import shutil
import signal
import sys

import h5py
import numpy as np

signal.alarm(300)

kind, path, obj, manifest, tracked, *rest = sys.argv[1:]
tracked = tracked == "tracked"


def links_of(group):
    out = {}
    for name in group:
        # `get` looks the name up in the index, unlike the listing.
        link = group.get(name, getlink=True)
        if isinstance(link, h5py.SoftLink):
            out[name] = ("soft", link.path, "")
        elif isinstance(link, h5py.ExternalLink):
            out[name] = ("external", link.filename, link.path)
        else:
            out[name] = ("hard", str(group[name][()]), "")
    return out


def attrs_of(item):
    out = {}
    for name in item.attrs:
        attr = h5py.h5a.open(item.id, name.encode())
        value = np.zeros(attr.shape, attr.dtype)
        attr.read(value)
        out[name] = (value.tobytes().hex(),)
    return out


def tracks_order(item):
    plist = item.id.get_create_plist()
    if kind == "links":
        return bool(plist.get_link_creation_order() & h5py.h5p.CRT_ORDER_TRACKED)
    return bool(plist.get_attr_creation_order() & h5py.h5p.CRT_ORDER_TRACKED)


state_of = links_of if kind == "links" else attrs_of


def check(item, want, step):
    got = state_of(item)
    missing = [n[:40] for n in want if n not in got]
    assert not missing, (step, "missing", len(missing), missing[:5])
    assert len(got) == len(want), (step, len(got), len(want))
    for name, value in want.items():
        assert got[name] == value, (step, name[:40], got[name], value)
        assert name in (item if kind == "links" else item.attrs), (step, name[:40])
    count = len(item) if kind == "links" else len(item.attrs)
    assert count == len(want), (step, count)
    if tracked:
        assert list(got) == list(want), (step, "creation order")
    absent = "no such name"
    assert absent not in (item if kind == "links" else item.attrs)


def add_large(item, want, prefix):
    """Add messages that need larger blocks, and huge objects.

    The object must have dense storage already: without a creation order
    libhdf5 does not start it for an attribute over 64 KiB.
    """
    for i, size in enumerate((3000, 5000, 3900, 20000, 65000, 70000, 100, 200000)):
        name = f"{prefix}{i}"
        if kind == "links":
            name += "n" * size
            item[name] = h5py.SoftLink("/large")
            want[name] = ("soft", "/large", "")
        else:
            value = np.arange(size, dtype="<u4").astype("<u1")
            item.attrs[name] = value
            want[name] = (value.tobytes().hex(),)


def save(want, step):
    shutil.copyfile(path, f"{path}.{step}")
    with open(f"{path}.{step}.manifest", "w", encoding="utf-8") as out:
        for name, value in want.items():
            out.write("\t".join((name, *value)) + "\n")


with open(manifest, encoding="utf-8") as lines:
    want = {}
    for line in lines:
        name, *value = line.rstrip("\n").split("\t")
        want[name] = tuple(value)

with h5py.File(path, "r") as f:
    assert tracks_order(f[obj]) == tracked, "tracked"
    check(f[obj], want, "as written")

if rest == ["edit"]:
    with h5py.File(path, "r+") as f:
        item = f[obj]
        for i in range(1000):
            name = f"new{i:04d}" + "y" * (i % 7 * 9)
            if kind == "links":
                item[name] = h5py.SoftLink(f"/target{i}")
                want[name] = ("soft", f"/target{i}", "")
            else:
                value = np.arange(i % 11 + 1, dtype="<i8") + i
                item.attrs[name] = value
                want[name] = (value.tobytes().hex(),)
            if i == 500:
                add_large(item, want, "large")
        check(item, want, "after inserting")
    save(want, "inserted")
    with h5py.File(path, "r+") as f:
        item = f[obj]
        check(item, want, "inserted and reopened")
        chosen = random.Random(1).sample(list(want), len(want) // 2)
        for name in chosen:
            del (item if kind == "links" else item.attrs)[name]
            del want[name]
        check(item, want, "after deleting half")
    save(want, "halved")
    with h5py.File(path, "r+") as f:
        item = f[obj]
        check(item, want, "halved and reopened")
        if obj != "/":
            # libhdf5 copies the creation properties with the object.
            f.copy(item, "/copy of it", expand_soft=False, expand_external=False)
            check(f["copy of it"], want, "copy")
        # Fill the space that the deletion left.
        for i in range(500):
            name = f"again{i:04d}"
            if kind == "links":
                item[name] = h5py.SoftLink("/x" * (i % 40 + 1))
                want[name] = ("soft", "/x" * (i % 40 + 1), "")
            else:
                item.attrs[name] = np.int64(i)
                want[name] = (np.int64(i).tobytes().hex(),)
        add_large(item, want, "again large")
        check(item, want, "refilled")
    save(want, "refilled")
    with h5py.File(path, "r+") as f:
        item = f[obj]
        check(item, want, "refilled and reopened")
        # Below six libhdf5 moves the rest into the header and frees the heap.
        for name in random.Random(2).sample(list(want), len(want) - 3):
            del (item if kind == "links" else item.attrs)[name]
            del want[name]
        check(item, want, "after deleting all but three")
    save(want, "few")
    with h5py.File(path, "r+") as f:
        item = f[obj]
        check(item, want, "few and reopened")
        for name in list(want):
            del (item if kind == "links" else item.attrs)[name]
        check(item, {}, "emptied")
    with h5py.File(path, "r") as f:
        check(f[obj], {}, "emptied and reopened")
        if obj != "/":
            assert len(state_of(f["copy of it"])) > 0
print("ok")
