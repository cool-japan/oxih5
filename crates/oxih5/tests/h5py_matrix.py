"""Write HDF5 files with libhdf5 and list what each object holds.

Called by h5py_matrix_tests.rs as `python3 h5py_matrix.py DIR`. DIR gets the
files, one .bin per expected value, and `manifest.txt` with tab-separated lines:

    data   FILE PATH SHAPE BIN    raw element bytes, in the file's own datatype
    text   FILE PATH BIN          strings, each as u32 length + UTF-8
    seq    FILE PATH BIN          i32 sequences, each as u32 length + values
    attrs  FILE PATH NAMES        sorted attribute names, comma separated
    attr   FILE PATH NAME BIN     raw bytes of one attribute
    links  FILE PATH NAMES        sorted member names of a group
    kinds  FILE PATH NAMES NAMES  sorted names of its datasets, and of its groups
    chunks FILE PATH LIST         offset:address:size:mask of each chunk
    refuse FILE PATH              a file that is not supported and must say so
"""

import ctypes
import os
import struct
import sys

try:
    import h5py
    import numpy as np
except ImportError:
    print("no h5py")
    sys.exit(3)

from h5py import h5d, h5f, h5p, h5s, h5t, h5z

OUT = sys.argv[1]
LIBVERS = ["earliest", "v110", "latest"]
# The parts of libhdf5 that h5py does not wrap, from the library it has loaded.
C = ctypes.CDLL(h5py.defs.__file__)


def c_call(name, *args):
    f = getattr(C, name)
    f.restype = ctypes.c_int
    f.argtypes = [ctypes.c_int64] + [ctypes.c_uint] * (len(args) - 1)
    if f(*args) < 0:
        raise RuntimeError(name)


manifest = []
counter = 0


def emit(kind, *fields, raw=None):
    global counter
    fields = list(fields)
    if raw is not None:
        name = f"{counter}.bin"
        counter += 1
        with open(os.path.join(OUT, name), "wb") as f:
            f.write(raw)
        fields.append(name)
    manifest.append("\t".join([kind, *map(str, fields)]))


def whole_numbers(t):
    """The datatype with ordinary numbers for those with unused bits."""
    c = t.get_class()
    if c == h5t.FLOAT and t.get_precision() < 8 * t.get_size():
        big = t.get_order() == h5t.ORDER_BE
        return {
            4: h5t.IEEE_F32BE if big else h5t.IEEE_F32LE,
            8: h5t.IEEE_F64BE if big else h5t.IEEE_F64LE,
        }[t.get_size()]
    if c == h5t.INTEGER and t.get_precision() < 8 * t.get_size():
        t = t.copy()
        t.set_offset(0)
        t.set_precision(8 * t.get_size())
    elif c == h5t.ARRAY:
        t = h5t.array_create(whole_numbers(t.get_super()), t.get_array_dims())
    elif c == h5t.COMPOUND:
        out = h5t.create(h5t.COMPOUND, t.get_size())
        for i in range(t.get_nmembers()):
            out.insert(t.get_member_name(i), t.get_member_offset(i), whole_numbers(t.get_member_type(i)))
        t = out
    return t


def raw_bytes(dset):
    """The elements exactly as the file's datatype lays them out, except that
    numbers with unused bits are ordinary ones."""
    ftype = dset.id.get_type()
    if "nbit" in dset.name:
        ftype = whole_numbers(ftype)
    n = int(np.prod(dset.shape)) if dset.shape is not None else 0
    buf = np.zeros(n * ftype.get_size(), dtype="u1").reshape(-1)
    if n:
        # h5py wants an array of the dataspace's extent; a void type gives one.
        view = buf.view(np.dtype(("V", ftype.get_size()))).reshape(dset.shape)
        dset.id.read(h5s.ALL, h5s.ALL, view, mtype=ftype)
    return buf.tobytes()


queue = []


def deferred(check):
    """Run a check when all files are finished, on a freshly opened file.

    Values that libhdf5 still has in its cache have not been through the file:
    a lossy filter, for instance, has not changed them yet.
    """

    def put_off(fname, obj):
        queue.append((check, fname, obj.name))

    return put_off


def run_checks():
    current = None
    for check, fname, name in queue:
        if current is None or current[0] != fname:
            if current is not None:
                current[1].close()
            current = fname, h5py.File(os.path.join(OUT, fname), "r")
        obj = current[1][name]
        emitted = len(manifest)
        check(fname, obj)
        for i in range(emitted, len(manifest)):
            fields = manifest[i].split("\t")
            fields[2] = name
            manifest[i] = "\t".join(fields)
    if current is not None:
        current[1].close()


@deferred
def data(fname, dset):
    shape = ",".join(map(str, dset.shape))
    emit("data", fname, dset.name, shape, raw=raw_bytes(dset))


@deferred
def text(fname, dset):
    out = b""
    for s in np.asarray(dset[()], dtype=object).reshape(-1):
        s = s if isinstance(s, bytes) else str(s).encode()
        out += struct.pack("<I", len(s)) + s
    emit("text", fname, dset.name, raw=out)


@deferred
def seq(fname, dset):
    out = b""
    for v in dset[()].reshape(-1):
        out += struct.pack("<I", len(v)) + np.asarray(v, "<i4").tobytes()
    emit("seq", fname, dset.name, raw=out)


@deferred
def attrs(fname, obj):
    names = sorted(obj.attrs.keys())
    emit("attrs", fname, obj.name, ",".join(names))
    for n in names:
        a = obj.attrs.get_id(n)
        if h5py.check_string_dtype(a.dtype) or h5py.check_vlen_dtype(a.dtype):
            continue
        emit("attr", fname, obj.name, n, raw=np.asarray(obj.attrs[n]).tobytes())


@deferred
def links(fname, group):
    emit("links", fname, group.name, ",".join(sorted(group.keys())))


@deferred
def kinds(fname, group):
    names = [[], []]
    for name, item in group.items():
        if isinstance(item, h5py.Dataset):
            names[0].append(name)
        elif isinstance(item, h5py.Group):
            names[1].append(name)
    emit("kinds", fname, group.name, *(",".join(sorted(n)) for n in names))


@deferred
def chunks_of(fname, dset):
    out = []

    def add(c):
        out.append(f"{'/'.join(map(str, c.chunk_offset))}:{c.byte_offset}:{c.size}:{c.filter_mask}")

    dset.id.chunk_iter(add)
    emit("chunks", fname, dset.name, ",".join(sorted(out)))


def new(name, ver, **kw):
    fname = f"{name}_{ver}.h5"
    return fname, h5py.File(os.path.join(OUT, fname), "w", libver=(ver, "latest"), **kw)


rng = np.random.default_rng(7)


def values(dtype, shape):
    dtype = np.dtype(dtype)
    n = int(np.prod(shape))
    if dtype.kind == "f":
        return (rng.normal(size=n) * 100).astype(dtype).reshape(shape)
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return rng.integers(info.min, info.max, n, dtype=dtype.newbyteorder("="), endpoint=True).astype(dtype).reshape(shape)
    raise ValueError(dtype)


def dtypes(ver):
    fname, f = new("dtypes", ver)
    with f:
        for t in "<i1 <i2 <i4 <i8 <u1 <u2 <u4 <u8 >i2 >i4 >u8 <f2 <f4 <f8 >f4 >f8".split():
            v = values(t, (5, 7))
            tag = t.replace("<", "le_").replace(">", "be_")
            data(fname, f.create_dataset(f"{tag}_contig", data=v))
            data(fname, f.create_dataset(f"{tag}_chunk", data=v, chunks=(2, 3)))
            data(fname, f.create_dataset(f"{tag}_gzip", data=v, chunks=(2, 3), compression="gzip", shuffle=True, fletcher32=True))
        data(fname, f.create_dataset("bool", data=np.arange(9) % 2 == 0))
        data(fname, f.create_dataset("complex", data=values("f8", (6,)) + 1j))
        data(fname, f.create_dataset("scalar", data=np.int32(-5)))
        data(fname, f.create_dataset("empty", shape=(0, 4), dtype="f4"))
        e = h5py.enum_dtype({"RED": 0, "GREEN": 1, "BLUE": 42}, basetype="<i2")
        data(fname, f.create_dataset("enum", data=np.array([0, 42, 1], "<i2"), dtype=e))
        data(fname, f.create_dataset("array", data=np.arange(24, dtype="<i4").reshape(4, 6).view([("a", "<i4", (2, 3))])["a"], ))
        c = np.zeros(5, dtype=np.dtype([("a", "<i2"), ("b", "<f8", (2,)), ("n", [("x", ">i4"), ("y", "S5")])], align=True))
        c["a"] = np.arange(5)
        c["b"] = values("f8", (5, 2))
        c["n"]["x"] = 7
        c["n"]["y"] = b"abc"
        data(fname, f.create_dataset("nested", data=c))
        data(fname, f.create_dataset("nested_chunk", data=c, chunks=(2,), compression="gzip"))
        data(fname, f.create_dataset("fixed_str", data=np.array([b"one", b"three", b""], "S5")))
        data(fname, f.create_dataset("opaque", data=np.array([b"\x01\x02\x03", b"\xff\x00\x01"], "V3")))
        text(fname, f.create_dataset("vstr", data=["a", "", "日本語", "x" * 5000], dtype=h5py.string_dtype()))
        text(fname, f.create_dataset("vstr_shuffle", data=[f"s{i}" for i in range(50)], dtype=h5py.string_dtype(), chunks=(7,), compression="gzip", shuffle=True))
        text(fname, f.create_dataset("vstr_hole", (20,), dtype=h5py.string_dtype(), chunks=(7,)))
        text(fname, f.create_dataset("vstr_never_written", (3,), dtype=h5py.string_dtype()))
        text(fname, f.create_dataset("vstr_chunk", data=[f"s{i}" for i in range(50)], dtype=h5py.string_dtype(), chunks=(7,), compression="gzip"))
        vl = np.empty(6, dtype=object)
        for i in range(6):
            vl[i] = np.arange(i, dtype="<i4")
        vt = h5py.vlen_dtype("<i4")
        seq(fname, f.create_dataset("vseq", data=vl, dtype=vt))
        seq(fname, f.create_dataset("vseq_chunk", data=vl, dtype=vt, chunks=(4,), compression="gzip"))
        for g in ("i4", "f8"):
            f[f"named_{g}"] = np.dtype(g)
            data(fname, f.create_dataset(f"with_named_{g}", data=values(g, (4,)), dtype=f[f"named_{g}"]))


        kinds(fname, f)


def external(ver):
    """Data and links that lead into other files."""
    raw = np.arange(100, dtype="<i4").tobytes()
    for name, content in (("raw_a.bin", b"head" + raw[:200]), ("raw_b.bin", raw[200:])):
        with open(os.path.join(OUT, name), "wb") as r:
            r.write(content)
    os.chdir(OUT)  # libhdf5 looks for raw files in the current directory
    fname, f = new("external", ver)
    with f:
        parts = [("raw_a.bin", 4, 200), ("raw_b.bin", 0, h5f.UNLIMITED)]
        data(fname, f.create_dataset("raw", (10, 10), "<i4", external=parts))
        data(fname, f.create_dataset("raw_short", (120,), "<i4", external=parts))
    other, g = new("external_target", ver)
    with g:
        g["dir/sub/x"] = np.arange(7, dtype="<i4")
        g["dir/s"] = ["one", "two"]
        g["dir/back"] = h5py.ExternalLink(fname, "/raw")
        g["dir/soft"] = h5py.SoftLink("sub")
    with h5py.File(os.path.join(OUT, fname), "a", libver=(ver, "latest")) as f:
        f["to_dir"] = h5py.ExternalLink(other, "/dir")
        f["soft_to_dir"] = h5py.SoftLink("/to_dir")
    for path, check in (
        ("to_dir/sub/x", data),
        ("soft_to_dir/soft/x", data),
        ("to_dir/back", data),
        ("soft_to_dir/s", text),
        ("to_dir", links),
    ):
        check(fname, Named(path))


class Named:
    """Something to check that is reached through another path than its own."""

    def __init__(self, name):
        self.name = name


def indexes(ver):
    """Every chunk index kind at sizes that cross its internal limits."""
    fname, f = new("indexes", ver)
    with f:
        filters = {"raw": {}, "gz": dict(compression="gzip", compression_opts=1), "shgz": dict(compression="gzip", shuffle=True)}
        for tag, kw in filters.items():
            for shape, chunks, maxshape, name in [
                ((6,), (6,), None, "single"),
                ((50, 9), (4, 5), None, "fixed"),
                ((3000,), (1,), None, "fixed_paged"),
                ((41, 60), (1, 2), None, "fixed_paged2"),
                ((700,), (3,), (None,), "ext"),
                ((5000,), (1,), (None,), "ext_paged"),
                ((9, 40), (2, 7), (30, None), "ext_2nd"),
                ((40, 9), (3, 2), (None, None), "bt2"),
                ((90, 70), (2, 2), (None, None), "bt2_deep"),
                ((3, 4, 5), (2, 2, 2), (None, 9, None), "bt2_3d"),
                ((20, 20), (3, 3), (31, 40), "max_fixed"),
            ]:
                v = values("<i4", shape)
                d = f.create_dataset(f"{name}_{tag}", data=v, chunks=chunks, maxshape=maxshape, **kw)
                data(fname, d)
                # For an extensible array whose unlimited dimension is not the
                # first, libhdf5 2.0.0 lists offsets outside the dataset.
                if name != "ext_2nd":
                    chunks_of(fname, d)
            # Chunks big enough for wider size fields.
            for name, n, maxshape in [("wide", 70000, None), ("wide_ext", 70000, (None,)), ("wide_fix", 140001, None)]:
                v = values("<f8", (n,))
                data(fname, f.create_dataset(f"{name}_{tag}", data=v, chunks=(70000,), maxshape=maxshape, **kw))
            # Holes read back as the fill value.
            for name, maxshape in [("hole_fix", None), ("hole_ext", (None, 30)), ("hole_bt2", (None, None))]:
                d = f.create_dataset(f"{name}_{tag}", (40, 30), "<i4", chunks=(4, 5), maxshape=maxshape, fillvalue=-7, **kw)
                d[8:12, 5:10] = 3
                d[37, 29] = 9
                data(fname, d)
            data(fname, f.create_dataset(f"none_{tag}", (10,), "<i4", chunks=(4,), fillvalue=5, **kw))
        data(fname, f.create_dataset("contig_never_written", (10,), "<i4", fillvalue=6))
        # Early allocation without filters: the implicit index.
        p = h5p.create(h5p.DATASET_CREATE)
        p.set_chunk((3, 4))
        p.set_alloc_time(h5d.ALLOC_TIME_EARLY)
        p.set_fill_value(np.array(4, "<i4"))
        room = h5s.create_simple((10, 11), (17, 23))
        d = h5py.Dataset(h5d.create(f.id, b"implicit_room", h5t.STD_I32LE, room, p))
        d[...] = np.arange(110).reshape(10, 11)
        d = h5py.Dataset(h5d.create(f.id, b"implicit", h5t.STD_I32LE, h5s.create_simple((10, 11)), p))
        d[2:7, 3:9] = values("<i4", (5, 6))
        data(fname, d)
        # A dataset that grew and shrank.
        d = f.create_dataset("resized", (10, 10), "<i4", chunks=(3, 3), maxshape=(None, None), fillvalue=1)
        d[...] = 8
        d.resize((4, 25))
        data(fname, d)
        # Partial edge chunks left unfiltered (a layout version 4 flag).
        p = h5p.create(h5p.DATASET_CREATE)
        p.set_chunk((4, 4))
        p.set_deflate(3)
        if ver != "earliest":
            c_call("H5Pset_chunk_opts", p.id, 2)
        d = h5py.Dataset(h5d.create(f.id, b"edge_unfiltered", h5t.STD_I32LE, h5s.create_simple((10, 11)), p))
        d[...] = values("<i4", (10, 11))
        data(fname, d)


def filters(ver):
    fname, f = new("filters", ver)

    def make(name, ftype, dcpl, v, shape=(100,)):
        p = h5p.create(h5p.DATASET_CREATE)
        p.set_chunk((32,))
        dcpl(p)
        d = h5py.Dataset(h5d.create(f.id, name.encode(), ftype, h5s.create_simple(shape), p))
        d.id.write(h5s.ALL, h5s.ALL, np.ascontiguousarray(v))
        data(fname, d)

    with f:
        for t in "<i1 <i2 <i4 <i8 <u1 <u2 <u4 <u8 >i2 >i4 >u4 >i8".split():
            tid = h5t.py_create(np.dtype(t))
            tag = t.replace("<", "le_").replace(">", "be_")
            base = {"i": -50, "u": 60}[t[1]]
            v = (base + rng.integers(0, 60, 100)).astype(t)
            for bits in (0, 7, 3):
                if bits == 3:
                    continue
                make(f"so_{tag}_{bits}", tid, lambda p: p.set_scaleoffset(h5z.SO_INT, bits), v)
            make(f"so_{tag}_const", tid, lambda p: p.set_scaleoffset(h5z.SO_INT, 0), np.full(100, base, t))
            make(f"so_{tag}_wide", tid, lambda p: p.set_scaleoffset(h5z.SO_INT, 0), values(t, (100,)))

            def filled(p, t=t, base=base):
                p.set_fill_value(np.array(base + 5, t))
                p.set_scaleoffset(h5z.SO_INT, 0)

            make(f"so_{tag}_fill", tid, filled, v)

            def with_gzip(p):
                p.set_shuffle()
                p.set_scaleoffset(h5z.SO_INT, 0)
                p.set_deflate(4)

            make(f"so_{tag}_gzip", tid, with_gzip, v)
        for t in "<f4 <f8 >f4 >f8".split():
            tid = h5t.py_create(np.dtype(t))
            tag = t.replace("<", "le_").replace(">", "be_")
            v = values(t, (100,))
            for d in (0, 2, 4):
                make(f"so_{tag}_{d}", tid, lambda p: p.set_scaleoffset(h5z.SO_FLOAT_DSCALE, d), v)
            make(f"so_{tag}_const", tid, lambda p: p.set_scaleoffset(h5z.SO_FLOAT_DSCALE, 2), np.full(100, 1.25, t))

            def ffilled(p, t=t):
                p.set_fill_value(np.array(-9.5, t))
                p.set_scaleoffset(h5z.SO_FLOAT_DSCALE, 2)

            w = v.copy()
            w[::7] = -9.5
            make(f"so_{tag}_fill", tid, ffilled, w)
        # n-bit: atomic types with a precision and an offset.
        for order, on in ((h5t.ORDER_LE, "le"), (h5t.ORDER_BE, "be")):
            for size, prec, off in ((1, 5, 1), (2, 11, 3), (4, 17, 4), (4, 32, 0), (8, 45, 10), (3, 20, 2)):
                for sign in (h5t.SGN_NONE, h5t.SGN_2):
                    tid = h5t.STD_I32LE.copy()
                    tid.set_size(size)
                    tid.set_order(order)
                    tid.set_precision(prec)
                    tid.set_offset(off)
                    tid.set_sign(sign)
                    mem = np.dtype("<i8")
                    lo, hi = (0, 1 << prec) if sign == h5t.SGN_NONE else (-(1 << (prec - 1)), 1 << (prec - 1))
                    v = rng.integers(lo, min(hi, 2**62), 100).astype(mem)
                    p = h5p.create(h5p.DATASET_CREATE)
                    p.set_chunk((32,))
                    p.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL)
                    name = f"nbit_{on}_{size}_{prec}_{off}_{sign}"
                    d = h5py.Dataset(h5d.create(f.id, name.encode(), tid, h5s.create_simple((100,)), p))
                    d.id.write(h5s.ALL, h5s.ALL, v, mtype=h5t.NATIVE_INT64)
                    data(fname, d)

        def nbit(name, tid, v):
            p = h5p.create(h5p.DATASET_CREATE)
            p.set_chunk((32,))
            p.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL)
            d = h5py.Dataset(h5d.create(f.id, name.encode(), tid, h5s.create_simple((100,)), p))
            d.id.write(h5s.ALL, h5s.ALL, v)
            data(fname, d)

        nbit("nbit_f4", h5t.IEEE_F32LE, values("<f4", (100,)))
        nbit("nbit_f8be", h5t.IEEE_F64BE, values(">f8", (100,)))
        flt = h5t.IEEE_F32LE.copy()
        flt.set_fields(26, 20, 6, 7, 13)
        flt.set_offset(7)
        flt.set_precision(20)
        flt.set_size(4)
        flt.set_ebias(31)
        nbit("nbit_f20", flt, (rng.normal(size=100)).astype("<f4"))
        small = h5t.STD_I16LE.copy()
        small.set_precision(9)
        small.set_offset(2)
        rec = h5t.create(h5t.COMPOUND, 16)
        rec.insert(b"s", 0, small)
        rec.insert(b"f", 4, h5t.IEEE_F32LE)
        rec.insert(b"b", 8, h5t.STD_I32BE)
        v = np.zeros(100, np.dtype({"names": ["s", "f", "b"], "formats": ["<i2", "<f4", ">i4"], "offsets": [0, 4, 8], "itemsize": 16}))
        v["s"] = rng.integers(-200, 200, 100)
        v["f"] = values("<f4", (100,))
        v["b"] = values("<i4", (100,))
        nbit("nbit_compound", rec, v)
        arr = h5t.create(h5t.COMPOUND, 12)
        arr.insert(b"a", 0, h5t.array_create(small, (2, 2)))
        arr.insert(b"o", 8, h5t.STD_U8LE)
        v = np.zeros(100, np.dtype({"names": ["a", "o"], "formats": [("<i2", (2, 2)), "u1"], "offsets": [0, 8], "itemsize": 12}))
        v["a"] = rng.integers(-200, 200, (100, 2, 2))
        v["o"] = rng.integers(0, 255, 100)
        nbit("nbit_compound_array", arr, v)


def attributes(ver):
    fname, f = new("attributes", ver)
    with f:
        for n in (0, 1, 8, 9, 40, 300):
            for order in (False, True):
                g = f.create_group(f"g{n}_{order}", track_order=order)
                for i in range(n):
                    g.attrs[f"attr_{i:04}"] = np.int32(i * 3)
                attrs(fname, g)
        d = f.create_dataset("big", data=np.arange(4), track_order=True)
        for i in range(12):
            d.attrs[f"long_{i}"] = np.arange(400 + i, dtype="<f8")
        if ver != "earliest":
            d.attrs["huge"] = np.arange(20000, dtype="<f8")
        attrs(fname, d)
        d = f.create_dataset("named_type", data=np.arange(4))
        f["t"] = np.dtype("<f4")
        d.attrs.create("shared", data=np.float32(1.5), dtype=f["t"])
        for i in range(10):
            d.attrs.create(f"shared{i}", data=np.float32(i), dtype=f["t"])
        attrs(fname, d)


def groups(ver):
    fname, f = new("groups", ver)
    with f:
        for n in (0, 1, 8, 9, 50, 700):
            for order in (False, True):
                g = f.create_group(f"g{n}_{order}", track_order=order)
                for i in range(n):
                    g.create_group(f"child_{i:04}")
                links(fname, g)
        g = f.create_group("long")
        for i in range(60):
            g[f"{'n' * 300}_{i}"] = h5py.SoftLink("/g1_True/child_0000")
        links(fname, g)
        if ver != "earliest":
            g = f.create_group("huge")
            for i in range(12):
                g[f"{'h' * 6000}_{i}"] = h5py.SoftLink("/g1_True")
            links(fname, g)
        links(fname, f)
    # Links in a compressed fractal heap.
    if ver != "earliest":
        fname, f = new("groups_filtered", ver)
        with f:
            for n in (9, 60, 3000):
                p = h5p.create(h5p.GROUP_CREATE)
                c_call("H5Pset_link_phase_change", p.id, 0, 0)
                c_call("H5Pset_deflate", p.id, 6)
                gid = h5py.h5g.create(f.id, f"g{n}".encode(), gcpl=p)
                g = h5py.Group(gid)
                for i in range(n):
                    g[f"soft_{i:05}"] = h5py.SoftLink("/x" * 5)
                links(fname, g)


def virtual(ver):
    if ver == "earliest":
        return
    src = f"vds_src_{ver}.h5"
    with h5py.File(os.path.join(OUT, src), "w", libver=(ver, "latest")) as s:
        s["a"] = np.arange(200, dtype="<i4").reshape(10, 20)
        s["b"] = np.arange(1000, 1200, dtype="<i4").reshape(10, 20)
        s["wide"] = np.linspace(-1e6, 1e6, 200, dtype=">f8").reshape(10, 20)
        s["short"] = np.arange(200, dtype=">i2").reshape(10, 20)
        s.create_dataset("grown", data=np.arange(200, dtype="<i4").reshape(10, 20), chunks=(3, 20), maxshape=(None, 20))
        for i in range(3):
            s[f"block_{i}"] = np.full((2, 20), i, "<i4")
        s.create_dataset("s", data=["p", "qq", "rrr"], dtype=h5py.string_dtype())
        vl = np.empty(3, dtype=object)
        for i in range(3):
            vl[i] = np.arange(i + 1, dtype="<i4")
        s.create_dataset("v", data=vl, dtype=h5py.vlen_dtype("<i4"))
    fname, f = new("virtual", ver)
    with f:

        def vds(name, layout_shape, maps, fill=-3, dtype="<i4", emit_as=data, maxshape=None):
            p = h5p.create(h5p.DATASET_CREATE)
            if fill is not None:
                p.set_fill_value(np.array(fill, dtype))
            for vspace, source, sspace in maps:
                p.set_virtual(vspace, src.encode(), source.encode(), sspace)
            tid = h5t.py_create(np.dtype(dtype) if isinstance(dtype, str) else dtype, logical=True)
            h5d.create(f.id, name.encode(), tid, h5s.create_simple(layout_shape, maxshape), p)
            pending.append((name, emit_as))

        def slab(shape, *parts, maxshape=None):
            sp = h5s.create_simple(shape, maxshape)
            for i, (start, count, stride, block) in enumerate(parts):
                sp.select_hyperslab(start, count, stride, block, op=h5s.SELECT_SET if i == 0 else h5s.SELECT_OR)
            return sp

        pending = []
        full = h5s.create_simple((10, 20))
        one = (1, 1)
        vds("gap", (12, 45), [
            (slab((12, 45), ((1, 0), one, one, (10, 20))), "a", full),
            (slab((12, 45), ((1, 22), one, one, (10, 20))), "b", full),
        ])
        vds("strided", (20, 20), [(slab((20, 20), ((0, 0), (10, 1), (2, 1), (1, 20))), "a", full)])
        vds("blocks", (10, 26), [(slab((10, 26), ((0, 1), (1, 5), (1, 5), (10, 4))), "a", full)])
        irregular = [((0, 0), one, one, (2, 3)), ((5, 7), one, one, (3, 4))]
        vds("irregular", (10, 20), [(slab((10, 20), *irregular), "a", slab((10, 20), *irregular))])
        vds("irregular_to_line", (18,), [(h5s.create_simple((18,)), "b", slab((10, 20), *irregular))])
        vds("missing_source", (4,), [(h5s.create_simple((4,)), "nothing", h5s.create_simple((4,)))])
        un = h5s.create_simple((10, 20), (h5s.UNLIMITED, 20))
        un.select_hyperslab((0, 0), (h5s.UNLIMITED, 1), (1, 1), (1, 20))
        vds("unlimited", (10, 20), [(un, "a", un)], maxshape=(h5s.UNLIMITED, 20))
        vds("unlimited_grown", (10, 20), [(un, "grown", un)], maxshape=(h5s.UNLIMITED, 20))
        every = h5s.create_simple((10, 20), (h5s.UNLIMITED, 20))
        every.select_hyperslab((1, 0), (h5s.UNLIMITED, 1), (5, 1), (3, 20))
        vds("unlimited_blocks", (10, 20), [(every, "grown", un)], maxshape=(h5s.UNLIMITED, 20))
        numbered = h5s.create_simple((10, 20), (h5s.UNLIMITED, 20))
        numbered.select_hyperslab((0, 0), (h5s.UNLIMITED, 1), (3, 1), (2, 20))
        vds("numbered", (10, 20), [(numbered, "block_%b", h5s.create_simple((2, 20)))], maxshape=(h5s.UNLIMITED, 20))
        for name, source, t in (("from_f8", "wide", "<i2"), ("from_i2", "short", "<f4"), ("to_u1", "short", "u1")):
            vds(name, (10, 20), [(full, source, full)], fill=0, dtype=t)
        line = h5s.create_simple((3,))
        vds("strings", (5,), [(slab((5,), ((1,), (1,), (1,), (3,))), "s", line)], fill=None, dtype=h5py.string_dtype(), emit_as=text)
        vds("sequences", (3,), [(line, "v", line)], fill=None, dtype=h5py.vlen_dtype("<i4"), emit_as=seq)
    with h5py.File(os.path.join(OUT, fname), "r") as f:
        for name, emit_as in pending:
            emit_as(fname, f[name])
    # Sources that grew after the virtual dataset was made.
    with h5py.File(os.path.join(OUT, src), "a", libver=(ver, "latest")) as s:
        s["grown"].resize((17, 20))
        s["grown"][10:] = 5


def addresses(ver):
    """Files whose addresses are not the usual eight bytes from byte zero."""
    fname, f = new("userblock", ver, userblock_size=1024)
    with f:
        data(fname, f.create_dataset("g/x", data=np.arange(10, dtype="<i4")))
        data(fname, f.create_dataset("g/c", data=np.arange(100, dtype="<i4"), chunks=(7,), compression="gzip", maxshape=(None,)))
        text(fname, f.create_dataset("s", data=["a", "bc"], dtype=h5py.string_dtype()))
        for i in range(12):
            f["g"].attrs[f"a{i}"] = np.int32(i)
        attrs(fname, f["g"])
    for so, sl in ((4, 4), (8, 4), (4, 8)):
        fcpl = h5p.create(h5p.FILE_CREATE)
        fcpl.set_sizes(so, sl)
        fapl = h5p.create(h5p.FILE_ACCESS)
        vers = {"earliest": h5f.LIBVER_EARLIEST, "v110": h5f.LIBVER_V110, "latest": h5f.LIBVER_LATEST}
        fapl.set_libver_bounds(vers[ver], h5f.LIBVER_LATEST)
        fname = f"sizes{so}{sl}_{ver}.h5"
        fid = h5f.create(os.path.join(OUT, fname).encode(), h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
        with h5py.File(fid) as f:
            f["g/x"] = np.arange(10, dtype="<i4")
        emit("refuse", fname, "/")


failed = 0
for case in (dtypes, indexes, filters, attributes, groups, virtual, external, addresses):
    for v in LIBVERS:
        try:
            case(v)
        except Exception as e:
            failed += 1
            import traceback

            traceback.print_exc()
            print(f"generator {case.__name__} {v}: {e}")
run_checks()
with open(os.path.join(OUT, "manifest.txt"), "w") as f:
    f.write("\n".join(manifest) + "\n")
print(f"h5py {h5py.version.version} hdf5 {h5py.version.hdf5_version}: {len(manifest)} checks, {failed} generators failed")
sys.exit(1 if failed else 0)
