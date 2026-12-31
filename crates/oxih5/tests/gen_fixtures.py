"""
Generate HDF5 fixture files for OxiH5 integration tests.

Requires: pip install h5py numpy

Usage:
    python3 crates/oxih5/tests/gen_fixtures.py

Writes files into crates/oxih5/tests/fixtures. A comment before each section
says what its files hold. Fixtures without a section here were made by hand or
by earlier versions of this script.

Running it changes files that are already committed, because libhdf5 stores
times and picks addresses anew; commit only those that were meant to change.

libver='earliest' makes h5py write symbol tables and version-1 object headers,
'latest' the newer forms.
"""

import os
import sys

try:
    import h5py
    import numpy as np
except ImportError:
    print("ERROR: h5py and numpy are required.  Install with: pip install h5py numpy")
    sys.exit(1)

fixtures_dir = os.path.join(os.path.dirname(__file__), "fixtures")
os.makedirs(fixtures_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# Fixture 1: nested_groups.h5
# Structure: /sensors/imu/accel (float32 [3]), /sensors/gps/coords (float64 [2])
# ---------------------------------------------------------------------------
nested_path = os.path.join(fixtures_dir, "nested_groups.h5")
with h5py.File(nested_path, "w", libver="earliest") as f:
    sensors = f.create_group("sensors")
    imu = sensors.create_group("imu")
    imu.create_dataset("accel", data=np.array([1.0, 2.0, 3.0], dtype="float32"))
    gps = sensors.create_group("gps")
    gps.create_dataset("coords", data=np.array([48.123, 11.456], dtype="float64"))
print(f"Generated {nested_path}")

# ---------------------------------------------------------------------------
# Fixture 2: with_attrs.h5
# /temperature (float32 [3]) with 'units' and 'scale_factor' attributes
# /metadata (group) with 'version' attribute
# ---------------------------------------------------------------------------
attrs_path = os.path.join(fixtures_dir, "with_attrs.h5")
with h5py.File(attrs_path, "w", libver="earliest") as f:
    ds = f.create_dataset("temperature", data=np.array([20.0, 21.0, 22.0], dtype="float32"))
    ds.attrs["units"] = "Celsius"
    ds.attrs["scale_factor"] = np.float32(1.0)
    g = f.create_group("metadata")
    g.attrs["version"] = np.int32(1)
print(f"Generated {attrs_path}")

# ---------------------------------------------------------------------------
# Fixture 3: Virtual Dataset (VDS) fixtures — require libver='latest' so h5py
# emits the version-4 "virtual" data-layout message + global-heap mapping.
#   vds_source.h5 : source datasets referenced by the virtual datasets
#   vds_simple.h5 : /virt  (float64 [6])  full "all" mapping of source/source
#   vds_concat.h5 : /cat   (int32   [8])  srcA -> [0:4], srcB -> [4:8]
# ---------------------------------------------------------------------------
source_path = os.path.join(fixtures_dir, "vds_source.h5")
with h5py.File(source_path, "w", libver="latest") as f:
    f.create_dataset("source", data=np.arange(1, 7, dtype="float64"))
    f.create_dataset("srcA", data=np.array([10, 11, 12, 13], dtype="int32"))
    f.create_dataset("srcB", data=np.array([20, 21, 22, 23], dtype="int32"))
print(f"Generated {source_path}")

simple_layout = h5py.VirtualLayout(shape=(6,), dtype="float64")
simple_layout[:] = h5py.VirtualSource("vds_source.h5", "source", shape=(6,))
vds_simple_path = os.path.join(fixtures_dir, "vds_simple.h5")
with h5py.File(vds_simple_path, "w", libver="latest") as f:
    f.create_virtual_dataset("virt", simple_layout, fillvalue=0.0)
print(f"Generated {vds_simple_path}")

concat_layout = h5py.VirtualLayout(shape=(8,), dtype="int32")
concat_layout[0:4] = h5py.VirtualSource("vds_source.h5", "srcA", shape=(4,))
concat_layout[4:8] = h5py.VirtualSource("vds_source.h5", "srcB", shape=(4,))
vds_concat_path = os.path.join(fixtures_dir, "vds_concat.h5")
with h5py.File(vds_concat_path, "w", libver="latest") as f:
    f.create_virtual_dataset("cat", concat_layout, fillvalue=-1)
print(f"Generated {vds_concat_path}")

# ---------------------------------------------------------------------------
# Fixture 4: vlen_str_chunked.h5 — chunked variable-length UTF-8 string dataset.
# chunks=(3,) over 10 elements so several elements straddle chunk boundaries.
# ---------------------------------------------------------------------------
vlen_chunked_path = os.path.join(fixtures_dir, "vlen_str_chunked.h5")
vlen_dt = h5py.string_dtype(encoding="utf-8")
with h5py.File(vlen_chunked_path, "w", libver="earliest") as f:
    ds = f.create_dataset("words", (10,), dtype=vlen_dt, chunks=(3,))
    ds[...] = [f"item-{i:02d}-value" for i in range(10)]
print(f"Generated {vlen_chunked_path}")

# ---------------------------------------------------------------------------
# Fixture 5: soft link that points through to an external link.
#   soft_ext_target.h5 : /payload (int32 [4])
#   soft_ext_main.h5   : /ext  = ExternalLink(soft_ext_target.h5, /payload)
#                        /soft = SoftLink(/ext)
# ---------------------------------------------------------------------------
soft_target_path = os.path.join(fixtures_dir, "soft_ext_target.h5")
with h5py.File(soft_target_path, "w", libver="latest") as f:
    f.create_dataset("payload", data=np.array([7, 8, 9, 10], dtype="int32"))
print(f"Generated {soft_target_path}")

soft_main_path = os.path.join(fixtures_dir, "soft_ext_main.h5")
with h5py.File(soft_main_path, "w", libver="latest") as f:
    f["ext"] = h5py.ExternalLink("soft_ext_target.h5", "/payload")
    f["soft"] = h5py.SoftLink("/ext")
print(f"Generated {soft_main_path}")

# ---------------------------------------------------------------------------
# Fixture 6: soft_links_old.h5 — soft links inside *old-style* (symbol-table)
# groups.  Written with h5py's DEFAULT libver, which is what ordinary h5py
# code produces: superblock v0, root group indexed by a version-1 B-tree with
# SNOD symbol-table nodes and a local heap.
#
# A soft link in such a group is a symbol-table entry with cache type 2: its
# object-header address field is the "undefined address" sentinel (u64::MAX)
# and the real link value is a NUL-terminated path stored in the group's local
# heap, at the offset held in the first 4 bytes of the entry's scratch pad.
#
#   /target_ds        int32[4]   the hard-linked dataset
#   /grp/inner        int32[3]   dataset one level down
#   /grp/rel_alias -> "inner"        relative soft link (resolved from /grp)
#   /alias         -> "/target_ds"   soft link to a dataset
#   /galias        -> "/grp"         soft link to a group
#   /deep_alias    -> "/grp/inner"   soft link to a nested dataset
#   /chain         -> "/alias"       soft -> soft -> dataset
#   /dangling      -> "/no_such"     dangling soft link (clean typed error)
#   /cycle_a       -> "/cycle_b"     mutually recursive pair (cycle guard)
#   /cycle_b       -> "/cycle_a"
# ---------------------------------------------------------------------------
soft_old_path = os.path.join(fixtures_dir, "soft_links_old.h5")
with h5py.File(soft_old_path, "w") as f:  # NOTE: default libver on purpose
    f.create_dataset("target_ds", data=np.array([11, 22, 33, 44], dtype="int32"))
    g = f.create_group("grp")
    g.create_dataset("inner", data=np.array([1, 2, 3], dtype="int32"))
    g["rel_alias"] = h5py.SoftLink("inner")
    f["alias"] = h5py.SoftLink("/target_ds")
    f["galias"] = h5py.SoftLink("/grp")
    f["deep_alias"] = h5py.SoftLink("/grp/inner")
    f["chain"] = h5py.SoftLink("/alias")
    f["dangling"] = h5py.SoftLink("/no_such")
    f["cycle_a"] = h5py.SoftLink("/cycle_b")
    f["cycle_b"] = h5py.SoftLink("/cycle_a")
print(f"Generated {soft_old_path}")

# ---------------------------------------------------------------------------
# Fixture 7: layout_v4.h5 — every data-layout *version 4* variant libhdf5
# emits under libver='latest'.
#
#   class 1 (contiguous): /contig, /contig2d, /scalar
#   class 0 (compact)   : /compact                       (low-level DCPL)
#   class 2 (chunked), one dataset per chunk-index type:
#       /chunk_single       index type 1 (single chunk, unfiltered)
#       /chunk_single_gzip  index type 1 (single chunk, filtered: carries the
#                           stored size + filter mask inline in the layout msg)
#       /chunk_implicit     index type 2 (implicit; needs early allocation)
#       /chunk_fa           index type 3 (fixed array)
#       /chunk_ea           index type 4 (extensible array; 1 unlimited dim)
#       /chunk_bt2          index type 5 (v2 B-tree; 2 unlimited dims)
#       /chunk_wide         index type 3 but with a chunk dimension > 255, so
#                           libhdf5 raises "dimension size encoded length" to
#                           2 bytes instead of 1
# ---------------------------------------------------------------------------
layout_v4_path = os.path.join(fixtures_dir, "layout_v4.h5")
with h5py.File(layout_v4_path, "w", libver="latest") as f:
    ds = f.create_dataset("contig", data=np.arange(5, dtype="float64"))
    ds.attrs["units"] = "meters"
    f.create_dataset("contig2d", data=np.arange(12, dtype="int32").reshape(3, 4))
    f.create_dataset("scalar", data=np.float64(3.5))

    # Compact layout is not reachable through the high-level API.
    compact_space = h5py.h5s.create_simple((4,))
    compact_dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    compact_dcpl.set_layout(h5py.h5d.COMPACT)
    compact_id = h5py.h5d.create(
        f.id, b"compact", h5py.h5t.NATIVE_INT32, compact_space, compact_dcpl
    )
    h5py.Dataset(compact_id)[...] = np.array([5, 6, 7, 8], dtype="int32")

    f.create_dataset("chunk_single", data=np.arange(6, dtype="int32"), chunks=(6,))
    f.create_dataset(
        "chunk_single_gzip",
        data=np.arange(64, dtype="int32"),
        chunks=(64,),
        compression="gzip",
    )

    # Implicit index: early allocation, no filters, no fill.
    implicit_space = h5py.h5s.create_simple((8,))
    implicit_dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    implicit_dcpl.set_chunk((4,))
    implicit_dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    implicit_dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    implicit_id = h5py.h5d.create(
        f.id, b"chunk_implicit", h5py.h5t.NATIVE_INT32, implicit_space, implicit_dcpl
    )
    h5py.Dataset(implicit_id)[...] = np.arange(8, dtype="int32")

    f.create_dataset("chunk_fa", data=np.arange(20, dtype="int32"), chunks=(4,))
    f.create_dataset(
        "chunk_ea", data=np.arange(10, dtype="int32"), chunks=(3,), maxshape=(None,)
    )
    f.create_dataset(
        "chunk_bt2",
        data=np.arange(12, dtype="int32").reshape(3, 4),
        chunks=(2, 2),
        maxshape=(None, None),
    )
    f.create_dataset("chunk_wide", data=np.arange(2000, dtype="int32"), chunks=(1000,))
print(f"Generated {layout_v4_path}")

# ---------------------------------------------------------------------------
# Fixture 7: deflate_chunked.h5 — DEFLATE-compressed chunked datasets written by
# h5py, so the READ side is verified against a file our own writer did not make.
#
# libver='earliest' pins the combination oxih5's FileWriter emits: superblock v0,
# object header v1, layout v3 and a *version-1* filter pipeline message indexed
# by a B-tree v1.  Without it h5py writes layout v4 with a fixed-array index and
# a v2 pipeline, which exercises a different reader path entirely.
#
#   /whole      float64 [4096]   one chunk, level 6 — what set_deflate produces
#   /tiled      int32   [7]      chunks=(3,) — an edge chunk that does not divide
#   /grid       int32   [5, 3]   chunks=(2, 2) — 2-D, both dimensions ragged
#   /max_level  uint8   [1024]   level 9
#   /shuffled   float32 [512]    shuffle + gzip, so the pipeline has two filters
#                                in an order the reader has to invert
# ---------------------------------------------------------------------------
deflate_path = os.path.join(fixtures_dir, "deflate_chunked.h5")
with h5py.File(deflate_path, "w", libver="earliest") as f:
    f.create_dataset(
        "whole",
        data=np.array([(i % 17) * 0.25 for i in range(4096)], dtype="float64"),
        chunks=(4096,),
        compression="gzip",
        compression_opts=6,
    )
    f.create_dataset(
        "tiled",
        data=np.arange(7, dtype="int32"),
        chunks=(3,),
        compression="gzip",
        compression_opts=6,
    )
    f.create_dataset(
        "grid",
        data=np.arange(15, dtype="int32").reshape(5, 3),
        chunks=(2, 2),
        compression="gzip",
        compression_opts=6,
    )
    f.create_dataset(
        "max_level",
        data=np.arange(1024, dtype="uint8") % 7,
        chunks=(1024,),
        compression="gzip",
        compression_opts=9,
    )
    f.create_dataset(
        "shuffled",
        data=np.arange(512, dtype="float32"),
        chunks=(128,),
        shuffle=True,
        compression="gzip",
        compression_opts=4,
    )
print(f"Generated {deflate_path}")

# ---------------------------------------------------------------------------
# Fixture 8: chunked_ea.h5 — every shape that drives the *extensible array*
# chunk index (index type 4).  libhdf5 picks it for a chunked dataset with
# exactly one unlimited dimension under libver='latest', which is the ordinary
# `create_dataset(..., chunks=..., maxshape=(None, ...))` case.
#
# The datasets are sized to reach each level of the array's structure:
#   /ea_1d           4 chunks  — fits in the index block's inline elements
#   /ea_1d_blocks    125 chunks — data blocks addressed from the index block
#   /ea_1d_secondary 400 chunks — reaches a secondary block (EASB)
#   /ea_1d_gzip      25 chunks  — filtered client: address + size + filter mask
#   /ea_1d_sparse    unwritten chunks stay unallocated and read as the fill value
#   /ea_2d_unlim0    unlimited dimension first (no coordinate rotation)
#   /ea_2d_unlim1    unlimited dimension last in a rank-2 dataset
#   /ea_2d_wide_max  a fixed dimension whose *maximum* is wider than its current
#                    size, so the chunk grid must come from the maximum dims
#   /ea_3d_unlim2    rank 3 with the unlimited dimension last: the swizzle is a
#                    rotation (0,1,2 → 2,0,1), not a swap of 0 and 2
# ---------------------------------------------------------------------------
ea_path = os.path.join(fixtures_dir, "chunked_ea.h5")
with h5py.File(ea_path, "w", libver="latest") as f:
    f.create_dataset("ea_1d", data=np.arange(10, dtype="int32"), chunks=(3,), maxshape=(None,))
    f.create_dataset(
        "ea_1d_blocks", data=np.arange(500, dtype="int32"), chunks=(4,), maxshape=(None,)
    )
    f.create_dataset(
        "ea_1d_secondary", data=np.arange(400, dtype="int32"), chunks=(1,), maxshape=(None,)
    )
    f.create_dataset(
        "ea_1d_gzip",
        data=np.arange(200, dtype="int32"),
        chunks=(8,),
        maxshape=(None,),
        compression="gzip",
    )
    sparse = f.create_dataset(
        "ea_1d_sparse",
        shape=(40,),
        dtype="int32",
        chunks=(4,),
        maxshape=(None,),
        fillvalue=-7,
    )
    sparse[0:4] = np.arange(100, 104, dtype="int32")
    sparse[20:24] = np.arange(200, 204, dtype="int32")
    f.create_dataset(
        "ea_2d_unlim0",
        data=np.arange(24, dtype="int32").reshape(6, 4),
        chunks=(2, 2),
        maxshape=(None, 4),
    )
    f.create_dataset(
        "ea_2d_unlim1",
        data=np.arange(24, dtype="int32").reshape(4, 6),
        chunks=(2, 2),
        maxshape=(4, None),
    )
    f.create_dataset(
        "ea_2d_wide_max",
        data=np.arange(24, dtype="int32").reshape(6, 4),
        chunks=(2, 2),
        maxshape=(None, 8),
    )
    f.create_dataset(
        "ea_3d_unlim2",
        data=np.arange(96, dtype="int32").reshape(4, 6, 4),
        chunks=(2, 2, 2),
        maxshape=(4, 6, None),
    )
print(f"Generated {ea_path}")

# ---------------------------------------------------------------------------
# compound_padded_{earliest,latest}.h5
#   Records whose declared size is larger than the end of their last field, as a
#   C struct's usually is, plus records holding variable-length strings.
#   "earliest" encodes the types as datatype message version 1 (version 2 where
#   an array is involved), "latest" as version 3 or later; the member layout
#   differs between all three.
#
#   /pad_contig /pad_chunk /pad_gzip   {a: i4 @0, b: i1 @4}, 8 bytes per record
#   /nested_contig /nested_chunk       {id: i4, p: pad[2], z: f8}
#   /vlen_contig /vlen_chunk           {a: i4, s: vlen str}
#   /vlen_gzip                         the same, shuffle + gzip
#   /vlen_of_pad                       variable-length sequences of pad
#   attributes "pad" and "vlen" on the root group
# ---------------------------------------------------------------------------
for libver in ("earliest", "latest"):
    padded_path = os.path.join(fixtures_dir, f"compound_padded_{libver}.h5")
    with h5py.File(padded_path, "w", libver=libver) as f:
        pad = np.dtype(
            {"names": ["a", "b"], "formats": ["<i4", "i1"], "offsets": [0, 4], "itemsize": 8}
        )
        pad_rows = np.zeros(5, pad)
        pad_rows["a"] = [1, 2, 3, 4, 5]
        pad_rows["b"] = [17, 18, 19, 20, 21]
        f.create_dataset("pad_contig", data=pad_rows)
        f.create_dataset("pad_chunk", data=pad_rows, chunks=(2,))
        f.create_dataset("pad_gzip", data=pad_rows, chunks=(2,), compression="gzip", shuffle=True)

        nested = np.dtype([("id", "<i4"), ("p", pad, (2,)), ("z", "<f8")])
        nested_rows = np.zeros(3, nested)
        nested_rows["id"] = [7, 8, 9]
        nested_rows["p"]["a"] = [[1, 2], [3, 4], [5, 6]]
        nested_rows["p"]["b"] = [[11, 12], [13, 14], [15, 16]]
        nested_rows["z"] = [0.5, 1.5, 2.5]
        f.create_dataset("nested_contig", data=nested_rows)
        f.create_dataset("nested_chunk", data=nested_rows, chunks=(2,))

        vlen = np.dtype([("a", "<i4"), ("s", h5py.string_dtype())])
        vlen_rows = np.zeros(3, vlen)
        vlen_rows["a"] = [1, 2, 3]
        vlen_rows["s"] = ["x", "yy", "zzz"]
        f.create_dataset("vlen_contig", data=vlen_rows)
        f.create_dataset("vlen_chunk", data=vlen_rows, chunks=(2,))
        f.create_dataset("vlen_gzip", data=vlen_rows, chunks=(2,), compression="gzip", shuffle=True)

        seq = f.create_dataset("vlen_of_pad", (2,), dtype=h5py.vlen_dtype(pad))
        seq[0] = pad_rows[:2]
        seq[1] = pad_rows[2:]

        f.attrs.create("pad", pad_rows)
        f.attrs.create("vlen", vlen_rows)
    print(f"Generated {padded_path}")

# ---------------------------------------------------------------------------
# reader_gaps_{earliest,v110}.h5, reader_gaps_raw.bin
#   What version 0.3.0 learned to read; checked by reader_gaps_tests.rs. Both
#   files have a user block of 512 bytes.
#
#   /dense           40 attributes a39..a00 = 3 * number and 60 soft links, made
#                    in descending order with the order tracked
#   /typed           attribute "t" whose datatype is the committed /half
#   /never           4 elements never written, fill value 6
#   /raw             i32 0..20, in two parts of the .bin file
#   /so_int          big-endian i16 100 + i % 50, scale-offset
#   /so_float        f64 i / 4, scale-offset with 2 digits; the fill value is 1
#   /nbit            11 used bits at bit 3 of a big-endian i16, value i - 30
#   /paged           i16 0..1100 in chunks of one element (paged fixed array)
#   /edge            i32 0..50 in 7x3 chunks of a 10x5 dataset; in the v110 file
#                    its partial chunks bypass the deflate filter
#   v110 only, the virtual ones with sources in the same file:
#   /implicit        i32 0..16 as 4x4 of at most 6x8 in 2x2 chunks, no index
#   /virtual         4x6, fill -1: 2x3 from /part_0 at (0, 0), /part_1 at (1, 3)
#   /numbered        unlimited rows from /part_0, /part_1, ... as f32
# ---------------------------------------------------------------------------
from h5py import h5d, h5p, h5s, h5t, h5z

raw_values = np.arange(20, dtype="<i4").tobytes()
with open(os.path.join(fixtures_dir, "reader_gaps_raw.bin"), "wb") as raw_file:
    raw_file.write(b"head" + raw_values)
for libver in ("earliest", "v110"):
    gaps_path = os.path.join(fixtures_dir, f"reader_gaps_{libver}.h5")
    with h5py.File(gaps_path, "w", libver=(libver, "latest"), userblock_size=512) as f:

        def low_level(name, tid, shape, chunk, values, setup):
            plist = h5p.create(h5p.DATASET_CREATE)
            plist.set_chunk(chunk)
            setup(plist)
            dset = h5d.create(f.id, name, tid, h5s.create_simple(shape), plist)
            dset.write(h5s.ALL, h5s.ALL, values)

        dense = f.create_group("dense", track_order=True)
        for i in reversed(range(40)):
            dense.attrs[f"a{i:02}"] = np.int32(3 * i)
        for i in reversed(range(60)):
            dense[f"link{i:02}"] = h5py.SoftLink("/never")
        f["half"] = np.dtype("<f2")
        f.create_group("typed").attrs.create("t", np.float16(1.5), dtype=f["half"])
        f.create_dataset("never", (4,), "<i4", fillvalue=6)
        f.create_dataset(
            "raw",
            (20,),
            "<i4",
            external=[("reader_gaps_raw.bin", 4, 48), ("reader_gaps_raw.bin", 52, 32)],
        )
        f.create_dataset(
            "so_int",
            data=(100 + np.arange(60) % 50).astype(">i2"),
            chunks=(25,),
            scaleoffset=0,
        )
        f.create_dataset(
            "so_float", data=np.arange(60) / 4, chunks=(25,), scaleoffset=2, fillvalue=1.0
        )
        bits = h5t.STD_I16BE.copy()
        bits.set_precision(11)
        bits.set_offset(3)
        low_level(
            b"nbit",
            bits,
            (60,),
            (25,),
            np.arange(60, dtype="i4") - 30,
            lambda p: p.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL),
        )
        f.create_dataset("paged", data=np.arange(1100, dtype="<i2"), chunks=(1,))

        def edge_filters(plist):
            plist.set_deflate(6)
            if libver != "earliest":
                import ctypes

                set_opts = ctypes.CDLL(h5py.defs.__file__).H5Pset_chunk_opts
                set_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
                assert set_opts(plist.id, 2) >= 0

        low_level(
            b"edge",
            h5t.STD_I32LE,
            (10, 5),
            (7, 3),
            np.arange(50, dtype="<i4").reshape(10, 5),
            edge_filters,
        )
        if libver != "earliest":
            plist = h5p.create(h5p.DATASET_CREATE)
            plist.set_chunk((2, 2))
            plist.set_alloc_time(h5d.ALLOC_TIME_EARLY)
            room = h5s.create_simple((4, 4), (6, 8))
            implicit = h5d.create(f.id, b"implicit", h5t.STD_I32LE, room, plist)
            implicit.write(h5s.ALL, h5s.ALL, np.arange(16, dtype="<i4").reshape(4, 4))
            for i in range(2):
                f[f"part_{i}"] = np.arange(6, dtype="<i4").reshape(2, 3) + 10 * i
            layout = h5py.VirtualLayout((4, 6), "<i4")
            layout[0:2, 0:3] = h5py.VirtualSource(".", "part_0", (2, 3))
            layout[1:3, 3:6] = h5py.VirtualSource(".", "part_1", (2, 3))
            f.create_virtual_dataset("virtual", layout, fillvalue=-1)
            rows = h5s.create_simple((2, 3), (h5s.UNLIMITED, 3))
            rows.select_hyperslab((0, 0), (h5s.UNLIMITED, 1), (2, 1), (2, 3))
            plist = h5p.create(h5p.DATASET_CREATE)
            plist.set_virtual(rows, b".", b"part_%b", h5s.create_simple((2, 3)))
            space = h5s.create_simple((2, 3), (h5s.UNLIMITED, 3))
            h5d.create(f.id, b"numbered", h5t.IEEE_F32LE, space, plist)
    print(f"Generated {gaps_path}")

# ---------------------------------------------------------------------------
# layout_v{1,2}.h5
#   Data layout messages of versions 1 and 2, which libhdf5 stopped writing in
#   1.6.3 but still reads. h5py writes version 3; the two 24-byte messages are
#   rewritten in place, and h5py checks the result.
#
#   /contig  i32 0..6
#   /chunk   i32 0..10 in chunks of 4
#   /never   3 elements never written, fill value 9
# ---------------------------------------------------------------------------
import struct

for version in (1, 2):
    old_path = os.path.join(fixtures_dir, f"layout_v{version}.h5")
    with h5py.File(old_path, "w", libver="earliest") as f:
        f["contig"] = np.arange(6, dtype="<i4")
        f.create_dataset("chunk", data=np.arange(10, dtype="<i4"), chunks=(4,))
        f.create_dataset("never", (3,), "<i4", fillvalue=9)
    with open(old_path, "rb") as old_file:
        old = bytearray(old_file.read())
    replaced = 0
    # Object header message: type 8, 24 bytes, flags, 3 reserved bytes, body.
    for at in range(0, len(old) - 32, 8):
        kind, size, _, layout, layout_class = struct.unpack_from("<HHIBB", old, at)
        if (kind, size, layout) != (8, 24, 3):
            continue
        if layout_class == 1:
            address, _ = struct.unpack_from("<QQ", old, at + 10)
            shape = 3 if address == 2**64 - 1 else 6
            body = struct.pack("<BBB5xQI4x", version, 1, 1, address, shape)
        else:
            _, address, chunk, element = struct.unpack_from("<BQII", old, at + 10)
            body = struct.pack("<BBB5xQII", version, 2, 2, address, chunk, element)
        assert len(body) == 24
        old[at + 8 : at + 32] = body
        replaced += 1
    assert replaced == 3
    with open(old_path, "wb") as old_file:
        old_file.write(old)
    with h5py.File(old_path, "r") as f:
        assert f["contig"][...].tolist() == list(range(6))
        assert f["chunk"][...].tolist() == list(range(10))
        assert f["never"][...].tolist() == [9, 9, 9]
    print(f"Generated {old_path}")

# ---------------------------------------------------------------------------
# reader_gaps_latest.h5
#   /local            i32 0..6
#   /same_file        virtual, all of /local; "latest" marks this file by a flag
#   /no_parts         virtual without a mapping: 4 elements, fill value 9
#   /raw_{lt,gt}_{u1,i2,i4,u8}   scale-offset with as many bits as the type has,
#                     which stores the chunks unchanged: 0..10 in chunks of 4
# ---------------------------------------------------------------------------
latest_path = os.path.join(fixtures_dir, "reader_gaps_latest.h5")
with h5py.File(latest_path, "w", libver="latest") as f:
    f["local"] = np.arange(6, dtype="<i4")
    layout = h5py.VirtualLayout((6,), "<i4")
    layout[:] = h5py.VirtualSource(".", "local", (6,))
    f.create_virtual_dataset("same_file", layout)
    f.create_virtual_dataset("no_parts", h5py.VirtualLayout((4,), "<i4"), fillvalue=9)
    for order, name in (("<", "lt"), (">", "gt")):
        for kind in ("u1", "i2", "i4", "u8"):
            values = np.arange(10, dtype=order + kind)
            f.create_dataset(
                f"raw_{name}_{kind}", data=values, chunks=(4,), scaleoffset=8 * values.itemsize
            )
print(f"Generated {latest_path}")

# ---------------------------------------------------------------------------
# vds_nested.h5
#   /x0 /y0 .. /x15 /y15   8 elements 0..8 each. From level 1 on they are
#                     virtual, and take their elements alternately from the two
#                     of the level before. Reading each source once per part
#                     would take 8**15 steps.
# ---------------------------------------------------------------------------
vds_nested_path = os.path.join(fixtures_dir, "vds_nested.h5")
with h5py.File(vds_nested_path, "w", libver=("v110", "v110")) as f:
    f["x0"] = f["y0"] = np.arange(8, dtype="<i4")
    for level in range(1, 16):
        for name in "xy":
            layout = h5py.VirtualLayout((8,), "<i4")
            for i in range(8):
                source = f"{'xy'[i % 2]}{level - 1}"
                layout[i : i + 1] = h5py.VirtualSource(".", source, (8,))[i : i + 1]
            f.create_virtual_dataset(f"{name}{level}", layout)
print(f"Generated {vds_nested_path}")

# ---------------------------------------------------------------------------
# free_space_{persist,page}.h5
#   /x   i32 0..3 of at most unlimited, in chunks of 2. The file records its free
#        space, or allocates in pages of 4096 bytes without recording it.
# ---------------------------------------------------------------------------
for name, options in (
    ("persist", {"fs_strategy": "fsm", "fs_persist": True}),
    ("page", {"fs_strategy": "page", "fs_persist": False, "fs_page_size": 4096}),
):
    space_path = os.path.join(fixtures_dir, f"free_space_{name}.h5")
    with h5py.File(space_path, "w", libver="v110", **options) as f:
        f.create_dataset("x", data=np.arange(3, dtype="<i4"), chunks=(2,), maxshape=(None,))
    print(f"Generated {space_path}")

print("Done.")
