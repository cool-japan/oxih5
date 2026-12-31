//! Scale-offset, n-bit and szip as [`FileWriter`] writes them, the shape that a
//! dataset can grow to, and the ends of chunks outside a dataset.
//!
//! h5py reads every file, by value, and writes the same datasets itself: each
//! chunk must then have the same bytes, filter mask and filter parameters.
//! Those tests are skipped without Python and h5py (netCDF4 for szip, which the
//! h5py wheels lack).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use oxih5::{ByteOrder, File, FileWriter, NumericValues, OxiH5Error, ScaleOffset, SzipCoding};
use std::path::{Path, PathBuf};

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str) -> Self {
        let name = format!("oxih5_filter_write_{}_{tag}.h5", std::process::id());
        Self(std::env::temp_dir().join(name))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let _ = std::fs::remove_file(self.0.with_extension("ref"));
    }
}

/// Run `script` with `path` and a second path for a file of its own. `false`
/// when Python or a module is missing.
fn python(script: &str, path: &Path) -> bool {
    let output = std::process::Command::new("python3")
        .args(["-W", "ignore", "-c", script])
        .arg(path)
        .arg(path.with_extension("ref"))
        .output();
    let Ok(output) = output else {
        eprintln!("python3 not found, skipping");
        return false;
    };
    let errors = String::from_utf8_lossy(&output.stderr);
    if errors.contains("ModuleNotFoundError") || errors.contains("ImportError") {
        eprintln!("skipping: {errors}");
        return false;
    }
    assert!(output.status.success(), "{errors}");
    eprint!("{}", String::from_utf8_lossy(&output.stdout));
    true
}

/// Shapes and chunk shapes: one element, one dimension, two and three, all
/// but the first with chunks that hang over the edge.
const SHAPES: [(&[usize], &[usize]); 5] = [
    (&[1], &[1]),
    (&[4], &[1]),
    (&[10], &[4]),
    (&[5, 7], &[2, 3]),
    (&[3, 4, 5], &[2, 3, 2]),
];

const ORDERS: [ByteOrder; 2] = [ByteOrder::Little, ByteOrder::Big];

/// The numbers of every test: `100 + 7 i mod 23`.
fn number(i: usize) -> u8 {
    100 + (i * 7 % 23) as u8
}

/// Write [`number`]s as a dataset of `kind` (`i2`, `f8`, ...).
fn write_numbers(w: &mut FileWriter, name: &str, kind: &str, order: ByteOrder, shape: &[usize]) {
    let n: usize = shape.iter().product();
    macro_rules! write {
        ($variant:ident, $type:ty) => {{
            let values: Vec<$type> = (0..n).map(|i| number(i) as $type).collect();
            w.write_dataset_numeric(name, NumericValues::$variant(&values), order, shape)
        }};
    }
    match kind {
        "i1" => write!(I8, i8),
        "i2" => write!(I16, i16),
        "i4" => write!(I32, i32),
        "i8" => write!(I64, i64),
        "u1" => write!(U8, u8),
        "u2" => write!(U16, u16),
        "u4" => write!(U32, u32),
        "u8" => write!(U64, u64),
        "f4" => write!(F32, f32),
        "f8" => write!(F64, f64),
        other => panic!("{other}"),
    }
    .expect(name);
}

fn set_fill(w: &mut FileWriter, name: &str, kind: &str, fill: u8) {
    match kind {
        "i1" => w.set_fill_value_i8(name, fill as i8),
        "i2" => w.set_fill_value_i16(name, fill.into()),
        "i4" => w.set_fill_value_i32(name, fill.into()),
        "i8" => w.set_fill_value_i64(name, fill.into()),
        "u1" => w.set_fill_value_u8(name, fill),
        "u2" => w.set_fill_value_u16(name, fill.into()),
        "u4" => w.set_fill_value_u32(name, fill.into()),
        "u8" => w.set_fill_value_u64(name, fill.into()),
        "f4" => w.set_fill_value_f32(name, fill.into()),
        "f8" => w.set_fill_value_f64(name, fill.into()),
        other => panic!("{other}"),
    }
    .expect(name);
}

/// Compares every dataset of the file with one that h5py writes with the same
/// options. The parameters of the filters are compared, not taken over.
const COMPARE: &str = r#"
import sys, h5py, numpy as np
from h5py import h5p, h5z, h5s, h5d
ours, ref = h5py.File(sys.argv[1], 'r'), h5py.File(sys.argv[2], 'w')
chunks = 0
def filters(d):
    p = d.id.get_create_plist()
    return [p.get_filter(i) for i in range(p.get_nfilters())]
for name in ours:
    d = ours[name]                       # by name
    values = d[()]
    want = (100 + np.arange(d.size) * 7 % 23).reshape(d.shape)
    if name.endswith('_small'): want = want - 110
    if name.startswith('rec'): want = np.rec.fromarrays([want, want / 4], dtype=d.dtype)
    if 'bits' in name:                   # too few bits: compared with h5py below
        assert (values != want).any(), name
    else:
        np.testing.assert_array_equal(values, want.astype(d.dtype), name)
    p = h5p.create(h5p.DATASET_CREATE)
    p.set_chunk(d.chunks)
    if d.fillvalue is not None and np.any(d.fillvalue): p.set_fill_value(np.array(d.fillvalue, d.dtype))
    for fid, flags, params, _ in filters(d):
        if fid == 1: p.set_deflate(params[0])
        elif fid == 2: p.set_shuffle()
        elif fid == 3: p.set_fletcher32()
        elif fid == 5: p.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL)
        elif fid == 6: p.set_scaleoffset({0: h5z.SO_FLOAT_DSCALE, 2: h5z.SO_INT}[params[0]], params[1])
        else: raise AssertionError(fid)
    r = h5d.create(ref.id, name.encode(), d.id.get_type(), h5s.create_simple(d.shape), p)
    r.write(h5s.ALL, h5s.ALL, np.ascontiguousarray(want.astype(d.dtype)))
    ref.flush()
    r = ref[name]
    assert filters(d) == filters(r), (name, filters(d), filters(r))
    a, b = ([x.id.get_chunk_info(i).chunk_offset for i in range(x.id.get_num_chunks())] for x in (d, r))
    assert sorted(a) == sorted(b), name
    deflated = any(f[0] == 1 for f in filters(d))
    for at in a:
        x, y = d.id.read_direct_chunk(at), r.id.read_direct_chunk(at)
        assert x[0] == y[0], (name, at, x[0], y[0])
        # Two deflate encoders need not agree.
        if not deflated: assert x[1] == y[1], (name, at, x[1].hex(), y[1].hex())
        chunks += 1
print(len(ours), 'datasets,', chunks, 'chunks')
"#;

#[test]
fn scaleoffset_is_what_h5py_writes() {
    let file = TempFile::new("scaleoffset");
    let mut w = FileWriter::new();
    let mut names = Vec::new();
    for kind in ["i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f4", "f8"] {
        let float = kind.starts_with('f');
        for order in ORDERS {
            for (s, (shape, chunk)) in SHAPES.iter().enumerate() {
                for variant in ["plain", "fill", "wide", "all", "bits"] {
                    let name = format!("{kind}_{order:?}_{s}_{variant}");
                    let bits = kind[1..].parse::<u32>().unwrap() * 8;
                    let mode = match variant {
                        // A single element needs no bits.
                        "bits" if float || chunk.iter().product::<usize>() == 1 => continue,
                        "bits" => ScaleOffset::IntegerBits(2),
                        _ if float => ScaleOffset::DecimalDigits(2),
                        "wide" => ScaleOffset::IntegerBits(bits),
                        _ => ScaleOffset::IntegerAuto,
                    };
                    write_numbers(&mut w, &name, kind, order, shape);
                    w.set_scaleoffset(&name, mode).expect(&name);
                    // Later calls change the filter's parameters.
                    w.set_chunking(&name, chunk).expect(&name);
                    if variant != "plain" {
                        set_fill(&mut w, &name, kind, 107);
                    }
                    if variant == "all" {
                        w.set_fletcher32(&name).unwrap();
                        w.set_deflate(&name, 6).unwrap();
                        w.set_shuffle(&name).unwrap();
                    }
                    if variant == "wide" {
                        w.set_fletcher32(&name).unwrap();
                    }
                    names.push((name, shape));
                }
            }
        }
    }
    w.build(&file.0).unwrap();

    let f = File::open(&file.0).unwrap();
    for (name, shape) in &names {
        if name.ends_with("bits") {
            continue;
        }
        let ds = f.dataset(name).expect(name);
        assert_eq!(ds.shape, **shape, "{name}");
        let want: Vec<f64> = (0..ds.shape.iter().product())
            .map(|i| number(i).into())
            .collect();
        let got = ds.to_f64_vec_lossy();
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-4, "{name}: {got:?}");
        }
        assert_eq!(got.len(), want.len());
    }
    python(COMPARE, &file.0);
}

/// Every element as `f64`, whatever its type.
trait Lossy {
    fn to_f64_vec_lossy(&self) -> Vec<f64>;
}

impl Lossy for oxih5::Dataset {
    fn to_f64_vec_lossy(&self) -> Vec<f64> {
        use oxih5::Dtype;
        let (size, signed, float, order) = match self.dtype {
            Dtype::Int {
                size,
                signed,
                order,
            } => (size, signed, false, order),
            Dtype::Float { size, order } => (size, true, true, order),
            ref other => panic!("{other}"),
        };
        let number = |bytes: &[u8]| {
            let mut bytes = bytes.to_vec();
            if order == ByteOrder::Little {
                bytes.reverse();
            }
            let bits = bytes.iter().fold(0u64, |acc, &b| acc << 8 | u64::from(b));
            match (float, size) {
                (true, 4) => f32::from_bits(bits as u32).into(),
                (true, _) => f64::from_bits(bits),
                _ if signed => ((bits << (64 - size * 8)) as i64 >> (64 - size * 8)) as f64,
                _ => bits as f64,
            }
        };
        self.data.chunks_exact(size).map(number).collect()
    }
}

#[test]
fn nbit_is_what_h5py_writes() {
    let file = TempFile::new("nbit");
    let mut w = FileWriter::new();
    let mut names = Vec::new();
    for order in ORDERS {
        for (s, (shape, chunk)) in SHAPES.iter().enumerate() {
            let n: usize = shape.iter().product();
            // -10 to 12
            let small = |i: usize| i64::from(number(i)) - 110;
            macro_rules! write {
                ($variant:ident, $type:ty, $precision:literal, $offset:literal, $with:literal) => {{
                    let signed = <$type>::MIN != 0;
                    let kind = stringify!($type);
                    let end = if signed { "_small" } else { "" };
                    let name = format!("{kind}_{order:?}_{s}_{}{}{end}", $precision, $with);
                    let value = |i| if signed { small(i) } else { number(i).into() };
                    let values: Vec<$type> = (0..n).map(|i| value(i) as $type).collect();
                    let values = NumericValues::$variant(&values);
                    w.write_dataset_with_precision(
                        &name, values, order, $precision, $offset, shape,
                    )
                    .expect(&name);
                    w.set_chunking(&name, chunk).expect(&name);
                    w.set_nbit(&name).expect(&name);
                    if $with == "+" {
                        w.set_shuffle(&name).unwrap();
                        w.set_fletcher32(&name).unwrap();
                    }
                    names.push((name, if signed { 110.0 } else { 0.0 }));
                }};
            }
            write!(I8, i8, 5, 0, "");
            write!(I8, i8, 6, 2, "+");
            write!(U8, u8, 7, 1, "");
            write!(I16, i16, 11, 3, "");
            write!(I16, i16, 16, 0, "");
            write!(U16, u16, 12, 0, "+");
            write!(I32, i32, 20, 7, "");
            write!(U32, u32, 31, 1, "+");
            write!(I64, i64, 40, 10, "+");
            write!(U64, u64, 63, 0, "");

            // All bits in use, so that the filter does nothing.
            for kind in ["i2", "u8", "f4", "f8"] {
                let name = format!("{kind}_{order:?}_{s}_whole");
                write_numbers(&mut w, &name, kind, order, shape);
                w.set_chunking(&name, chunk).unwrap();
                w.set_nbit(&name).expect(&name);
                w.set_deflate(&name, 1).unwrap();
                names.push((name, 0.0));
            }

            // Scale-offset takes such integers for ordinary ones.
            let name = format!("so_{order:?}_{s}");
            let values: Vec<u16> = (0..n).map(|i| number(i).into()).collect();
            w.write_dataset_with_precision(&name, NumericValues::U16(&values), order, 9, 4, shape)
                .unwrap();
            w.set_chunking(&name, chunk).unwrap();
            w.set_scaleoffset(&name, ScaleOffset::IntegerAuto).unwrap();
            names.push((name, 0.0));
        }
    }
    w.build(&file.0).unwrap();

    let f = File::open(&file.0).unwrap();
    for (name, less) in &names {
        let got = f.dataset(name).expect(name).to_f64_vec_lossy();
        let want: Vec<f64> = (0..got.len())
            .map(|i| f64::from(number(i)) - less)
            .collect();
        assert_eq!(got, want, "{name}");
    }
    // Part of a dataset is converted, too.
    let part = f.dataset_slice("i16_Big_3_11_small", &[4..5, 5..7]);
    let want = [number(33), number(34)].map(|x| f64::from(x) - 110.0);
    assert_eq!(part.unwrap().to_f64_vec_lossy(), want);
    python(COMPARE, &file.0);
}

/// Bytes of the structured tests; those between the members of a record are
/// zeros, because h5py does not hand them over.
fn structured_bytes(len: usize, used: impl Fn(usize) -> bool) -> Vec<u8> {
    (0..len)
        .map(|i| if used(i) { (i * 7 % 251) as u8 } else { 0 })
        .collect()
}

/// One dataset per structured type that the writer has, 7 elements in chunks of
/// 3; with the bytes that belong in it.
fn write_structured(w: &mut FileWriter, prefix: &str) -> Vec<(String, Vec<u8>)> {
    use oxih5_core::{CompoundField, Dtype};
    let int = Dtype::Int {
        size: 4,
        signed: true,
        order: ByteOrder::Big,
    };
    let float = Dtype::Float {
        size: 8,
        order: ByteOrder::Little,
    };
    let field = |name: &str, offset, dtype: &Dtype| CompoundField {
        name: name.to_string(),
        offset,
        dtype: dtype.clone(),
    };
    let mut out = Vec::new();
    let mut add = |kind: &str, data: Vec<u8>| {
        let name = format!("{prefix}_{kind}");
        out.push((name.clone(), data));
        name
    };
    let padded = structured_bytes(16 * 7, |i| !(4..8).contains(&(i % 16)));
    let fields = [field("a", 0, &int), field("b", 8, &float)];
    let name = add("padded", padded.clone());
    w.create_compound_dataset(&name, &fields, 16, &padded, &[7])
        .unwrap();
    let packed = structured_bytes(12 * 7, |_| true);
    let fields = [field("a", 0, &int), field("b", 4, &float)];
    let name = add("packed", packed.clone());
    w.create_compound_dataset(&name, &fields, 12, &packed, &[7])
        .unwrap();
    let array = structured_bytes(4 * 6 * 7, |_| true);
    let name = add("array", array.clone());
    w.create_array_dataset(&name, &int, &[2, 3], &array, &[7])
        .unwrap();
    let opaque = structured_bytes(5 * 7, |_| true);
    let name = add("opaque", opaque.clone());
    w.create_opaque_dataset(&name, 5, "tag", &opaque, &[7])
        .unwrap();
    let bits = structured_bytes(2 * 7, |_| true);
    let name = add("bitfield", bits.clone());
    w.create_bitfield_dataset(&name, 2, ByteOrder::Big, &bits, &[7])
        .unwrap();
    let name = add("string", b"abcdefghijklmn".to_vec());
    w.create_fixed_string_dataset(&name, 2, &["ab", "cd", "ef", "gh", "ij", "kl", "mn"])
        .unwrap();
    let name = add("bool", vec![1, 0, 0, 1, 1, 0, 1]);
    w.write_dataset_bool(&name, &[true, false, false, true, true, false, true])
        .unwrap();
    out
}

const COMPARE_STRUCTURED: &str = r#"
import sys, h5py, numpy as np
from h5py import h5p, h5z, h5s, h5d
ours, ref = h5py.File(sys.argv[1], 'r'), h5py.File(sys.argv[2], 'w')
def filters(p): return [p.get_filter(i) for i in range(p.get_nfilters())]
def read(d, t):
    a = np.zeros(7, f'V{t.get_size()}')
    d.read(h5s.ALL, h5s.ALL, a, t)
    return a
for name in ours:
    d = ours[name].id
    t = d.get_type()
    got = read(d, t)
    b = np.arange(7 * t.get_size()) * 7 % 251
    if name.endswith('padded'): b[(np.arange(b.size) % 16 >= 4) & (np.arange(b.size) % 16 < 8)] = 0
    if name.endswith('string'): b = np.frombuffer(b'abcdefghijklmn', 'u1')
    if name.endswith('bool'): b = np.array([1, 0, 0, 1, 1, 0, 1])
    assert got.tobytes() == b.astype('u1').tobytes(), name
    p = h5p.create(h5p.DATASET_CREATE)
    p.set_chunk(d.get_create_plist().get_chunk())
    p.set_filter(h5z.FILTER_NBIT, h5z.FLAG_OPTIONAL)
    if name.startswith('more'): p.set_shuffle(); p.set_fletcher32()
    r = h5d.create(ref.id, name.encode(), t, h5s.create_simple((7,)), p)
    r.write(h5s.ALL, h5s.ALL, got, t)
    ref.flush()
    assert filters(d.get_create_plist()) == filters(r.get_create_plist()), (name, filters(d.get_create_plist()), filters(r.get_create_plist()))
    for at in (0, 3, 6):
        assert d.read_direct_chunk((at,)) == r.read_direct_chunk((at,)), (name, at)
print(len(ours), 'structured datasets')
"#;

#[test]
fn nbit_takes_structured_types_as_h5py_does() {
    let file = TempFile::new("structured");
    let mut w = FileWriter::new();
    let mut names = write_structured(&mut w, "nbit");
    let more = write_structured(&mut w, "more");
    for (name, _) in names.iter().chain(&more) {
        w.set_chunking(name, &[3]).unwrap();
        w.set_nbit(name).expect(name);
        assert!(w.set_scaleoffset(name, ScaleOffset::IntegerAuto).is_err());
    }
    for (name, _) in &more {
        w.set_shuffle(name).unwrap();
        w.set_fletcher32(name).unwrap();
    }
    names.extend(more);
    w.build(&file.0).unwrap();
    let f = File::open(&file.0).unwrap();
    for (name, data) in &names {
        assert_eq!(&f.dataset(name).expect(name).data, data, "{name}");
    }
    python(COMPARE_STRUCTURED, &file.0);
}

/// h5py writes the fill value and a virtual dataset, in either precision, over
/// integers of 12 bits from bit 2 on.
#[test]
fn fill_values_and_virtual_datasets_of_reduced_precision_are_numbers() {
    let file = TempFile::new("reduced");
    let script = r#"
import sys, h5py, numpy as np
from h5py import h5t, h5s, h5d, h5p
t = h5t.STD_I16BE.copy(); t.set_precision(12); t.set_offset(2)
with h5py.File(sys.argv[1], 'w', libver=('earliest', 'v110')) as f:
    p = h5p.create(h5p.DATASET_CREATE)
    p.set_chunk((4,))
    p.set_fill_value(np.array(-7, 'i2'))
    d = h5py.Dataset(h5d.create(f.id, b'source', t, h5s.create_simple((8,)), p))
    d[:4] = [-5, 2047, -2048, 1]
    for name, vt in (('same', t), ('wide', h5t.STD_I16LE)):
        p = h5p.create(h5p.DATASET_CREATE)
        p.set_fill_value(np.array(-9, 'i2'))
        v = h5s.create_simple((10,))
        v.select_hyperslab((0,), (8,))
        p.set_virtual(v, b'.', b'source', h5s.create_simple((8,)))
        h5d.create(f.id, name.encode(), vt, h5s.create_simple((10,)), p)
with h5py.File(sys.argv[1]) as f:
    for name in ('same', 'wide'): print(name, f[name][()].tolist())
"#;
    if !python(script, &file.0) {
        return;
    }
    let f = File::open(&file.0).unwrap();
    let source = [-5i16, 2047, -2048, 1, -7, -7, -7, -7];
    assert_eq!(f.dataset("source").unwrap().as_i16().unwrap(), source);
    let info = f.dataset_info("source").unwrap();
    assert_eq!(info.fill_value(), Some(&(-7i16).to_be_bytes()[..]));
    for name in ["same", "wide"] {
        let got = f.dataset(name).unwrap().as_i16().unwrap();
        assert_eq!(got, [&source[..], &[-9, -9]].concat(), "{name}");
    }
}

/// Reading gives ordinary integers, which must not be written over the ones in
/// the file.
#[test]
fn reduced_integers_are_not_overwritten_in_place() {
    let file = TempFile::new("in_place");
    let mut w = FileWriter::new();
    let values = NumericValues::I16(&[-5, 1000]);
    w.write_dataset_with_precision("d", values, ByteOrder::Little, 11, 3, &[2])
        .unwrap();
    w.write_dataset_i16("whole", &[1, 2], &[2]).unwrap();
    w.build(&file.0).unwrap();
    let before = std::fs::read(&file.0).unwrap();
    let raw = File::open(&file.0).unwrap().dataset("d").unwrap().data;
    for result in [
        oxih5::write_dataset_in_place(&file.0, "d", &raw),
        oxih5::write_dataset_in_place_i16(&file.0, "d", &[1, 2]),
        oxih5::dataset_data_extent(&file.0, "d").map(|_| ()),
    ] {
        assert!(matches!(result, Err(OxiH5Error::NotImplemented(_))));
    }
    assert_eq!(std::fs::read(&file.0).unwrap(), before);
    oxih5::write_dataset_in_place_i16(&file.0, "whole", &[3, 4]).unwrap();
}

#[test]
fn values_that_do_not_fit_the_precision_are_refused() {
    let mut w = FileWriter::new();
    let le = ByteOrder::Little;
    let mut write = |values: NumericValues<'_>, precision, offset| {
        w.write_dataset_with_precision("d", values, le, precision, offset, &[1])
            .map(|_| ())
    };
    for (value, precision) in [(16, 5), (-17, 5), (1, 1), (i8::MAX, 7)] {
        let err = write(NumericValues::I8(&[value]), precision, 0).unwrap_err();
        assert!(matches!(err, OxiH5Error::Format(_)), "{err}");
    }
    assert!(write(NumericValues::U16(&[4096]), 12, 0).is_err());
    assert!(write(NumericValues::F32(&[1.0]), 16, 0).is_err());
    for (precision, offset) in [(0, 0), (33, 0), (20, 13), (u32::MAX, 1), (7, 8), (15, 0)] {
        assert!(write(NumericValues::U32(&[0]), precision, offset).is_err());
    }
    // Nothing of that was added, so the name is free.
    write(NumericValues::I8(&[-16]), 5, 3).unwrap();
}

fn small_writer() -> FileWriter {
    let mut w = FileWriter::new();
    w.write_dataset_i32("ints", &(0..40).collect::<Vec<_>>(), &[40])
        .unwrap();
    w.write_dataset_f64("floats", &[0.5; 40], &[40]).unwrap();
    w.write_dataset_bool("flags", &[true; 40]).unwrap();
    w.create_fixed_string_dataset("names", 4, &["a"; 40])
        .unwrap();
    let half = NumericValues::F16(&[0.5; 40]);
    w.write_dataset_numeric("half", half, ByteOrder::Little, &[40])
        .unwrap();
    w.write_dataset_i32("one", &[1], &[]).unwrap();
    w
}

#[test]
fn filters_that_do_not_suit_are_refused_and_leave_no_trace() {
    let mut w = small_writer();
    let before = w.build_to_vec().unwrap();
    let auto = ScaleOffset::IntegerAuto;
    let digits = ScaleOffset::DecimalDigits;
    for (path, mode) in [
        ("ints", digits(2)),
        ("ints", ScaleOffset::IntegerBits(33)),
        ("ints", ScaleOffset::IntegerBits(0)),
        ("floats", auto),
        ("floats", digits(400)),
        ("flags", auto),
        ("names", auto),
        ("half", digits(1)),
        ("one", auto),
    ] {
        let err = w.set_scaleoffset(path, mode).unwrap_err();
        assert!(
            matches!(err, OxiH5Error::Format(_)),
            "{path} {mode:?}: {err}"
        );
    }
    assert!(matches!(
        w.set_scaleoffset("none", auto),
        Err(OxiH5Error::NotFound(_))
    ));
    assert!(w.set_nbit("one").is_err());
    assert!(w.set_nbit("none").is_err());
    assert_eq!(w.build_to_vec().unwrap(), before);

    w.set_nbit("ints").unwrap();
    w.set_scaleoffset("floats", digits(3)).unwrap();
    let before = w.build_to_vec().unwrap();
    assert!(w.set_scaleoffset("ints", auto).is_err());
    assert!(w.set_nbit("floats").is_err());
    assert_eq!(w.build_to_vec().unwrap(), before);

    // A compact dataset has no chunks.
    w.write_dataset_i32("compact", &[1, 2], &[2]).unwrap();
    w.set_compact("compact").unwrap();
    assert!(w.set_deflate("compact", 1).is_err());
    assert!(w.set_max_shape("compact", &[None]).is_err());
}

#[cfg(not(feature = "szip"))]
#[test]
fn szip_needs_its_feature() {
    let mut w = small_writer();
    let err = w
        .set_szip("ints", SzipCoding::NearestNeighbor, 8)
        .unwrap_err();
    assert!(matches!(err, OxiH5Error::UnsupportedFilter(_)), "{err}");
}

#[cfg(feature = "szip")]
#[test]
fn szip_refuses_what_libhdf5_cannot_store() {
    let mut w = small_writer();
    let nn = SzipCoding::NearestNeighbor;
    for (path, block) in [("ints", 7), ("ints", 0), ("ints", 34), ("names", 8)] {
        assert!(w.set_szip(path, nn, block).is_err(), "{path} {block}");
    }
    w.set_szip("ints", nn, 8).unwrap();
    // Chunks smaller than a block.
    assert!(w.set_chunking("ints", &[7]).is_err());
    assert!(w.set_deflate("ints", 6).is_err());
    assert!(w.set_nbit("ints").is_err());
    assert!(w.set_scaleoffset("ints", ScaleOffset::IntegerAuto).is_err());
    w.set_szip("flags", nn, 8).unwrap();
    w.set_chunking("ints", &[8]).unwrap();

    // Of the structured types, it takes those made of numbers.
    let names = write_structured(&mut w, "x");
    let mut taken = Vec::new();
    for (name, data) in &names {
        w.set_chunking(name, &[4]).unwrap();
        if w.set_szip(name, nn, 4).is_ok() {
            taken.push((name, data));
        }
    }
    let bytes = w.build_to_vec().unwrap();
    let f = File::open_from_bytes(&bytes).unwrap();
    for (name, data) in &taken {
        assert_eq!(&&f.dataset(name).unwrap().data, data, "{name}");
    }
    let taken: Vec<&str> = taken.iter().map(|(name, _)| &name[2..]).collect();
    assert_eq!(taken, ["array", "bitfield", "bool"]);
}

/// netCDF4 brings a libhdf5 with szip. It reads the file, and writes the same.
#[cfg(feature = "szip")]
const COMPARE_SZIP: &str = r#"
import sys, h5py, netCDF4, numpy as np
if not netCDF4.__has_szip_support__: raise ImportError('netCDF4 without szip')
ours, ref = netCDF4.Dataset(sys.argv[1]), netCDF4.Dataset(sys.argv[2], 'w')
ours.set_auto_mask(False)
for name, v in ours.variables.items():
    want = (100 + np.arange(v.size) * 7 % 23).reshape(v.shape)
    if name.startswith('noise'): want = (np.arange(v.size, dtype='u8') * 2654435761 % 4294967291).reshape(v.shape)
    np.testing.assert_array_equal(v[...], want.astype(v.dtype), name)
    if name.endswith('_other'): continue
    dims = [f'{name}_{i}' for i in range(v.ndim)]
    for dim, n in zip(dims, v.shape): ref.createDimension(dim, n)
    _, _, coding, ppb = name.split('_')[:4]
    r = ref.createVariable(name, v.dtype.newbyteorder('='), dims, compression='szip', szip_coding=coding,
                           szip_pixels_per_block=int(ppb), chunksizes=v.chunking(), endian=v.endian(), fill_value=False)
    r[...] = want
ref.close()
a, b = h5py.File(sys.argv[1]), h5py.File(sys.argv[2])
chunks = skipped = 0
for name in a:
    d = a[name]
    p = d.id.get_create_plist()
    if name.endswith('_other'): continue
    r = b[name]
    q = r.id.get_create_plist()
    assert p.get_filter(0)[:3] == q.get_filter(0)[:3], (name, p.get_filter(0), q.get_filter(0))
    for i in range(d.id.get_num_chunks()):
        at = d.id.get_chunk_info(i).chunk_offset
        x, y = d.id.read_direct_chunk(at), r.id.read_direct_chunk(at)
        # netCDF has another fill value beyond the edge.
        inside = all(o + c <= n for o, c, n in zip(at, d.chunks, d.shape))
        if inside: assert x == y, (name, at)
        chunks += inside
        skipped += x[0]
print(chunks, 'chunks the same,', skipped, 'stored without szip')
assert skipped
"#;

#[cfg(feature = "szip")]
#[test]
fn szip_is_what_libhdf5_writes() {
    let file = TempFile::new("szip");
    let shapes: [(&[usize], &[usize]); 5] = [
        (&[100], &[40]),
        (&[64], &[64]),
        (&[20, 35], &[8, 16]),
        (&[9, 7, 30], &[4, 3, 20]),
        // Lines shorter than a block.
        (&[50, 3], &[20, 2]),
    ];
    let mut w = FileWriter::new();
    let mut names = Vec::new();
    for (coding, tag) in [
        (SzipCoding::NearestNeighbor, "nn"),
        (SzipCoding::EntropyCoding, "ec"),
    ] {
        for (s, (shape, chunk)) in shapes.iter().enumerate() {
            for (k, kind) in ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "f4", "f8"]
                .iter()
                .enumerate()
            {
                for order in ORDERS {
                    // Single bytes have no order, but the type message does.
                    if order == ByteOrder::Big && kind.ends_with('1') {
                        continue;
                    }
                    let block = [8, 16, 32, 10][(s + k) % 4];
                    let name = format!("{kind}{order:?}_{s}_{tag}_{block}");
                    write_numbers(&mut w, &name, kind, order, shape);
                    w.set_chunking(&name, chunk).unwrap();
                    w.set_szip(&name, coding, block).expect(&name);
                    names.push(name);
                    let name = format!("{kind}{order:?}_{s}_{tag}_other");
                    write_numbers(&mut w, &name, kind, order, shape);
                    w.set_chunking(&name, chunk).unwrap();
                    w.set_szip(&name, coding, block).expect(&name);
                    w.set_shuffle(&name).unwrap();
                    w.set_fletcher32(&name).unwrap();
                    names.push(name);
                }
            }
        }
    }
    let noise: Vec<u32> = (0..64u64)
        .map(|i| (i * 2_654_435_761 % 4_294_967_291) as u32)
        .collect();
    w.write_dataset_u32("noise_0_nn_8", &noise, &[64]).unwrap();
    w.set_szip("noise_0_nn_8", SzipCoding::NearestNeighbor, 8)
        .unwrap();
    w.build(&file.0).unwrap();

    let f = File::open(&file.0).unwrap();
    for name in &names {
        let got = f.dataset(name).expect(name).to_f64_vec_lossy();
        let want: Vec<f64> = (0..got.len()).map(|i| number(i).into()).collect();
        assert_eq!(got, want, "{name}");
    }
    assert_eq!(f.chunk_locations("noise_0_nn_8").unwrap()[0].filter_mask, 1);
    assert_eq!(f.dataset("noise_0_nn_8").unwrap().as_u32().unwrap(), noise);
    python(COMPARE_SZIP, &file.0);
}

/// A chunk's part outside the dataset is only seen once the dataset grows.
#[test]
fn edge_chunks_end_in_the_fill_value() {
    let file = TempFile::new("edge");
    let mut w = FileWriter::new();
    for (s, (shape, chunk)) in SHAPES.iter().enumerate() {
        for kind in ["i2", "f8"] {
            for order in ORDERS {
                for fill in [None, Some(42)] {
                    let name = format!("{kind}_{order:?}_{s}_{fill:?}");
                    write_numbers(&mut w, &name, kind, order, shape);
                    w.set_chunking(&name, chunk).unwrap();
                    if let Some(fill) = fill {
                        set_fill(&mut w, &name, kind, fill);
                    }
                }
            }
        }
    }
    w.build(&file.0).unwrap();
    python(COMPARE, &file.0);
}

#[test]
fn h5py_resizes_and_writes_what_can_grow() {
    let file = TempFile::new("resize");
    let mut w = FileWriter::new();
    type SetFilters = fn(&mut FileWriter, &str);
    let filters: [(&str, SetFilters); 5] = [
        ("none", |_, _| {}),
        ("deflate", |w, name| {
            w.set_shuffle(name).unwrap();
            w.set_deflate(name, 4).unwrap();
            w.set_fletcher32(name).unwrap();
        }),
        ("scaleoffset", |w, name| {
            w.set_scaleoffset(name, ScaleOffset::IntegerAuto).unwrap();
        }),
        ("nbit", |w, name| w.set_nbit(name).unwrap()),
        ("before", |_, _| {}),
    ];
    for (filter, set) in filters {
        for (s, (shape, chunk, max)) in [
            (&[10][..], &[4][..], &[None][..]),
            (&[0], &[16], &[None]),
            // More than one node of the chunk index, both ways.
            (&[100], &[1], &[None]),
            (&[9, 17], &[1, 2], &[None, None]),
            (&[5, 7], &[2, 9], &[None, Some(20)]),
            (&[5, 0], &[2, 3], &[Some(30), None]),
            (&[3, 4, 5], &[2, 3, 2], &[None, Some(4), None]),
        ]
        .into_iter()
        .enumerate()
        {
            let name = format!("{filter}_{s}");
            let n: usize = shape.iter().product();
            let values: Vec<i16> = (0..n).map(|i| number(i).into()).collect();
            let values = NumericValues::I16(&values);
            let le = ByteOrder::Little;
            if filter == "nbit" {
                w.write_dataset_with_precision(&name, values, le, 12, 2, shape)
                    .unwrap();
            } else {
                w.write_dataset_numeric(&name, values, le, shape).unwrap();
                w.set_fill_value_i16(&name, 55).unwrap();
            }
            w.set_max_shape(&name, max).expect(&name);
            w.set_chunking(&name, chunk).expect(&name);
            set(&mut w, &name);
        }
    }
    w.build(&file.0).unwrap();
    let f = File::open(&file.0).unwrap();
    let limits = f.dataset_info("none_4").unwrap();
    assert_eq!(limits.max_dims(), Some(&[u64::MAX, 20][..]));
    drop(f);

    let script = r#"
import sys, h5py, numpy as np
limits = [(None,), (None,), (None,), (None, None), (None, 20), (30, None), (None, 4, None)]
fill = lambda name: 0 if name.startswith('nbit') else 55
with h5py.File(sys.argv[1], 'r+') as f:
    for name, d in f.items():
        old = d.shape
        assert d.maxshape == limits[int(name[-1])], (name, d.maxshape)
        numbers = (100 + np.arange(d.size) * 7 % 23).reshape(old)
        np.testing.assert_array_equal(d[()], numbers, name)
        new = tuple(m if m else n * 3 + 5 for n, m in zip(old, d.maxshape))
        d.resize(new)
        want = np.full(new, fill(name), d.dtype)
        want[tuple(slice(n) for n in old)] = numbers
        np.testing.assert_array_equal(d[()], want, name)
        # Everywhere, across old and new chunks.
        want[...] = (np.arange(want.size) % 90).reshape(new)
        d[...] = want
        for axis, m in enumerate(d.maxshape):
            if m is not None:
                try: d.resize(m + 1, axis)
                except Exception: pass
                else: raise AssertionError((name, 'grew over its maximum'))
with h5py.File(sys.argv[1], 'r') as f:
    for name, d in f.items():
        np.testing.assert_array_equal(d[()], (np.arange(d.size) % 90).reshape(d.shape), name)
    print(len(f), 'datasets grown')
"#;
    if python(script, &file.0) {
        let f = File::open(&file.0).unwrap();
        for name in f.dataset_names().unwrap() {
            let got = f.dataset(&name).unwrap().as_i16().unwrap();
            let want: Vec<i16> = (0..got.len()).map(|i| (i % 90) as i16).collect();
            assert_eq!(got, want, "{name}");
        }
    }
}

#[test]
fn a_maximum_shape_that_cannot_be_is_refused() {
    let mut w = FileWriter::new();
    w.write_dataset_i32("d", &[0; 12], &[3, 4]).unwrap();
    w.write_dataset_i32("scalar", &[0], &[]).unwrap();
    w.write_dataset_i32("compact", &[0], &[1]).unwrap();
    w.set_compact("compact").unwrap();
    let before = w.build_to_vec().unwrap();
    for (path, max) in [
        ("d", &[None][..]),
        ("d", &[None, None, None]),
        ("d", &[Some(2), None]),
        ("d", &[Some(usize::MAX), None]),
        ("scalar", &[]),
        ("compact", &[None]),
        ("none", &[None]),
    ] {
        assert!(w.set_max_shape(path, max).is_err(), "{path} {max:?}");
    }
    assert_eq!(w.build_to_vec().unwrap(), before);

    // A chunk may be as large as the maximum, and the maximum not smaller.
    assert!(w.set_chunking("d", &[3, 5]).is_err());
    w.set_max_shape("d", &[None, Some(6)]).unwrap();
    assert!(w.set_chunking("d", &[3, 7]).is_err());
    w.set_chunking("d", &[100, 6]).unwrap();
    assert!(w.set_max_shape("d", &[None, Some(5)]).is_err());
    w.build_to_vec().unwrap();
}

/// The limit of an unlimited first dimension is the one that
/// `create_dataset_unlimited` always wrote.
#[test]
fn both_ways_to_an_unlimited_dimension_write_the_same() {
    let dtype = oxih5::Dtype::Int {
        size: 4,
        signed: true,
        order: ByteOrder::Little,
    };
    let values: Vec<i32> = (0..15).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut old = FileWriter::new();
    old.create_dataset_unlimited("d", &[5, 3], &[2, 2], &dtype, &raw)
        .unwrap();
    let mut new = FileWriter::new();
    new.write_dataset_i32("d", &values, &[5, 3]).unwrap();
    new.set_max_shape("d", &[None, Some(3)]).unwrap();
    new.set_chunking("d", &[2, 2]).unwrap();
    assert_eq!(old.build_to_vec().unwrap(), new.build_to_vec().unwrap());
}

/// h5py reads the fill value of a dataset of ours, and we the attributes of
/// h5py, as the numbers that they are.
#[test]
fn fill_values_and_attributes_of_reduced_precision() {
    let tmp = TempFile::new("reduced_fill");
    let mut w = FileWriter::new();
    for order in ORDERS {
        let name = format!("{order:?}");
        let values = NumericValues::I16(&[5, -5]);
        w.write_dataset_with_precision(&name, values, order, 12, 2, &[2])
            .unwrap();
        w.set_max_shape(&name, &[None]).unwrap();
        w.set_chunking(&name, &[2]).unwrap();
        w.set_fill_value(&name, &(-9i64).into()).unwrap();
        assert!(w.set_fill_value(&name, &2048i64.into()).is_err());
    }
    w.build(&tmp.0).unwrap();
    let mut editor = oxih5::FileEditor::open(&tmp.0).unwrap();
    for order in ORDERS {
        editor.extend_dataset(&format!("{order:?}"), &[5]).unwrap();
    }
    let script = r#"
import sys, h5py, numpy as np
from h5py import h5a, h5s, h5t
with h5py.File(sys.argv[1], "r+") as f:
    for name in ("Little", "Big"):
        assert f[name][...].tolist() == [5, -5, -9, -9, -9], f[name][...]
        assert f[name].fillvalue == -9, f[name].fillvalue
        t = (h5t.STD_I16BE if name == "Big" else h5t.STD_I16LE).copy()
        t.set_precision(12); t.set_offset(2)
        a = h5a.create(f.id, name.encode(), t, h5s.create_simple((3,)))
        a.write(np.array([-1, 2047, -2048], "i2"))
"#;
    if !python(script, &tmp.0) {
        return;
    }
    let file = File::open(&tmp.0).unwrap();
    for order in ORDERS {
        let name = format!("{order:?}");
        let info = file.dataset_info(&name).unwrap();
        let nine = match order {
            ByteOrder::Little => (-9i16).to_le_bytes(),
            ByteOrder::Big => (-9i16).to_be_bytes(),
        };
        assert_eq!(info.fill_value(), Some(&nine[..]));
        let data = file.dataset(&name).unwrap();
        assert_eq!(data.as_i16().unwrap(), [5, -5, -9, -9, -9]);
        let attrs = file.root().unwrap().attrs().unwrap();
        let attr = attrs.iter().find(|a| a.name == name).unwrap();
        let bytes = [-1i16, 2047, -2048].map(|v| match order {
            ByteOrder::Little => v.to_le_bytes(),
            ByteOrder::Big => v.to_be_bytes(),
        });
        assert_eq!(attr.data, bytes.concat(), "{name}");
    }
}
