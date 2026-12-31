//! Writing values of every datatype, as datasets and as attributes.
//!
//! One table of cases ([`cases`]) covers each datatype class and each kind of
//! nesting.  Every case is written as a dataset and as an attribute, read back
//! with our own reader, and read by h5py value by value; the same file is then
//! opened for writing by h5py, which copies every object within the file and to
//! another file and reads the copies.
//!
//! The h5py checks skip when Python or h5py is missing.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use oxih5::{FileWriter, RegionSelection, Value, WriteValue};
use oxih5_core::{ByteOrder, Charset, CompoundField, Dtype, RefType};
use oxih5_format::values::decode_values;

const LE: ByteOrder = ByteOrder::Little;
const BE: ByteOrder = ByteOrder::Big;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// A file that is deleted at the end of the test, passed or failed.
struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        let pid = std::process::id();
        Self(std::env::temp_dir().join(format!("oxih5_structured_{pid}_{name}.h5")))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Definitions every script starts with.
const PRELUDE: &str = r#"
import signal, sys
signal.alarm(120)
import h5py, numpy as np

def plain(f, x):
    """A value as plain Python data, references resolved in `f`."""
    if isinstance(x, h5py.RegionReference):
        if not x:
            return None
        name = f[x].name
        assert h5py.h5r.get_name(x, f.id).decode() == name
        space = h5py.h5r.get_region(x, f.id)
        picked = f[name][x]
        if space.get_select_type() != h5py.h5s.SEL_NONE:
            assert space.get_select_npoints() == np.size(picked), (space.get_select_npoints(), picked)
        return (name, np.asarray(picked).ravel().tolist())
    if isinstance(x, h5py.Reference):
        return f[x].name if x else None
    if isinstance(x, h5py.Empty):
        return 'empty'
    if isinstance(x, np.ndarray):
        return plain(f, x[()]) if x.shape == () and x.dtype != object else (
            plain(f, x.item()) if x.shape == () else [plain(f, v) for v in x])
    if isinstance(x, np.void):
        return tuple(plain(f, x[n]) for n in x.dtype.names) if x.dtype.names else x.tobytes()
    if isinstance(x, bytes):
        return x.decode()
    return x.item() if isinstance(x, np.generic) else x

def same(what, got, want):
    assert repr(got) == repr(want), f'{what}: got {got!r}, want {want!r}'
"#;

/// Run a script on `path` (its `sys.argv[1]`); skip without Python or h5py.
fn h5py_check(path: &Path, script: &str) {
    let output = std::process::Command::new("python3")
        .arg("-c")
        .arg(format!("{PRELUDE}\n{script}"))
        .arg(path)
        .output();
    let Ok(out) = output else {
        eprintln!("python3 not found: h5py check skipped");
        return;
    };
    let stderr = String::from_utf8_lossy(&out.stderr);
    if stderr.contains("ModuleNotFoundError") {
        eprintln!("h5py not available: check skipped");
        return;
    }
    assert!(
        out.status.success(),
        "h5py check failed:\n{}\n{stderr}",
        String::from_utf8_lossy(&out.stdout)
    );
}

fn int(size: usize, signed: bool, order: ByteOrder) -> Dtype {
    Dtype::Int {
        size,
        signed,
        order,
    }
}

fn float(size: usize, order: ByteOrder) -> Dtype {
    Dtype::Float { size, order }
}

fn text(fixed_len: Option<usize>, charset: Charset) -> Dtype {
    Dtype::String { fixed_len, charset }
}

fn vlen(base: Dtype) -> Dtype {
    Dtype::VarLen {
        base: Box::new(base),
    }
}

fn array(base: Dtype, dims: &[usize]) -> Dtype {
    Dtype::Array {
        base: Box::new(base),
        dims: dims.to_vec(),
    }
}

/// A compound from (name, offset, type) and its total size.
fn compound(fields: &[(&str, usize, Dtype)], size: usize) -> Dtype {
    Dtype::Compound {
        fields: fields
            .iter()
            .map(|(name, offset, dtype)| CompoundField {
                name: name.to_string(),
                offset: *offset,
                dtype: dtype.clone(),
            })
            .collect(),
        size,
    }
}

fn enumeration(base: Dtype, members: &[(&str, i64)]) -> Dtype {
    Dtype::Enum {
        base: Box::new(base),
        members: members.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
    }
}

fn object_ref() -> Dtype {
    Dtype::Reference {
        ref_type: RefType::Object,
    }
}

fn region_ref() -> Dtype {
    Dtype::Reference {
        ref_type: RefType::Region,
    }
}

fn seq<T: Into<WriteValue>>(items: impl IntoIterator<Item = T>) -> WriteValue {
    WriteValue::Sequence(items.into_iter().map(Into::into).collect())
}

fn row(fields: &[(&str, WriteValue)]) -> WriteValue {
    let fields = fields.iter().map(|(n, v)| (n.to_string(), v.clone()));
    WriteValue::Compound(fields.collect())
}

fn to(path: &str) -> WriteValue {
    WriteValue::ObjectRef(path.to_string())
}

fn blocks(path: &str, slabs: &[(u64, u64)]) -> WriteValue {
    WriteValue::RegionRef {
        path: path.to_string(),
        selection: RegionSelection::Hyperslab(slabs.to_vec()),
    }
}

fn points(path: &str, points: &[&[u64]]) -> WriteValue {
    WriteValue::RegionRef {
        path: path.to_string(),
        selection: RegionSelection::Points(points.iter().map(|p| p.to_vec()).collect()),
    }
}

// ---------------------------------------------------------------------------
// The cases
// ---------------------------------------------------------------------------

struct Case {
    name: &'static str,
    dtype: Dtype,
    shape: Vec<usize>,
    values: Vec<WriteValue>,
    /// What `plain` makes of it, as Python source.
    python: &'static str,
}

fn case(
    name: &'static str,
    dtype: Dtype,
    shape: &[usize],
    values: Vec<WriteValue>,
    python: &'static str,
) -> Case {
    Case {
        name,
        dtype,
        shape: shape.to_vec(),
        values,
        python,
    }
}

/// Every datatype class, then every nesting of the ones that nest.
fn cases() -> Vec<Case> {
    let utf8 = || text(None, Charset::Utf8);
    let point = || compound(&[("x", 0, float(4, LE)), ("y", 4, float(4, BE))], 8);
    let xy = |x: f64, y: f64| row(&[("x", x.into()), ("y", y.into())]);
    let level = || enumeration(int(2, false, BE), &[("LOW", 1), ("HIGH", 60000)]);
    let boolean = || enumeration(int(1, true, LE), &[("FALSE", 0), ("TRUE", 1)]);
    let null = || WriteValue::NullRef;

    vec![
        // --- atomic classes ------------------------------------------------
        case("i8", int(1, true, LE), &[2], vec![(-128i8).into(), 127i8.into()], "[-128, 127]"),
        case("i16_be", int(2, true, BE), &[2], vec![(-2i16).into(), 300i16.into()], "[-2, 300]"),
        case("i32_2d", int(4, true, LE), &[2, 2], (0..4i32).map(Into::into).collect(), "[[0, 1], [2, 3]]"),
        case("u64", int(8, false, BE), &[1], vec![u64::MAX.into()], "[2**64 - 1]"),
        case("i64_scalar", int(8, true, LE), &[], vec![i64::MIN.into()], "-2**63"),
        case("f16", float(2, LE), &[2], vec![1.5f64.into(), (-2.0f64).into()], "[1.5, -2.0]"),
        case("f32_be", float(4, BE), &[1], vec![0.25f32.into()], "[0.25]"),
        case("f64_3d", float(8, LE), &[1, 2, 1], vec![0.1.into(), 1e300.into()], "[[[0.1], [1e300]]]"),
        case("fixed_ascii", text(Some(4), Charset::Ascii), &[3], vec!["abcd".into(), "".into(), "x".into()], "['abcd', '', 'x']"),
        case("fixed_utf8", text(Some(6), Charset::Utf8), &[2], vec!["é日".into(), "z".into()], "['é日', 'z']"),
        case("vlen_utf8", utf8(), &[2, 2], vec!["日本".into(), "".into(), "a".into(), "long enough to matter".into()], "[['日本', ''], ['a', 'long enough to matter']]"),
        case("vlen_ascii_scalar", text(None, Charset::Ascii), &[], vec!["one".into()], "'one'"),
        case("opaque", Dtype::Opaque { size: 3, tag: String::new() }, &[2], vec![WriteValue::Bytes(vec![1, 2, 3]), WriteValue::Bytes(vec![0, 0, 255])], "[b'\\1\\2\\3', b'\\0\\0\\xff']"),
        case("enum_u16_be", level(), &[3], vec![WriteValue::EnumName("HIGH".into()), WriteValue::Enum(1), WriteValue::Enum(60000)], "[60000, 1, 60000]"),
        case("enum_i64", enumeration(int(8, true, LE), &[("MIN", i64::MIN), ("ZERO", 0)]), &[1], vec![WriteValue::Enum(i64::MIN)], "[-2**63]"),
        case("enum_bool", boolean(), &[2], vec![WriteValue::EnumName("TRUE".into()), WriteValue::Enum(0)], "[True, False]"),
        case("object_refs", object_ref(), &[4], vec![to("/grid"), to("sub"), null(), to("/")], "['/grid', '/sub', None, '/']"),
        case("object_ref_deep", object_ref(), &[], vec![to("sub/line")], "'/sub/line'"),

        // --- region references ----------------------------------------------
        case("region_rank1", region_ref(), &[4], vec![
            blocks("sub/line", &[(2, 3)]),
            blocks("sub/line", &[(0, 1), (3, 2), (9, 1)]),
            points("sub/line", &[&[7], &[1]]),
            null(),
        ], "[('/sub/line', [2, 3, 4]), ('/sub/line', [0, 3, 4, 9]), ('/sub/line', [7, 1]), None]"),
        case("region_rank2", region_ref(), &[2, 2], vec![
            blocks("grid", &[(1, 2), (2, 2)]),
            blocks("grid", &[(0, 1), (0, 2), (0, 1), (4, 2), (3, 1), (0, 2), (3, 1), (4, 2)]),
            points("grid", &[&[0, 1], &[3, 5], &[2, 0]]),
            WriteValue::RegionRef { path: "/grid".into(), selection: RegionSelection::All },
        ], "[[('/grid', [8, 9, 14, 15]), ('/grid', [0, 1, 4, 5, 18, 19, 22, 23])], [('/grid', [1, 23, 12]), ('/grid', list(range(24)))]]"),
        case("region_rank3", region_ref(), &[3], vec![
            blocks("cube", &[(1, 1), (0, 2), (2, 2)]),
            blocks("cube", &[(0, 1), (0, 1), (0, 4), (1, 1), (2, 1), (1, 1)]),
            points("cube", &[&[1, 2, 3], &[0, 0, 0]]),
        ], "[('/cube', [14, 15, 18, 19]), ('/cube', [0, 1, 2, 3, 21]), ('/cube', [23, 0])]"),
        case("region_none", region_ref(), &[], vec![
            WriteValue::RegionRef { path: "grid".into(), selection: RegionSelection::None },
        ], "('/grid', [])"),

        // --- variable-length sequences ---------------------------------------
        case("vlen_i32", vlen(int(4, true, LE)), &[3], vec![seq([1, 2, 3]), seq::<i32>([]), seq([-4])], "[[1, 2, 3], [], [-4]]"),
        case("vlen_f64_2d", vlen(float(8, LE)), &[2, 1], vec![seq([0.5]), seq([1.5, 2.5])], "[[[0.5]], [[1.5, 2.5]]]"),
        case("vlen_bytes", vlen(int(1, false, LE)), &[1], vec![WriteValue::Bytes(vec![9, 0, 9])], "[[9, 0, 9]]"),
        case("vlen_of_vlen", vlen(vlen(int(2, true, LE))), &[2], vec![
            WriteValue::Sequence(vec![seq([1, 2]), seq::<i32>([]), seq([3])]),
            WriteValue::Sequence(vec![]),
        ], "[[[1, 2], [], [3]], []]"),
        case("vlen_of_strings", vlen(utf8()), &[2], vec![seq(["a", "", "ccc"]), seq(["é"])], "[['a', '', 'ccc'], ['é']]"),
        case("vlen_of_compound", vlen(point()), &[2], vec![WriteValue::Sequence(vec![xy(1.0, 2.0), xy(3.0, 4.0)]), WriteValue::Sequence(vec![])], "[[(1.0, 2.0), (3.0, 4.0)], []]"),
        case("vlen_of_array", vlen(array(int(4, true, LE), &[2])), &[1], vec![WriteValue::Sequence(vec![seq([1, 2]), seq([3, 4])])], "[[[1, 2], [3, 4]]]"),
        case("vlen_of_enum", vlen(enumeration(int(2, false, LE), &[("LOW", 1), ("HIGH", 60000)])), &[1], vec![WriteValue::Sequence(vec![WriteValue::Enum(1), WriteValue::Enum(60000)])], "[[1, 60000]]"),
        case("vlen_of_refs", vlen(object_ref()), &[2], vec![WriteValue::Sequence(vec![to("grid"), null(), to("sub/line")]), WriteValue::Sequence(vec![])], "[['/grid', None, '/sub/line'], []]"),
        case("vlen_of_regions", vlen(region_ref()), &[1], vec![WriteValue::Sequence(vec![blocks("sub/line", &[(1, 2)]), null()])], "[[('/sub/line', [1, 2]), None]]"),
        case("vlen_of_compound_of_vlen", vlen(compound(&[("s", 0, utf8()), ("r", 16, object_ref()), ("v", 24, vlen(int(4, true, LE)))], 40)), &[2], vec![
            WriteValue::Sequence(vec![
                row(&[("s", "in".into()), ("r", to("grid")), ("v", seq([1, 2]))]),
                row(&[("s", "".into()), ("r", null()), ("v", seq([3]))]),
            ]),
            WriteValue::Sequence(vec![row(&[("s", "é".into()), ("r", to("sub")), ("v", seq::<i32>([]))])]),
        ], "[[('in', '/grid', [1, 2]), ('', None, [3])], [('é', '/sub', [])]]"),

        // --- arrays ---------------------------------------------------------
        case("array_2d", array(int(2, true, LE), &[2, 3]), &[2], vec![seq(0..6), seq(6..12)], "[[[0, 1, 2], [3, 4, 5]], [[6, 7, 8], [9, 10, 11]]]"),
        case("array_of_compound", array(point(), &[2]), &[1], vec![WriteValue::Sequence(vec![xy(1.0, 2.0), xy(3.0, 4.0)])], "[[(1.0, 2.0), (3.0, 4.0)]]"),
        case("array_of_vlen", array(vlen(int(4, true, LE)), &[2]), &[2], vec![
            WriteValue::Sequence(vec![seq([1]), seq([2, 3])]),
            WriteValue::Sequence(vec![seq::<i32>([]), seq([4])]),
        ], "[[[1], [2, 3]], [[], [4]]]"),
        case("array_of_strings", array(utf8(), &[2]), &[1], vec![seq(["p", "qq"])], "[['p', 'qq']]"),
        case("array_of_fixed", array(text(Some(2), Charset::Ascii), &[2]), &[1], vec![seq(["p", "qq"])], "[['p', 'qq']]"),
        case("array_of_refs", array(object_ref(), &[2]), &[1], vec![WriteValue::Sequence(vec![to("grid"), null()])], "[['/grid', None]]"),
        case("array_of_regions", array(region_ref(), &[2]), &[1], vec![WriteValue::Sequence(vec![blocks("sub/line", &[(0, 2)]), points("grid", &[&[1, 1]])])], "[[('/sub/line', [0, 1]), ('/grid', [7])]]"),
        case("array_of_bool", array(boolean(), &[3]), &[1], vec![WriteValue::Sequence(vec![WriteValue::Enum(1), WriteValue::Enum(0), WriteValue::Enum(1)])], "[[True, False, True]]"),

        // --- compounds ------------------------------------------------------
        case("compound_padded", compound(&[("a", 2, int(4, true, LE)), ("b", 8, float(8, LE))], 24), &[2], vec![
            row(&[("a", 1.into()), ("b", 0.5.into())]),
            // Fields may come in any order.
            row(&[("b", 1.5.into()), ("a", 2.into())]),
        ], "[(1, 0.5), (2, 1.5)]"),
        case("compound_scalar", point(), &[], vec![xy(1.0, 2.0)], "(1.0, 2.0)"),
        case("compound_atoms", compound(&[
            ("s", 0, text(Some(5), Charset::Utf8)),
            ("o", 5, Dtype::Opaque { size: 2, tag: String::new() }),
            ("e", 7, level()),
            ("t", 9, boolean()),
        ], 10), &[1], vec![row(&[
            ("s", "né".into()),
            ("o", WriteValue::Bytes(vec![1, 2])),
            ("e", WriteValue::EnumName("HIGH".into())),
            ("t", WriteValue::Enum(1)),
        ])], "[('né', b'\\1\\2', 60000, True)]"),
        case("compound_deep", compound(&[
            ("id", 0, int(1, false, LE)),
            ("mid", 4, compound(&[("p", 0, point()), ("ps", 8, array(point(), &[2]))], 24)),
        ], 28), &[1], vec![row(&[
            ("id", 7u8.into()),
            ("mid", row(&[("p", xy(1.0, 2.0)), ("ps", WriteValue::Sequence(vec![xy(3.0, 4.0), xy(5.0, 6.0)]))])),
        ])], "[(7, ((1.0, 2.0), [(3.0, 4.0), (5.0, 6.0)]))]"),
        case("compound_of_vlen", compound(&[
            ("n", 0, int(4, true, LE)),
            ("s", 8, utf8()),
            ("v", 24, vlen(float(8, LE))),
            ("vs", 40, vlen(utf8())),
        ], 56), &[2], vec![
            row(&[("n", 1.into()), ("s", "one".into()), ("v", seq([0.5, 1.5])), ("vs", seq(["x", "yy"]))]),
            row(&[("n", 2.into()), ("s", "".into()), ("v", seq([2.5])), ("vs", seq::<&str>([]))]),
        ], "[(1, 'one', [0.5, 1.5], ['x', 'yy']), (2, '', [2.5], [])]"),
        case("compound_of_refs", compound(&[
            ("o", 0, object_ref()),
            ("r", 8, region_ref()),
            ("rs", 20, array(region_ref(), &[2])),
        ], 44), &[2], vec![
            row(&[("o", to("cube")), ("r", blocks("grid", &[(3, 1), (0, 2)])), ("rs", WriteValue::Sequence(vec![points("sub/line", &[&[5]]), null()]))]),
            row(&[("o", null()), ("r", null()), ("rs", WriteValue::Sequence(vec![null(), blocks("sub/line", &[(8, 2)])]))]),
        ], "[('/cube', ('/grid', [18, 19]), [('/sub/line', [5]), None]), (None, None, [None, ('/sub/line', [8, 9])])]"),

        // --- shapes without elements ------------------------------------------
        case("zero_i32", int(4, true, LE), &[0], vec![], "[]"),
        case("zero_compound", compound(&[("s", 0, utf8())], 16), &[0], vec![], "[]"),
        case("zero_vlen_2d", vlen(int(4, true, LE)), &[2, 0], vec![], "[[], []]"),
        case("zero_refs", region_ref(), &[0], vec![], "[]"),
    ]
}

/// What every reference in the cases points to.
fn write_targets(w: &mut FileWriter) {
    let numbers = |n: i32| (0..n).collect::<Vec<i32>>();
    w.write_dataset_i32("sub/line", &numbers(10), &[10])
        .unwrap();
    w.write_dataset_i32("grid", &numbers(24), &[4, 6]).unwrap();
    w.write_dataset_i32("cube", &numbers(24), &[2, 3, 4])
        .unwrap();
}

fn write_cases(path: &Path, cases: &[Case]) {
    let mut w = FileWriter::new();
    w.create_group("attrs").unwrap();
    // Before the targets exist: references are resolved when the file is built.
    for c in cases {
        w.create_dataset_from_values(&format!("data/{}", c.name), &c.dtype, &c.shape, &c.values)
            .unwrap_or_else(|e| panic!("dataset {}: {e}", c.name));
    }
    write_targets(&mut w);
    for (i, c) in cases.iter().enumerate() {
        // On a group, on a dataset and on the root in turn.
        let owner = ["attrs", "grid", "/"][i % 3];
        w.write_attr_values(owner, c.name, &c.dtype, &c.shape, &c.values)
            .unwrap_or_else(|e| panic!("attribute {}: {e}", c.name));
    }
    w.build(path).expect("build");
}

// ---------------------------------------------------------------------------
// Our own reader
// ---------------------------------------------------------------------------

/// Compare what was read with what was written.
fn assert_value(
    addrs: &HashMap<&str, u64>,
    got: &Value,
    dtype: &Dtype,
    want: &WriteValue,
    at: &str,
) {
    match (got, want, dtype) {
        (Value::Int(g), WriteValue::Int(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Uint(g), WriteValue::Uint(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Float(g), WriteValue::Float(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Str(g), WriteValue::Str(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Opaque(g), WriteValue::Bytes(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Bitfield(g), WriteValue::Uint(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Enum(g), WriteValue::Enum(w), _) => assert_eq!(g, w, "{at}"),
        (Value::Enum(g), WriteValue::EnumName(name), Dtype::Enum { members, .. }) => {
            assert!(members.iter().any(|(n, v)| n == name && v == g), "{at}");
        }
        (Value::ObjectRef(g), WriteValue::ObjectRef(path), _) => {
            assert_eq!(*g, addrs[path.trim_matches('/')], "{at}");
        }
        (Value::ObjectRef(g), WriteValue::NullRef, _) => assert_eq!(*g, 0, "{at}"),
        (
            Value::RegionRef {
                dataset_addr,
                selection,
            },
            WriteValue::NullRef,
            _,
        ) => {
            assert_eq!(
                (*dataset_addr, selection),
                (0, &RegionSelection::None),
                "{at}"
            );
        }
        (
            Value::RegionRef {
                dataset_addr,
                selection,
            },
            WriteValue::RegionRef {
                path,
                selection: wanted,
            },
            _,
        ) => {
            assert_eq!(*dataset_addr, addrs[path.trim_matches('/')], "{at}");
            assert_eq!(selection, wanted, "{at}");
        }
        (Value::Sequence(g), WriteValue::Bytes(w), _) => {
            let w: Vec<Value> = w.iter().map(|&b| Value::Uint(b.into())).collect();
            assert_eq!(g, &w, "{at}");
        }
        (
            Value::Sequence(g),
            WriteValue::Sequence(w),
            Dtype::VarLen { base } | Dtype::Array { base, .. },
        ) => {
            assert_eq!(g.len(), w.len(), "{at}");
            for (i, (g, w)) in g.iter().zip(w).enumerate() {
                assert_value(addrs, g, base, w, &format!("{at}[{i}]"));
            }
        }
        (Value::Compound(g), WriteValue::Compound(w), Dtype::Compound { fields, .. }) => {
            assert_eq!(g.len(), w.len(), "{at}");
            for ((name, g), field) in g.iter().zip(fields) {
                let (_, w) = w.iter().find(|(n, _)| n == name).expect("field");
                assert_value(addrs, g, &field.dtype, w, &format!("{at}.{name}"));
            }
        }
        // Small signed literals stand for unsigned numbers and the reverse.
        (Value::Int(g), WriteValue::Uint(w), _) => assert_eq!(u64::try_from(*g), Ok(*w), "{at}"),
        (Value::Uint(g), WriteValue::Int(w), _) => assert_eq!(i64::try_from(*g), Ok(*w), "{at}"),
        _ => panic!("{at}: read {got:?} for {want:?}"),
    }
}

fn check_elements(image: &[u8], addrs: &HashMap<&str, u64>, dtype: &Dtype, data: &[u8], c: &Case) {
    assert_eq!(dtype, &c.dtype, "{}", c.name);
    let values = decode_values(image, data, dtype).unwrap_or_else(|e| panic!("{}: {e}", c.name));
    assert_eq!(values.len(), c.values.len(), "{}", c.name);
    for (i, (got, want)) in values.iter().zip(&c.values).enumerate() {
        assert_value(addrs, got, dtype, want, &format!("{}[{i}]", c.name));
    }
}

#[test]
fn every_datatype_round_trips_through_our_reader() {
    let tmp = TempFile::new("round_trip");
    let cases = cases();
    write_cases(&tmp.0, &cases);
    let image = std::fs::read(&tmp.0).unwrap();
    let file = oxih5::open(&tmp.0).unwrap();

    // Object header addresses, taken from an object reference to each target.
    let refs = file.dataset("data/object_refs").unwrap().data;
    let deep = file.dataset("data/object_ref_deep").unwrap().data;
    let word = |raw: &[u8], i: usize| u64::from_le_bytes(raw[i * 8..i * 8 + 8].try_into().unwrap());
    let cube = file.dataset("data/compound_of_refs").unwrap().data;
    let addrs = HashMap::from([
        ("grid", word(&refs, 0)),
        ("sub", word(&refs, 1)),
        ("", word(&refs, 3)),
        ("sub/line", word(&deep, 0)),
        ("cube", word(&cube, 0)),
    ]);
    for path in ["grid", "sub/line", "cube"] {
        let by_addr = file.dataset_at(addrs[path]).unwrap();
        assert_eq!(by_addr.data, file.dataset(path).unwrap().data, "{path}");
    }

    for (i, c) in cases.iter().enumerate() {
        let ds = file.dataset(&format!("data/{}", c.name)).unwrap();
        assert_eq!(ds.shape, c.shape, "{}", c.name);
        check_elements(&image, &addrs, &ds.dtype, &ds.data, c);
        let values = decode_values(&image, &ds.data, &ds.dtype).unwrap();
        let read = file.dataset_values(&format!("data/{}", c.name)).unwrap();
        // Debug text, since NaN differs from itself.
        assert_eq!(format!("{read:?}"), format!("{values:?}"), "{}", c.name);

        let attrs = file.attrs_of(addrs.get(["", "grid", ""][i % 3]).copied().unwrap());
        let attrs = if i % 3 == 0 {
            file.group("attrs").unwrap().attrs()
        } else {
            attrs
        }
        .unwrap();
        let attr = attrs.iter().find(|a| a.name == c.name).expect(c.name);
        check_elements(&image, &addrs, &attr.dtype, &attr.data, c);
    }
}

// ---------------------------------------------------------------------------
// h5py
// ---------------------------------------------------------------------------

/// The cases as a Python dictionary of name to (owner of the attribute, value).
fn python_table(cases: &[Case]) -> String {
    let mut out = String::from("WANT = {\n");
    for (i, c) in cases.iter().enumerate() {
        let owner = ["attrs", "grid", "/"][i % 3];
        let shape = c.shape.iter().map(|d| format!("{d},")).collect::<String>();
        out += &format!("  '{}': ('{owner}', ({shape}), {}),\n", c.name, c.python);
    }
    out + "}\n"
}

#[test]
fn h5py_reads_every_datatype_by_value() {
    let tmp = TempFile::new("h5py_read");
    let cases = cases();
    write_cases(&tmp.0, &cases);
    let script = python_table(&cases)
        + r#"
with h5py.File(sys.argv[1], 'r') as f:
    assert sorted(f['data']) == sorted(WANT)
    for name, (owner, shape, want) in WANT.items():
        ds = f['data/' + name]
        assert ds.shape == shape, (name, ds.shape)
        same('dataset ' + name, plain(f, ds[()]), want)
        attrs = f[owner].attrs
        assert name in attrs
        assert attrs.get_id(name).shape == shape, name
        same('attribute ' + name, plain(f, attrs[name]), want)
        assert attrs.get_id(name).dtype == ds.dtype, name

    d = lambda name: f['data/' + name].dtype
    assert d('i16_be') == np.dtype('>i2') and d('u64') == np.dtype('>u8')
    assert d('f16') == np.dtype('<f2') and d('f32_be') == np.dtype('>f4')
    assert h5py.check_string_dtype(d('fixed_ascii')) == ('ascii', 4)
    assert h5py.check_string_dtype(d('fixed_utf8')) == ('utf-8', 6)
    assert h5py.check_string_dtype(d('vlen_utf8')) == ('utf-8', None)
    assert h5py.check_string_dtype(d('vlen_ascii_scalar')) == ('ascii', None)
    assert h5py.check_enum_dtype(d('enum_u16_be')) == {'LOW': 1, 'HIGH': 60000}
    assert d('enum_u16_be') == np.dtype('>u2')
    assert d('enum_bool') == np.dtype(bool)
    assert h5py.check_ref_dtype(d('object_refs')) is h5py.Reference
    assert h5py.check_ref_dtype(d('region_rank1')) is h5py.RegionReference
    assert h5py.check_vlen_dtype(d('vlen_f64_2d')) == np.dtype('<f8')
    p = d('compound_padded')
    assert p.itemsize == 24 and p.fields['a'][1] == 2 and p.fields['b'][1] == 8
    assert f['data/opaque'].id.get_type().get_tag() == b''
    assert d('array_2d') == np.dtype(('<i2', (2, 3))) and f['data/array_2d'][()].shape == (2, 2, 3)

    # Field access, slices and single elements.
    same('field', plain(f, f['data/compound_of_vlen']['s']), ['one', ''])
    same('slice', plain(f, f['data/vlen_utf8'][1:, 1]), ['long enough to matter'])
    same('nested field', plain(f, f['data/compound_deep']['mid']['p']['y']), [2.0])

    # Bounds of a selection of several blocks.
    region = h5py.h5r.get_region(f['data/region_rank2'][0, 1], f.id)
    assert region.shape == (4, 6) and region.get_select_bounds() == ((0, 0), (3, 5))
    region = h5py.h5r.get_region(f['data/region_rank3'][2], f.id)
    assert region.get_select_type() == h5py.h5s.SEL_POINTS
    assert region.get_select_elem_pointlist().tolist() == [[1, 2, 3], [0, 0, 0]]
"#;
    h5py_check(&tmp.0, &script);
}

/// libhdf5 opens the file for writing, rewrites values in place, and copies
/// every object within the file and to another one.
#[test]
fn h5py_modifies_and_copies_the_file() {
    let tmp = TempFile::new("h5py_copy");
    let other = TempFile::new("h5py_copy_target");
    let cases = cases();
    write_cases(&tmp.0, &cases);
    let script = python_table(&cases)
        + &format!("OTHER = r'{}'\n", other.0.display())
        + r#"
with h5py.File(sys.argv[1], 'r+') as f:
    for name in WANT:
        f.copy('data/' + name, 'copy_' + name)
    f.copy('attrs', 'copied_attrs')
    f['data/vlen_utf8'][0, 1] = 'new'
    f['data/i32_2d'][0, 0] = 77
    f['data/compound_padded'][0] = (5, 5.5)
    ref = f['data/region_rank1']
    ref[3] = f['sub/line'].regionref[0:2]
    f['attrs'].attrs['added'] = 'by h5py'
    f['attrs'].attrs.modify('i8', np.array([5, 6], 'i1'))
    f['data'].create_dataset('added', data=['x'] * 500, dtype=h5py.string_dtype())
with h5py.File(sys.argv[1], 'r') as f:
    for name, (owner, shape, want) in WANT.items():
        same('copy of ' + name, plain(f, f['copy_' + name][()]), want)
        if owner == 'attrs' and name != 'i8':
            same('attribute ' + name, plain(f, f['attrs'].attrs[name]), want)
            # libhdf5 clears references in a copied attribute, its own as well.
            if not any(s in name for s in ('ref', 'region')) or 'zero' in name:
                same('copied ' + name, plain(f, f['copied_attrs'].attrs[name]), want)
        if name not in ('vlen_utf8', 'i32_2d', 'compound_padded', 'region_rank1'):
            same('dataset ' + name, plain(f, f['data/' + name][()]), want)
    same('string', plain(f, f['data/vlen_utf8'][()]), [['日本', 'new'], ['a', 'long enough to matter']])
    same('number', f['data/i32_2d'][()].tolist(), [[77, 1], [2, 3]])
    same('record', plain(f, f['data/compound_padded'][()]), [(5, 5.5), (2, 1.5)])
    same('region', plain(f, f['data/region_rank1'][3]), ('/sub/line', [0, 1]))
    same('changed', f['attrs'].attrs['i8'].tolist(), [5, 6])
    assert len(f['data/added']) == 500

# To another file.  References only keep a meaning there if their targets are
# copied along, which libhdf5 does for datasets of references.
def has_refs(name):
    return any(s in name for s in ('ref', 'region', 'vlen_of_compound_of_vlen'))
with h5py.File(sys.argv[1], 'r') as f, h5py.File(OTHER, 'w') as g:
    for name in WANT:
        if not has_refs(name):
            f.copy('copy_' + name, g, name='c_' + name)
    f.copy('data/object_ref_deep', g, name='deep', expand_refs=True)
    f.copy('data/region_rank1', g, name='regions', expand_refs=True)
with h5py.File(OTHER, 'r') as g:
    for name, (_, _, want) in WANT.items():
        if 'c_' + name in g:
            same('foreign copy of ' + name, plain(g, g['c_' + name][()]), want)
    assert g[g['deep'][()]][()].tolist() == list(range(10))
    ref = g['regions'][1]
    assert g[ref][ref].tolist() == [0, 3, 4, 9]
"#;
    h5py_check(&tmp.0, &script);
}

/// The raw-byte entry points take nested fixed-size types.
#[test]
fn raw_entry_points_take_nested_types() {
    let tmp = TempFile::new("raw_nested");
    let pair = compound(&[("a", 0, int(2, true, LE)), ("b", 2, int(2, true, BE))], 4);
    let fields = vec![
        CompoundField {
            name: "p".into(),
            offset: 0,
            dtype: array(pair.clone(), &[2]),
        },
        CompoundField {
            name: "e".into(),
            offset: 8,
            dtype: enumeration(int(1, false, LE), &[("ON", 1), ("OFF", 2)]),
        },
    ];
    let record = [1, 0, 0, 2, 3, 0, 0, 4, 2];
    let mut w = FileWriter::new();
    w.create_compound_dataset("c", &fields, 9, &record.repeat(2), &[2])
        .unwrap();
    w.create_array_dataset("a", &pair, &[2], &record[..8], &[1])
        .unwrap();
    w.create_vlen_sequence_dataset("v", &pair, &[record[..8].to_vec(), record[..4].to_vec()])
        .unwrap();
    w.create_enum_dataset(
        "e",
        &int(4, true, BE),
        &[("NEG", -5), ("POS", 70000)],
        &[70000, -5, -5, 70000],
        &[2, 2],
    )
    .unwrap();

    // Addresses cannot come as bytes, wherever they are.
    let mut bad = fields.clone();
    bad[0].dtype = array(compound(&[("r", 0, object_ref())], 8), &[1]);
    for (result, place) in [
        (
            w.create_compound_dataset("x", &bad, 9, &[0; 9], &[1]).err(),
            "compound member 'p': array of compound member 'r'",
        ),
        (
            w.create_array_dataset("x", &text(None, Charset::Utf8), &[2], &[0; 32], &[1])
                .err(),
            "variable-length string",
        ),
        (
            w.create_vlen_sequence_dataset("x", &region_ref(), &[vec![0; 12]])
                .err(),
            "region references",
        ),
    ] {
        let message = result.expect("refused").to_string();
        assert!(message.contains(place), "{message}");
        assert!(message.contains("create_dataset_from_values"), "{message}");
    }
    w.build(&tmp.0).unwrap();

    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    assert sorted(f) == ['a', 'c', 'e', 'v']
    same('c', plain(f, f['c'][()]), [([(1, 2), (3, 4)], 2)] * 2)
    same('a', plain(f, f['a'][()]), [[(1, 2), (3, 4)]])
    same('v', plain(f, f['v'][()]), [[(1, 2), (3, 4)], [(1, 2)]])
    same('e', plain(f, f['e'][()]), [[70000, -5], [-5, 70000]])
    assert h5py.check_enum_dtype(f['e'].dtype) == {'NEG': -5, 'POS': 70000}
"#,
    );
}

/// References that follow a hard link, and one to an object with many others
/// of its kind around it (several heap collections).
#[test]
fn many_heap_objects_and_hard_links() {
    let tmp = TempFile::new("many");
    let record = compound(
        &[
            ("s", 0, vlen(text(None, Charset::Utf8))),
            ("r", 16, region_ref()),
        ],
        28,
    );
    // Three heap objects per record: more than one collection can index.
    let n = 30_000usize;
    let values: Vec<WriteValue> = (0..n)
        .map(|i| {
            row(&[
                ("s", seq([format!("name {i}")])),
                ("r", points("alias/line", &[&[(i % 10) as u64]])),
            ])
        })
        .collect();
    let mut w = FileWriter::new();
    write_targets(&mut w);
    w.create_hard_link("alias/line", "/sub/line").unwrap();
    w.create_dataset_from_values("records", &record, &[n], &values)
        .unwrap();
    // Through a hard link to a group, and through one inside that group.
    w.create_hard_link("group", "/sub").unwrap();
    w.create_hard_link("sub/again", "/grid").unwrap();
    w.create_dataset_from_values(
        "through",
        &object_ref(),
        &[3],
        &[to("/group/line"), to("group/again"), to("alias/line")],
    )
    .unwrap();
    w.build(&tmp.0).unwrap();
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    ds = f['records']
    assert ds.shape == (30000,)
    data = ds[()]
    assert all(row['s'][0] in (f'name {i}', f'name {i}'.encode()) for i, row in enumerate(data))
    for i in (0, 1, 21844, 21845, 21846, 29999):
        assert f['sub/line'][data[i]['r']].tolist() == [i % 10], i
        assert f[data[i]['r']] == f['alias/line']
    lines = [f[r] for r in f['through'][()]]
    assert lines == [f['sub/line'], f['grid'], f['sub/line']]
"#,
    );
}

#[test]
fn fill_values_of_structured_types() {
    let tmp = TempFile::new("fill");
    let point = compound(
        &[
            ("x", 0, int(4, true, LE)),
            ("s", 4, text(Some(3), Charset::Ascii)),
        ],
        8,
    );
    let mut w = FileWriter::new();
    let one = row(&[("x", 1.into()), ("s", "a".into())]);
    w.create_dataset_from_values("p", &point, &[1], std::slice::from_ref(&one))
        .unwrap();
    w.set_fill_value("p", &row(&[("x", (-9).into()), ("s", "nil".into())]))
        .unwrap();
    w.create_enum_dataset("e", &int(1, false, LE), &[("A", 1), ("B", 2)], &[1], &[1])
        .unwrap();
    w.set_fill_value("e", &WriteValue::EnumName("B".into()))
        .unwrap();
    w.write_dataset_i32("i", &[1], &[1]).unwrap();
    w.set_fill_value("i", &3.into()).unwrap();
    w.set_fill_value("i", &4.into()).unwrap();
    w.create_dataset_from_values("v", &vlen(int(4, true, LE)), &[1], &[seq([1])])
        .unwrap();
    w.create_dataset_from_values("b", &int(4, true, BE), &[1], &[1.into()])
        .unwrap();
    w.set_fill_value("b", &(-70000).into()).unwrap();
    w.create_enum_dataset("g", &int(2, false, BE), &[("A", 1), ("B", 600)], &[1], &[1])
        .unwrap();
    w.set_fill_value("g", &WriteValue::Enum(600)).unwrap();

    let err = w
        .set_fill_value("i", &0.5.into())
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("not a value of"), "{err}");
    let err = w.set_fill_value("v", &seq([1])).err().unwrap().to_string();
    assert!(err.contains("no fill value"), "{err}");
    assert!(w.set_fill_value("missing", &1.into()).is_err());
    w.build(&tmp.0).unwrap();
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    same('p', plain(f, f['p'].fillvalue), (-9, 'nil'))
    same('e', plain(f, np.asarray(f['e'].fillvalue)), 2)
    same('i', plain(f, np.asarray(f['i'].fillvalue)), 4)
    same('b', plain(f, np.asarray(f['b'].fillvalue)), -70000)
    same('g', plain(f, np.asarray(f['g'].fillvalue)), 600)
    same('data', [plain(f, f[k][()]) for k in 'pei'], [[(1, 'a')], [1], [1]])
"#,
    );
}

/// The heap users that were there before and the new ones share the file's
/// global heap, over more than one collection.
#[test]
fn all_users_of_the_global_heap_share_it() {
    let tmp = TempFile::new("shared_heap");
    let mut w = FileWriter::new();
    write_targets(&mut w);
    let words: Vec<String> = (0..600).map(|i| format!("word number {i}")).collect();
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    w.create_vlen_string_dataset("strings", &words).unwrap();
    let bytes = |v: &[i32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<u8>>();
    w.create_vlen_sequence_dataset("raw", &int(4, true, LE), &[bytes(&[1, 2]), bytes(&[3])])
        .unwrap();
    w.write_vlen_obj_ref_attr(
        "grid",
        "DIMENSION_LIST",
        &[vec!["sub/line".to_string()], vec!["cube".to_string()]],
    )
    .unwrap();
    let record = compound(
        &[
            ("v", 0, vlen(vlen(int(4, true, LE)))),
            ("r", 16, region_ref()),
        ],
        28,
    );
    let values: Vec<WriteValue> = (0..400)
        .map(|i| {
            row(&[
                ("v", WriteValue::Sequence(vec![seq([i, i + 1]), seq([i])])),
                ("r", blocks("grid", &[(0, 1), (i as u64 % 6, 1)])),
            ])
        })
        .collect();
    w.create_dataset_from_values("new", &record, &[400], &values)
        .unwrap();
    w.write_attr_values("strings", "new", &record, &[2], &values[..2])
        .unwrap();
    w.build(&tmp.0).unwrap();
    let image = std::fs::read(&tmp.0).unwrap();
    assert!(image.windows(4).filter(|w| w == b"GCOL").count() > 1);
    let file = oxih5::open(&tmp.0).unwrap();
    assert_eq!(file.dataset_strings("strings").unwrap(), words);
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    same('strings', plain(f, f['strings'][()]), [f'word number {i}' for i in range(600)])
    same('raw', plain(f, f['raw'][()]), [[1, 2], [3]])
    lists = f['grid'].attrs['DIMENSION_LIST']
    same('dims', [[f[r].name for r in v] for v in lists], [['/sub/line'], ['/cube']])
    want = [([[i, i + 1], [i]], ('/grid', [i % 6])) for i in range(400)]
    same('new', plain(f, f['new'][()]), want)
    same('attr', plain(f, f['strings'].attrs['new']), want[:2])
"#,
    );
}

/// Overlapping blocks select the elements they share once.
#[test]
fn overlapping_blocks_are_a_union() {
    let tmp = TempFile::new("overlap");
    let mut w = FileWriter::new();
    write_targets(&mut w);
    let value = blocks("grid", &[(0, 2), (0, 2), (1, 2), (1, 2)]);
    w.create_dataset_from_values("r", &region_ref(), &[], &[value])
        .unwrap();
    w.build(&tmp.0).unwrap();
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    ref = f['r'][()]
    assert h5py.h5r.get_region(ref, f.id).get_select_npoints() == 7
    same('r', plain(f, ref), ('/grid', [0, 1, 6, 7, 8, 13, 14]))
"#,
    );
}

/// Nested types without addresses go through chunks and filters as others do.
#[test]
fn nested_fixed_size_types_can_be_filtered() {
    let tmp = TempFile::new("filtered");
    let pair = compound(&[("a", 0, int(4, true, LE)), ("b", 4, float(8, LE))], 12);
    let record = compound(
        &[
            ("ps", 0, array(pair, &[2])),
            ("t", 24, text(Some(2), Charset::Ascii)),
        ],
        26,
    );
    let values: Vec<WriteValue> = (0..50i32)
        .map(|i| {
            let p = |k: i32| row(&[("a", (i * k).into()), ("b", (f64::from(i) / 2.0).into())]);
            row(&[
                ("ps", WriteValue::Sequence(vec![p(1), p(2)])),
                ("t", "ok".into()),
            ])
        })
        .collect();
    let mut w = FileWriter::new();
    w.create_dataset_from_values("d", &record, &[10, 5], &values)
        .unwrap();
    w.set_chunking("d", &[4, 3]).unwrap();
    w.set_shuffle("d").unwrap();
    w.set_deflate("d", 6).unwrap();
    w.build(&tmp.0).unwrap();
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    assert f['d'].chunks == (4, 3) and f['d'].compression == 'gzip' and f['d'].shuffle
    want = [([(i, i / 2), (2 * i, i / 2)], 'ok') for i in range(50)]
    same('d', plain(f, f['d'][()].reshape(-1)), want)
"#,
    );
}

/// An attribute that does not fit an object header is stored outside, with
/// everything that its values refer to.
#[test]
fn oversized_attributes_are_stored_outside_the_header() {
    let tmp = TempFile::new("big_attr");
    let mut w = FileWriter::new();
    write_targets(&mut w);
    let values = vec![WriteValue::Int(1); 20_000];
    w.write_attr_values("grid", "big", &int(4, true, LE), &[20_000], &values)
        .unwrap();
    let texts: Vec<WriteValue> = (0..5000)
        .map(|i| WriteValue::Str("x".repeat(i % 9)))
        .collect();
    let dtype = Dtype::String {
        fixed_len: None,
        charset: Charset::Utf8,
    };
    w.write_attr_values("/", "texts", &dtype, &[5000], &texts)
        .unwrap();
    w.build(&tmp.0).unwrap();
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    assert f['grid'].attrs['big'].tolist() == [1] * 20000
    assert list(f.attrs['texts']) == ['x' * (i % 9) for i in range(5000)]
"#,
    );
}

/// The same values when attributes are not in the header at all.
#[test]
fn every_datatype_in_dense_attributes() {
    let tmp = TempFile::new("dense_attrs");
    let mut w = FileWriter::new();
    write_targets(&mut w);
    let cases = cases();
    for c in &cases {
        w.write_attr_values("grid", c.name, &c.dtype, &c.shape, &c.values)
            .unwrap();
    }
    w.set_dense_attributes("grid").unwrap();
    w.build(&tmp.0).unwrap();
    let script = python_table(&cases)
        + r#"
with h5py.File(sys.argv[1], 'r') as f:
    attrs = f['grid'].attrs
    assert sorted(attrs) == sorted(WANT)
    for name, (_, shape, want) in WANT.items():
        assert attrs.get_id(name).shape == shape, name
        same(name, plain(f, attrs[name]), want)
"#;
    h5py_check(&tmp.0, &script);
}

/// What h5py 3.16 cannot read by itself, in files of its own either: an empty
/// sequence of compounds that hold addresses; sequences of big-endian numbers,
/// whose bytes it does not swap; and an opaque type with a tag, which has to be
/// read as the type of the file.
#[test]
fn what_h5py_needs_help_with() {
    let tmp = TempFile::new("help");
    let inner = compound(&[("s", 0, text(None, Charset::Utf8))], 16);
    let one = WriteValue::Sequence(vec![row(&[("s", "x".into())])]);
    let rgb = Dtype::Opaque {
        size: 3,
        tag: "rgb".into(),
    };
    let mut w = FileWriter::new();
    w.create_dataset_from_values("v", &vlen(inner), &[2], &[one, seq::<i32>([])])
        .unwrap();
    w.create_dataset_from_values("be", &vlen(float(8, BE)), &[1], &[seq([1.5, 2.5])])
        .unwrap();
    w.create_dataset_from_values("o", &rgb, &[1], &[WriteValue::Bytes(vec![1, 0, 3])])
        .unwrap();
    w.build(&tmp.0).unwrap();
    let ds = oxih5::open(&tmp.0).unwrap().dataset("v").unwrap();
    assert_eq!(ds.data[16..], [0; 16]);
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    same('v', plain(f, f['v'][0]), [('x',)])
    be = f['be'][0]
    same('be', np.frombuffer(be.tobytes(), '>f8').tolist(), [1.5, 2.5])
    t = f['o'].id.get_type()
    assert t.get_tag() == b'rgb'
    out = np.zeros(1, 'V3')
    f['o'].id.read(h5py.h5s.ALL, h5py.h5s.ALL, out, t)
    assert out.tobytes() == b'\1\0\3'
"#,
    );
}

/// Integers of odd widths and bitfields, which numpy has no type for: checked
/// through libhdf5's own description of the type and its conversion.
#[test]
fn odd_widths_and_bitfields() {
    let tmp = TempFile::new("odd");
    let mut w = FileWriter::new();
    let values = [WriteValue::Int(-2), WriteValue::Int(70000)];
    w.create_dataset_from_values("i24", &int(3, true, BE), &[2], &values)
        .unwrap();
    let bits = Dtype::Bitfield { size: 2, order: BE };
    w.create_dataset_from_values("bits", &bits, &[2], &[0x0102u16.into(), 0xFFFFu16.into()])
        .unwrap();
    w.build(&tmp.0).unwrap();
    let file = oxih5::open(&tmp.0).unwrap();
    assert_eq!(file.dataset("bits").unwrap().data, [1, 2, 0xFF, 0xFF]);
    assert_eq!(
        file.dataset("i24").unwrap().data,
        [255, 255, 254, 1, 17, 112]
    );
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    out = np.zeros(2, 'i8')
    f['i24'].id.read(h5py.h5s.ALL, h5py.h5s.ALL, out, h5py.h5t.NATIVE_INT64)
    assert out.tolist() == [-2, 70000]
    t = f['i24'].id.get_type()
    assert (t.get_size(), t.get_precision(), t.get_sign(), t.get_order()) == (3, 24, h5py.h5t.SGN_2, h5py.h5t.ORDER_BE)
    t = f['bits'].id.get_type()
    assert t.get_class() == h5py.h5t.BITFIELD
    assert t.equal(h5py.h5t.STD_B16BE)
"#,
    );
}

/// Nesting as deep as the writer allows still reads back, here and in libhdf5.
#[test]
fn the_deepest_type_reads_back() {
    let tmp = TempFile::new("deep");
    let mut dtype = int(4, true, LE);
    let mut value = WriteValue::Int(42);
    for _ in 0..15 {
        dtype = vlen(dtype);
        value = WriteValue::Sequence(vec![value]);
    }
    let mut w = FileWriter::new();
    w.create_dataset_from_values("d", &dtype, &[], std::slice::from_ref(&value))
        .unwrap();
    assert!(w
        .create_dataset_from_values("e", &vlen(dtype.clone()), &[0], &[])
        .is_err());
    w.build(&tmp.0).unwrap();

    let image = std::fs::read(&tmp.0).unwrap();
    let ds = oxih5::open(&tmp.0).unwrap().dataset("d").unwrap();
    let mut got = decode_values(&image, &ds.data, &ds.dtype)
        .unwrap()
        .remove(0);
    while let Value::Sequence(mut items) = got {
        got = items.pop().expect("one item");
    }
    assert_eq!(got, Value::Int(42));
    h5py_check(
        &tmp.0,
        r#"
with h5py.File(sys.argv[1], 'r') as f:
    v = plain(f, f['d'][()])
    while isinstance(v, list):
        v, = v
    assert v == 42
"#,
    );
}

/// Everything that can be known at the call is refused there, and a refused
/// call leaves nothing behind.
#[test]
fn bad_input_is_refused() {
    let mut w = FileWriter::new();
    write_targets(&mut w);
    let i32_type = int(4, true, LE);
    let mut refused = |dtype: &Dtype, shape: &[usize], values: &[WriteValue], want: &str| {
        let data = w.create_dataset_from_values("new", dtype, shape, values);
        let message = data.err().expect(want).to_string();
        assert!(message.contains(want), "{message}");
        let message = w
            .write_attr_values("grid", "new", dtype, shape, values)
            .expect_err(want)
            .to_string();
        assert!(message.contains(want), "{message}");
    };
    refused(&i32_type, &[2], &[1.into()], "1 values for the shape [2]");
    refused(&i32_type, &[], &[], "0 values for the shape []");
    refused(&i32_type, &[1; 33], &[1.into()], "33 dimensions");
    refused(&i32_type, &[usize::MAX, 2], &[], "overflow");
    refused(
        &i32_type,
        &[1],
        &[i64::MAX.into()],
        "value[0]: 9223372036854775807 is out of range",
    );
    refused(&float(16, LE), &[0], &[], "2, 4 or 8 bytes");
    refused(&object_ref(), &[1], &[to("a//b")], "path");
    refused(
        &object_ref(),
        &[1],
        &[blocks("grid", &[(0, 1), (0, 1)])],
        "not a value of",
    );
    refused(
        &region_ref(),
        &[1],
        &[blocks("grid", &[(0, 0), (0, 1)])],
        "0 elements",
    );
    refused(
        &region_ref(),
        &[1],
        &[points("grid", &[])],
        "at least one point",
    );
    assert!(w
        .write_attr_values("grid", "", &i32_type, &[], &[1.into()])
        .is_err());
    assert!(w
        .write_attr_values("none", "a", &i32_type, &[], &[1.into()])
        .is_err());

    // Data with addresses in it stays contiguous.
    let string = text(None, Charset::Utf8);
    for (i, dtype) in [
        vlen(i32_type),
        object_ref(),
        region_ref(),
        string.clone(),
        compound(&[("n", 0, int(4, true, LE)), ("s", 4, string)], 20),
        array(object_ref(), &[2]),
    ]
    .iter()
    .enumerate()
    {
        for n in [0, 1] {
            let value = match i {
                0 => seq([1]),
                1 => to("grid"),
                2 => points("grid", &[&[0, 0]]),
                3 => "text".into(),
                4 => row(&[("n", 1.into()), ("s", "text".into())]),
                _ => WriteValue::Sequence(vec![to("grid"), to("cube")]),
            };
            let path = format!("v{i}_{n}");
            w.create_dataset_from_values(&path, dtype, &[n], &vec![value; n])
                .unwrap();
            let message = w.set_compact(&path).err().expect("refused").to_string();
            assert!(message.contains("file addresses"), "{path}: {message}");
        }
    }
    let tmp = TempFile::new("refused");
    w.build(&tmp.0).unwrap();
    let names = oxih5::open(&tmp.0).unwrap().dataset_names().unwrap();
    assert!(!names.iter().any(|n| n.contains("new")), "{names:?}");
}

/// What needs the whole file is refused when it is built, before anything is
/// written.
#[test]
fn bad_reference_targets_are_refused_by_build() {
    for (dtype, value, want) in [
        (object_ref(), to("nowhere"), "'/nowhere' names no"),
        (region_ref(), blocks("sub", &[(0, 1)]), "is a group"),
        (
            region_ref(),
            blocks("grid", &[(0, 1)]),
            "whole number of blocks",
        ),
        (
            region_ref(),
            blocks("grid", &[(0, 1), (5, 2)]),
            "not in the shape",
        ),
        (region_ref(), points("grid", &[&[4, 0]]), "not in the shape"),
        (
            vlen(object_ref()),
            WriteValue::Sequence(vec![to("nowhere")]),
            "'/nowhere' names no",
        ),
    ] {
        for as_attr in [false, true] {
            let tmp = TempFile::new("bad_target");
            let mut w = FileWriter::new();
            write_targets(&mut w);
            let values = std::slice::from_ref(&value);
            if as_attr {
                w.write_attr_values("grid", "bad", &dtype, &[], values)
                    .unwrap();
            } else {
                w.create_dataset_from_values("bad", &dtype, &[], values)
                    .unwrap();
            }
            let message = w.build(&tmp.0).expect_err(want).to_string();
            assert!(message.contains(want), "{message}");
            assert!(
                message.contains(if as_attr {
                    "attribute 'bad' of '/grid'"
                } else {
                    "dataset '/bad'"
                }),
                "{message}"
            );
            assert!(!tmp.0.exists());
        }
    }
}
