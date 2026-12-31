//! Chunked datasets of variable-length values and references, and virtual
//! datasets, judged by our reader and by libhdf5 (`h5py_storage.py`, skipped
//! without Python and h5py).

use std::path::Path;
use std::process::Command;

use oxih5::{
    ByteOrder, Charset, CompoundField, DimSelection, Dtype, FileWriter, Hyperslab, RefType,
    RegionSelection, Value, VdsEntry, VdsSelection, WriteValue, VDS_UNLIMITED,
};

fn check_with_h5py(what: &str, file: &Path) {
    let probe = Command::new("python3").args(["-c", "import h5py"]).output();
    if !probe.is_ok_and(|out| out.status.success()) {
        eprintln!("h5py not available, skipped");
        return;
    }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/h5py_storage.py");
    let out = Command::new("python3")
        .args([script, what])
        .arg(file)
        .output()
        .expect("run");
    let errors = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{errors}");
}

fn int32() -> Dtype {
    Dtype::Int {
        size: 4,
        signed: true,
        order: ByteOrder::Little,
    }
}

fn text() -> Dtype {
    Dtype::String {
        fixed_len: None,
        charset: Charset::Utf8,
    }
}

fn texts() -> Vec<String> {
    (0..35)
        .map(|i| match i % 7 {
            0 => String::new(),
            _ => format!("text {i} {}", "é".repeat(i % 40)),
        })
        .collect()
}

fn sequence(n: usize, of: impl Fn(usize) -> i32) -> WriteValue {
    WriteValue::Sequence((0..n).map(|i| WriteValue::Int(of(i).into())).collect())
}

/// One dataset of each kind of element whose values are somewhere else.
fn write_kinds(w: &mut FileWriter, filters: &str) {
    let name = |kind: &str| format!("{kind}-{filters}");
    let shape = [7, 5];
    let strings = texts();
    let values = |of: &dyn Fn(usize) -> WriteValue| (0..35).map(of).collect::<Vec<_>>();
    let reference = |ref_type| Dtype::Reference { ref_type };
    let vlen = Dtype::VarLen {
        base: Box::new(int32()),
    };
    let record = Dtype::Compound {
        size: 40,
        fields: [
            ("text", 0, text()),
            ("numbers", 16, vlen.clone()),
            ("id", 32, int32()),
        ]
        .map(|(name, offset, dtype)| CompoundField {
            name: name.into(),
            offset,
            dtype,
        })
        .into(),
    };
    for (kind, dtype, values) in [
        (
            "texts",
            text(),
            values(&|i| WriteValue::Str(strings[i].clone())),
        ),
        (
            "sequences",
            vlen,
            values(&|i| sequence(i % 4, |j| j as i32)),
        ),
        (
            "objects",
            reference(RefType::Object),
            values(&|i| WriteValue::ObjectRef(["/", "grid"][i % 2].into())),
        ),
        (
            "regions",
            reference(RefType::Region),
            values(&|i| WriteValue::RegionRef {
                path: "grid".into(),
                selection: RegionSelection::Hyperslab(vec![(i as u64 % 3, 1), (1, 2)]),
            }),
        ),
        (
            "records",
            record,
            values(&|i| {
                WriteValue::Compound(vec![
                    ("text".into(), WriteValue::Str(strings[i].clone())),
                    ("numbers".into(), sequence(i % 3, |_| i as i32)),
                    ("id".into(), WriteValue::Int(i as i64)),
                ])
            }),
        ),
    ] {
        w.create_dataset_from_values(&name(kind), &dtype, &shape, &values)
            .expect(kind);
    }
    for kind in ["texts", "sequences", "objects", "regions", "records"] {
        let path = name(kind);
        w.set_max_shape(&path, &[None, Some(9)]).expect("maximum");
        w.set_chunking(&path, &[3, 4]).expect("chunks");
        if matches!(filters, "shuffle" | "all") {
            w.set_shuffle(&path).expect("shuffle");
        }
        if matches!(filters, "gzip" | "shuffle" | "all") {
            w.set_deflate(&path, 6).expect("deflate");
        }
        if matches!(filters, "sum" | "all") {
            w.set_fletcher32(&path).expect("checksum");
        }
        if filters == "nbit" {
            w.set_nbit(&path).expect("nbit");
        }
        // Scale-offset is for numbers.
        assert!(w
            .set_scaleoffset(&path, oxih5::ScaleOffset::IntegerAuto)
            .is_err());
        assert!(w.set_compact(&path).is_err());
    }
}

#[test]
fn chunks_of_values_stored_elsewhere() {
    let filters = ["none", "gzip", "shuffle", "sum", "all", "nbit"];
    let mut w = FileWriter::new();
    w.write_dataset_i32("grid", &(0..12).collect::<Vec<_>>(), &[3, 4])
        .expect("grid");
    for f in filters {
        write_kinds(&mut w, f);
    }
    // More than one global heap collection, and large chunks.
    let many: Vec<String> = (0..3000).map(|i| i.to_string().repeat(30)).collect();
    let many: Vec<&str> = many.iter().map(String::as_str).collect();
    w.create_vlen_string_dataset("big_texts", &many)
        .expect("many strings");
    w.set_chunking("big_texts", &[1000]).expect("chunks");
    w.set_deflate("big_texts", 6).expect("deflate");
    let lists: Vec<Vec<i32>> = (0..10).map(|i| (0..i).collect()).collect();
    w.create_vlen_i32_dataset("lists", &lists).expect("lists");
    w.set_max_shape("lists", &[None]).expect("maximum");
    w.set_chunking("lists", &[4]).expect("chunks");

    let path = std::env::temp_dir().join(format!("oxih5_vlen_chunks_{}.h5", std::process::id()));
    w.build(&path).expect("build");

    let file = oxih5::open(&path).expect("open");
    let strings: Vec<Value> = texts().into_iter().map(Value::Str).collect();
    let grid = file.header_addr_of("grid").expect("grid");
    let root = file.header_addr_of("/").expect("root");
    for f in filters {
        let read = |kind: &str| file.dataset_values(&format!("{kind}-{f}")).expect(kind);
        assert_eq!(read("texts"), strings, "{f}");
        for (i, value) in read("sequences").iter().enumerate() {
            let want = (0..i as i64 % 4).map(Value::Int).collect();
            assert_eq!(*value, Value::Sequence(want), "{f}, {i}");
        }
        for (i, value) in read("objects").iter().enumerate() {
            assert_eq!(*value, Value::ObjectRef([root, grid][i % 2]), "{f}, {i}");
        }
        assert_eq!(read("records").len(), 35, "{f}");
        assert_eq!(read("regions").len(), 35, "{f}");
    }
    drop(file);
    check_with_h5py("chunks", &path);
    std::fs::remove_file(&path).expect("remove");
}

/// Start, stride, count and block of each dimension.
fn grid(dims: &[[u64; 4]]) -> VdsSelection {
    let dims = dims
        .iter()
        .map(|&[start, stride, count, block]| DimSelection {
            start,
            stride,
            count,
            block,
        });
    VdsSelection::Hyperslab(Hyperslab {
        dims: dims.collect(),
    })
}

fn source(file: &str, dataset: &str, from: VdsSelection, to: VdsSelection) -> VdsEntry {
    VdsEntry {
        source_file: file.into(),
        source_dataset: dataset.into(),
        source_selection: from,
        virtual_selection: to,
    }
}

#[test]
fn virtual_datasets() {
    const NO_END: u64 = VDS_UNLIMITED;
    let all = || VdsSelection::All;
    let dir = std::env::temp_dir().join(format!("oxih5_virtual_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("directory");
    for part in 0..2 {
        let mut w = FileWriter::new();
        let values: Vec<i32> = (0..9).map(|i| part * 10 + i % 3).collect();
        w.write_dataset_i32("data", &values, &[3, 3]).expect("part");
        w.write_dataset_i32("line", &[0, 10, 20], &[3])
            .expect("line");
        w.build(dir.join(format!("part{part}.h5"))).expect("build");
    }

    let a: Vec<i32> = (0..20).collect();
    let b: Vec<i32> = (100..120).collect();
    let mut w = FileWriter::new();
    w.write_dataset_i32("a", &a, &[4, 5]).expect("a");
    w.set_max_shape("a", &[None, Some(5)]).expect("a grows");
    w.write_dataset_i32("b", &b, &[4, 5]).expect("b");
    let words = ["x", "yy", ""].map(|t| WriteValue::Str(t.into()));
    w.create_dataset_from_values("text", &text(), &[3], &words)
        .expect("text");
    let float = Dtype::Float {
        size: 8,
        order: ByteOrder::Little,
    };
    let layer = |i| grid(&[[i, 1, 1, 1], [0, 1, 1, 4], [0, 1, 1, 5]]);
    let sources = [
        source(".", "/a", all(), layer(0)),
        source("", "b", all(), layer(1)),
    ];
    w.create_virtual_dataset("stack", &float, &[2, 4, 5], &sources)
        .expect("stack");

    let sources = [
        source(
            ".",
            "a",
            grid(&[[0, 1, 1, 3], [0, 1, 1, 4]]),
            grid(&[[0, 2, 3, 1], [1, 1, 1, 4]]),
        ),
        source(
            ".",
            "b",
            grid(&[[2, 1, 1, 2], [0, 1, 1, 4]]),
            grid(&[[1, 1, 1, 1], [0, 1, 1, 8]]),
        ),
        source(
            "missing.h5",
            "x",
            all(),
            grid(&[[5, 1, 1, 1], [0, 1, 1, 8]]),
        ),
    ];
    w.create_virtual_dataset("grid", &int32(), &[6, 8], &sources)
        .expect("grid");
    w.set_fill_value_i32("grid", -1).expect("fill value");

    let from = VdsSelection::Blocks(vec![(vec![0, 0], vec![0, 3]), (vec![1, 0], vec![3, 0])]);
    let to = VdsSelection::Blocks(vec![(vec![0, 0], vec![1, 1]), (vec![3, 5], vec![3, 7])]);
    w.create_virtual_dataset("blocks", &int32(), &[6, 8], &[source(".", "a", from, to)])
        .expect("blocks");
    w.set_fill_value_i32("blocks", -1).expect("fill value");

    let endless = || grid(&[[0, 1, NO_END, 1], [0, 1, 1, 5]]);
    let sources = [source(".", "a", endless(), endless())];
    w.create_virtual_dataset("endless", &int32(), &[4, 5], &sources)
        .expect("endless");
    w.set_max_shape("endless", &[None, Some(5)])
        .expect("maximum");

    let sources = [source("part1.h5", "line", all(), grid(&[[0, 1, 1, 3]]))];
    w.create_virtual_dataset("other", &int32(), &[7], &sources)
        .expect("other");
    w.set_fill_value_i32("other", 9).expect("fill value");

    let to = grid(&[[0, 3, NO_END, 3], [0, 1, 1, 3]]);
    let sources = [source("part%b.h5", "data", all(), to)];
    w.create_virtual_dataset("numbered", &int32(), &[6, 3], &sources)
        .expect("numbered");
    w.set_max_shape("numbered", &[None, Some(3)])
        .expect("maximum");

    let part = |i| source(".", "text", all(), grid(&[[i, 1, 1, 3]]));
    w.create_virtual_dataset("texts", &text(), &[6], &[part(0), part(3)])
        .expect("texts");
    w.create_virtual_dataset("empty", &int32(), &[2], &[])
        .expect("empty");
    // A list of sources that is larger than 64 KiB.
    let one = |i: u64| {
        let from = grid(&[[i / 5 % 4, 1, 1, 1], [i % 5, 1, 1, 1]]);
        source(".", "a", from, grid(&[[i, 1, 1, 1]]))
    };
    let sources: Vec<VdsEntry> = (0..3000).map(one).collect();
    w.create_virtual_dataset("many", &int32(), &[3000], &sources)
        .expect("many");

    for refused in [
        w.set_chunking("stack", &[1, 1, 1]),
        w.set_deflate("stack", 1),
        w.set_compact("stack").map(drop),
        w.set_max_shape("stack", &[None]),
        w.set_max_shape("stack", &[Some(1), None, None]),
    ] {
        assert!(refused.is_err());
    }

    let path = dir.join("virtual.h5");
    w.build(&path).expect("build");
    let file = oxih5::open(&path).expect("open");
    let ints = |name: &str| file.dataset(name).expect(name).as_i32().expect(name);
    let floats = file.dataset("stack").expect("stack").as_f64().expect("f64");
    let want: Vec<f64> = a.iter().chain(&b).map(|&v| v.into()).collect();
    assert_eq!(floats, want);
    assert_eq!(ints("endless"), a);
    assert_eq!(ints("other"), [0, 10, 20, 9, 9, 9, 9]);
    assert_eq!(ints("empty"), [0, 0]);
    assert_eq!(ints("many")[2990..], a[10..20]);
    drop(file);
    check_with_h5py("virtual", &path);
    std::fs::remove_dir_all(&dir).expect("remove");
}

/// Reading them once overflowed the stack.
#[test]
fn virtual_datasets_in_a_circle_are_an_error() {
    let mut w = FileWriter::new();
    for (name, from) in [("a", "b"), ("b", "c"), ("c", "a"), ("self", "self")] {
        let sources = [source(".", from, VdsSelection::All, VdsSelection::All)];
        w.create_virtual_dataset(name, &int32(), &[4], &sources)
            .expect(name);
    }
    // A chain that is only long.
    w.write_dataset_i32("d0", &[1, 2, 3, 4], &[4]).expect("d0");
    for i in 1..30 {
        let sources = [source(
            ".",
            &format!("d{}", i - 1),
            VdsSelection::All,
            VdsSelection::All,
        )];
        w.create_virtual_dataset(&format!("d{i}"), &int32(), &[4], &sources)
            .expect("chain");
    }
    let file = oxih5::File::open_from_bytes(&w.build_to_vec().expect("build")).expect("open");
    for name in ["a", "b", "c", "self", "d29"] {
        assert!(file.dataset(name).is_err(), "{name}");
        assert!(file.dataset_values(name).is_err(), "{name}");
    }
    let good = file.dataset("d10").expect("d10");
    assert_eq!(good.as_i32().expect("i32"), [1, 2, 3, 4]);
}
