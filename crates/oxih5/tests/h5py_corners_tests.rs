//! Rare files that `h5py_corners.py` makes, and changes to them that it checks
//! again with libhdf5. Skipped without Python and h5py.

use std::path::{Path, PathBuf};
use std::process::Command;

use oxih5::{
    ByteOrder, DimSelection, Dtype, FileEditor, FileWriter, Hyperslab, OxiH5Error, RefType,
    ScaleOffset, Value, VdsEntry, VdsSelection, WriteValue, VDS_UNLIMITED,
};

struct Dir(PathBuf);

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// False without Python and h5py.
fn python(step: &str, dir: &Path) -> bool {
    let probe = Command::new("python3").args(["-c", "import h5py"]).output();
    if !probe.is_ok_and(|out| out.status.success()) {
        eprintln!("h5py not available, skipped");
        return false;
    }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/h5py_corners.py");
    let out = Command::new("python3")
        .args([script, step])
        .arg(dir)
        .output()
        .expect("run");
    let errors = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{step}: {errors}");
    true
}

fn int32() -> Dtype {
    Dtype::Int {
        size: 4,
        signed: true,
        order: ByteOrder::Little,
    }
}

fn along(start: u64, stride: u64, count: u64, block: u64) -> VdsSelection {
    VdsSelection::Hyperslab(Hyperslab {
        dims: vec![DimSelection {
            start,
            stride,
            count,
            block,
        }],
    })
}

/// Bytes that a file takes on disk, which are fewer when it has gaps.
#[cfg(unix)]
fn on_disk(path: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).expect("metadata").blocks() * 512
}

#[test]
fn rare_files_can_be_read_and_changed() {
    let dir = Dir(std::env::temp_dir().join(format!("oxih5_corners_{}", std::process::id())));
    std::fs::create_dir_all(&dir.0).expect("directory");
    if !python("make", &dir.0) {
        return;
    }
    // The index has room for 2^36 chunks, half a terabyte.
    let huge = dir.0.join("huge.h5");
    let mut editor = FileEditor::open(&huge).expect("open");
    for name in ["plain", "gzip"] {
        editor
            .write_dataset_slice(name, &[3..4, 4..5], &7i32.to_le_bytes())
            .expect(name);
    }
    // Another editor has to find what is there. `open` would load the gaps.
    let mut editor = FileEditor::open(&huge).expect("open");
    for name in ["plain", "gzip"] {
        editor
            .write_dataset_slice(name, &[9..10, 0..1], &8i32.to_le_bytes())
            .expect(name);
        let file = oxih5::open_mmap(&huge).expect("map");
        let values = file.dataset(name).and_then(|d| d.as_i32()).expect(name);
        assert_eq!((values[34], values[90]), (7, 8));
        assert_eq!(values.iter().sum::<i32>(), 15);
    }
    #[cfg(unix)]
    assert!(on_disk(&huge) < 64 << 20, "{}", on_disk(&huge));

    for libver in ["earliest", "latest"] {
        let path = dir.0.join(format!("emptied_{libver}.h5"));
        let mut editor = FileEditor::open(&path).expect("open");
        let data: Vec<u8> = (0..9i32).flat_map(i32::to_le_bytes).collect();
        editor.append("x", &data).expect("append");
        // A committed datatype is an object as well.
        let mut more = FileWriter::new();
        more.create_hard_link("same", "/type").expect("link");
        let object = Dtype::Reference {
            ref_type: RefType::Object,
        };
        more.write_attr_values(
            "/",
            "to",
            &object,
            &[],
            &[WriteValue::ObjectRef("type".into())],
        )
        .expect("reference");
        editor.add(&more).expect(libver);
    }

    floats(&dir.0.join("floats.h5"));
    integers(&dir.0.join("integers.h5"));
    written(&dir.0.join("written.h5"));
    python("check", &dir.0);
}

/// Floats with their parts at other places become ordinary ones, and back.
fn floats(path: &Path) {
    let want = [1.5, -2.0, 3.0, 0.25, 0.0, -1e6, f64::INFINITY];
    let file = oxih5::open(path).expect("open");
    let read = |name: &str| {
        let data = file.dataset(name)?;
        data.as_f64().or_else(|_| {
            Ok(data
                .as_f32()?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>())
        })
    };
    for name in ["bias", "fields", "short", "ordinary"] {
        let values: Result<Vec<f64>, OxiH5Error> = read(name);
        assert_eq!(values.expect(name), want, "{name}");
    }
    for (value, row) in want
        .iter()
        .zip(file.dataset_values("record").expect("record"))
    {
        assert!(
            format!("{row:?}").contains(&format!("{value:?}")),
            "{row:?}"
        );
    }
    let half = file.dataset("brain").expect("brain").as_f16().expect("f16");
    assert_eq!(half, [1.5, -2.0]);
    let error = file.dataset("brain_large").map(drop);
    assert!(
        matches!(error, Err(OxiH5Error::NotImplemented(_))),
        "{error:?}"
    );

    let around = file.dataset("around").expect("around");
    assert_eq!(around.as_i32().expect("i32"), [0, 1, 2]);
    let attributes = file.attr_views("around").expect("attributes");
    for a in &attributes {
        match a.name() {
            "good" => assert_eq!(a.as_i64(), Some(5)),
            _ => {
                assert!(matches!(a.dtype(), Dtype::Opaque { size: 2, .. }));
                assert_eq!(a.as_f64(), None);
            }
        }
    }
    assert_eq!(attributes.len(), 2);
    let filled = file.dataset_info("filled").expect("filled");
    assert_eq!((filled.shape(), filled.fill_value()), (&[4][..], None));
    assert!(file.dataset("filled").is_err());
    let start = file.dataset_slice("filled", std::slice::from_ref(&(0..2)));
    assert_eq!(start.and_then(|d| d.as_f16()).expect("start"), [1.5, 2.5]);

    let mut editor = FileEditor::open(path).expect("open");
    let first = std::slice::from_ref(&(0..1));
    for name in ["bias", "fields", "short"] {
        let order = i32::from(name != "short");
        let new = [(-0.5f32).to_be_bytes(), (-0.5f32).to_le_bytes()][order as usize];
        editor.write_dataset_slice(name, first, &new).expect(name);
    }
    editor
        .write_dataset_slice("ordinary", first, &(-0.5f64).to_be_bytes())
        .expect("ordinary");
    // More digits than the datatype has.
    let error = editor.write_dataset_slice("short", first, &0.1f32.to_be_bytes());
    assert!(matches!(error, Err(OxiH5Error::Format(_))), "{error:?}");
}

/// Integers of reduced precision inside other types, and in many bytes.
fn integers(path: &Path) {
    let file = oxih5::open(path).expect("open");
    let list = |v: &[i64]| Value::Sequence(v.iter().map(|&i| Value::Int(i)).collect());
    let lists = [list(&[-5, 3]), list(&[100])];
    assert_eq!(file.dataset_values("lists").expect("lists"), lists);
    assert_eq!(file.dataset_vlen_sequences("lists").expect("lists"), lists);
    // The references alone would lead to the bytes in the file.
    let error = file.dataset("lists").map(drop);
    assert!(
        matches!(error, Err(OxiH5Error::NotImplemented(_))),
        "{error:?}"
    );

    let values = file.dataset_values("enum").expect("enum");
    assert_eq!(values, [-5, 3, 3].map(Value::Enum));
    let info = file.dataset_info("enum").expect("enum");
    let Dtype::Enum { members, .. } = info.dtype() else {
        panic!("{:?}", info.dtype());
    };
    assert_eq!(members[..], [("x".to_string(), -5), ("y".to_string(), 3)]);

    let wide = |v: i128| {
        let sign = if v < 0 { [0xFF; 8] } else { [0; 8] };
        [&v.to_le_bytes()[..], &sign].concat()
    };
    let large = file.dataset("large").expect("large");
    assert_eq!(large.data, [wide(-5), wide(1 << 40)].concat());
    let info = file.dataset_info("other").expect("other");
    let attributes = info.attributes();
    assert_eq!(attributes.len(), 2);
    for a in attributes {
        if a.name == "large" {
            assert_eq!(a.data, wide(-5));
        } else {
            assert!(matches!(a.dtype, Dtype::Opaque { .. }), "{:?}", a.dtype);
        }
    }
    let packed = file.dataset("packed").and_then(|d| d.as_i32());
    let want: Vec<i32> = (0..256).map(|i| i * 7919 % (1 << 20) - (1 << 19)).collect();
    assert_eq!(packed.expect("packed"), want);
}

fn written(path: &Path) {
    let mut w = FileWriter::new();
    let source = |file: &str, from, to| VdsEntry {
        source_file: file.into(),
        source_dataset: "x".into(),
        source_selection: from,
        virtual_selection: to,
    };
    let all = || VdsSelection::All;
    w.create_virtual_dataset(
        "percent",
        &int32(),
        &[6],
        &[source("100%%.h5", all(), all())],
    )
    .expect("percent");
    let blocks = || along(0, 4, VDS_UNLIMITED, 4);
    // No maximum has to be asked for.
    w.create_virtual_dataset(
        "parts",
        &int32(),
        &[8],
        &[source("part%b.h5", along(0, 1, 1, 4), blocks())],
    )
    .expect("parts");
    let bad = [
        source("100%.h5", all(), all()),
        source("part%b.h5", all(), all()),
        source("part%b.h5", along(0, 1, 1, 6), blocks()),
        source("part%b.h5", all(), along(0, 1, 1, VDS_UNLIMITED)),
        source("x.h5", along(u64::MAX - 1, 1, 1, 4), all()),
    ];
    for entry in bad {
        let what = format!("{entry:?}");
        let made = w.create_virtual_dataset("bad", &int32(), &[4], &[entry]);
        assert!(made.is_err(), "{what}");
    }
    let shape = [1 << 43; 3];
    let made = w.create_virtual_dataset("bad", &int32(), &shape, &[source("x.h5", all(), all())]);
    assert!(made.is_err());

    w.create_dataset("wide", &[1; 32], &int32()).expect("wide");
    assert!(w.create_dataset("wider", &[1; 33], &int32()).is_err());
    assert!(w.write_dataset_i32("wider", &[1], &[1; 33]).is_err());

    for name in ["a\0b", "", "\0__oxih5_compact_layout__"] {
        assert!(w.write_i64_attr("wide", name, 1).is_err(), "{name:?}");
        assert!(w.write_root_str_attr(name, "x").is_err(), "{name:?}");
    }
    // Links in messages declare the character set of their names.
    w.create_group("names").expect("group");
    w.set_track_order("names").expect("order");
    for name in ["ascii", "名前", &"é".repeat(200)] {
        let count = name.chars().count() as i32;
        w.write_dataset_i32(&format!("names/{name}"), &[count], &[])
            .expect(name);
    }
    w.build(path).expect("build");
}

/// A filter that makes a large chunk from a few bytes keeps to the limit.
#[test]
fn the_read_limit_covers_what_filters_produce() {
    let path = std::env::temp_dir().join(format!("oxih5_filter_limit_{}.h5", std::process::id()));
    let mut w = FileWriter::new();
    let one = 1i32.to_le_bytes();
    w.create_dataset_unlimited("x", &[1], &[1 << 20], &int32(), &one)
        .expect("dataset");
    w.set_scaleoffset("x", ScaleOffset::IntegerAuto)
        .expect("filter");
    w.build(&path).expect("build");
    let open = |max| {
        oxih5::open(&path)
            .expect("open")
            .with_max_read_bytes(Some(max))
    };
    let few = open(1 << 20);
    assert!(few.dataset("x").is_err());
    assert!(few
        .dataset_slice("x", std::slice::from_ref(&(0..1)))
        .is_err());
    let whole = DimSelection {
        start: 0,
        stride: 1,
        count: 1,
        block: 1,
    };
    assert!(few.dataset_hyperslab("x", &[whole]).is_err());
    let read = open(4 << 20).dataset("x").expect("dataset");
    assert_eq!(read.as_i32().expect("i32"), [1]);
    std::fs::remove_file(&path).expect("remove");
}
