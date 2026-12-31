//! What `FileEditor` adds to files of libhdf5, judged by libhdf5
//! (`h5py_add.py`). Skipped without Python and h5py.

use std::process::Command;

use oxih5::{ByteOrder, Dtype, FileEditor, FileWriter, NumericValues, RegionSelection, WriteValue};
use oxih5_core::RefType;

/// False without Python and h5py.
fn python(args: &[&str]) -> bool {
    let probe = Command::new("python3").args(["-c", "import h5py"]).output();
    if !probe.is_ok_and(|out| out.status.success()) {
        eprintln!("h5py not available, skipped");
        return false;
    }
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/h5py_add.py");
    let out = Command::new("python3")
        .arg(script)
        .args(args)
        .output()
        .expect("run");
    let errors = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{args:?}: {errors}");
    true
}

const ROUNDS: usize = 5;

fn links_and_objects(round: usize) -> FileWriter {
    let mut w = FileWriter::new();
    for n in [0, 1, 7, 8, 9, 31, 300] {
        for track in 0..2 {
            let group = format!("g{n}_{track}");
            for i in 0..1 + round * 9 {
                let path = format!("{group}/new{round}_{i}");
                match i % 4 {
                    0 => w.create_hard_link(&path, "/target").map(drop),
                    1 => w.create_soft_link(&path, "/target").map(drop),
                    2 => w.write_dataset_i32(&path, &[n, i as i32], &[2]).map(drop),
                    // One pair of groups stays as it is stored.
                    _ if n == 9 => w.create_soft_link(&path, "/nowhere").map(drop),
                    _ => w
                        .create_external_link(&path, "other.h5", &"/x".repeat(1 + i))
                        .map(drop),
                }
                .expect("link");
            }
            w.write_i64_attr(&group, "round", round as i64)
                .expect("attribute");
        }
    }
    // Two ways into one group of the file.
    w.create_soft_link(&format!("to_g8/through{round}"), "/target")
        .expect("link");
    w.write_string_attr("/", "title", &format!("round {round}"))
        .expect("title");

    let run = format!("run{round}");
    let texts: Vec<WriteValue> = (0..300)
        .map(|i| WriteValue::Str(format!("text {i} {}", "y".repeat(i % 50))))
        .collect();
    let text = Dtype::String {
        fixed_len: None,
        charset: oxih5::Charset::Utf8,
    };
    let path = format!("{run}/texts");
    w.create_dataset_from_values(&path, &text, &[300], &texts)
        .expect("texts");
    w.set_max_shape(&path, &[None]).expect("max shape");
    w.set_chunking(&path, &[64]).expect("chunks");
    w.set_deflate(&path, 5).expect("deflate");
    w.create_hard_link(&format!("{run}/again"), &path)
        .expect("alias");
    let object = Dtype::Reference {
        ref_type: RefType::Object,
    };
    let refs = ["grid", &path, "/"].map(|p| WriteValue::ObjectRef(p.to_string()));
    w.create_dataset_from_values(&format!("{run}/refs"), &object, &[3], &refs)
        .expect("references");
    let region = WriteValue::RegionRef {
        path: "grid".into(),
        selection: RegionSelection::Hyperslab(vec![(1, 2), (1, 2)]),
    };
    let regions = Dtype::Reference {
        ref_type: RefType::Region,
    };
    w.create_dataset_from_values(&format!("{run}/regions"), &regions, &[1], &[region])
        .expect("regions");
    w.write_attr_values(&run, "about", &object, &[], &refs[..1])
        .expect("attribute");
    w.create_hard_link(&format!("{run}/deep/alias"), "target")
        .expect("alias");
    w.write_i64_attr(&format!("{run}/deep"), "n", round as i64)
        .expect("attribute");
    w
}

fn attributes(round: usize) -> FileWriter {
    let mut w = FileWriter::new();
    for i in 0..1 + round * 9 {
        let mut values = vec![round as i64, i as i64];
        values.resize(2 + i * 10, 7);
        let name = format!("new{round}_{i}");
        w.write_numeric_attr("/", &name, NumericValues::I64(&values), ByteOrder::Little)
            .expect("attribute");
    }
    let values = [round as i64];
    w.write_numeric_attr("/", "old3", NumericValues::I64(&values), ByteOrder::Little)
        .expect("attribute");
    w
}

fn check(libver: &str) {
    let dir = std::env::temp_dir().join(format!("oxih5_add_{}_{libver}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("directory");
    let path = dir.to_str().expect("UTF-8 path");
    if python(&["make", path, libver]) {
        for user_block in [0, 512] {
            let file = dir.join(format!("{libver}_{user_block}.h5"));
            let mut editor = FileEditor::open(&file).expect("open");
            for round in 0..ROUNDS {
                editor.add(&links_and_objects(round)).expect("add");
                let attributes = attributes(round);
                for n in [0, 1, 7, 8, 9, 31, 300] {
                    for track in 0..2 {
                        let path = format!("d{n}_{track}");
                        editor.set_attributes(&path, &attributes).expect(&path);
                    }
                }
            }
        }
        python(&["check", path, libver, &ROUNDS.to_string()]);
    }
    std::fs::remove_dir_all(&dir).expect("remove");
}

#[test]
fn adding_to_files_of_the_oldest_format() {
    check("earliest");
}

#[test]
fn adding_to_files_of_1_8() {
    check("v108");
}

#[test]
fn adding_to_files_of_1_10() {
    check("v110");
}

#[test]
fn adding_to_files_of_the_latest_format() {
    check("latest");
}
