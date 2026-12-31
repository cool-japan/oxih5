//! `FileEditor` must change a file as libhdf5 does, and leave one that libhdf5
//! can change further.
//!
//! `h5py_edit.py` makes the files and the random changes. Skipped when Python or
//! h5py is missing; `edit_tests.rs` always runs.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use oxih5::{DimSelection, FileEditor, Hyperslab, OxiH5Error};

/// A directory of its own that disappears with the test.
struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn python(dir: &Path, args: &[&str]) -> Option<Output> {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/h5py_edit.py");
    Command::new("python3")
        .arg(script)
        .arg(args[0])
        .arg(dir)
        .args(&args[1..])
        .output()
        .ok()
        .filter(|o| o.status.code() != Some(3))
}

fn numbers<T: std::str::FromStr>(text: &str, by: char) -> Vec<T> {
    text.split(by).filter_map(|n| n.parse().ok()).collect()
}

fn run_line(editor: &mut FileEditor, data: &[u8], line: &str) -> Result<(), OxiH5Error> {
    let fields: Vec<&str> = line.split('\t').collect();
    let part = |at: &str, len: &str| {
        let at: usize = at.parse().expect("offset");
        &data[at..at + len.parse::<usize>().expect("length")]
    };
    match fields[..] {
        ["extend", _, path, shape] => editor.extend_dataset(path, &numbers(shape, ',')),
        ["append", _, path, at, len] => editor.append(path, part(at, len)),
        ["write", _, path, selection, at, len] => {
            let dims = selection
                .split(';')
                .map(|d| {
                    let n: Vec<u64> = numbers(d, ':');
                    DimSelection {
                        start: n[0],
                        stride: n[1],
                        count: n[2],
                        block: n[3],
                    }
                })
                .collect();
            editor.write_dataset_hyperslab(path, &Hyperslab { dims }, part(at, len))
        }
        _ => panic!("bad line {line}"),
    }
}

/// `keep_open` makes all changes to a file with one editor.
fn compare(seed: &str, libver: &str, keep_open: bool) {
    let name = format!("oxih5_edit_{seed}_{libver}_{}", std::process::id());
    let dir = TempDir(std::env::temp_dir().join(name));
    std::fs::create_dir_all(&dir.0).expect("temp dir");
    let Some(made) = python(&dir.0, &["make", seed, libver]) else {
        eprintln!("skipped: no h5py");
        return;
    };
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let data = std::fs::read(dir.0.join("data.bin")).expect("data");
    let plan = std::fs::read_to_string(dir.0.join("plan.txt")).expect("plan");
    let mut errors = Vec::new();
    let mut open: Option<(&str, FileEditor)> = None;
    for line in plan.lines() {
        let file = line.split('\t').nth(1).expect("file");
        if !keep_open || open.as_ref().is_some_and(|o| o.0 != file) {
            open = None;
        }
        let (_, editor) = open.get_or_insert_with(|| {
            let editor = FileEditor::open(dir.0.join(file)).expect("editor");
            (file, editor)
        });
        if let Err(e) = run_line(editor, &data, line) {
            errors.push(format!("{line}: {e}"));
        }
    }
    drop(open);
    let checked = python(&dir.0, &["check"]).expect("python");
    assert!(
        errors.is_empty() && checked.status.success(),
        "{} of {} changes failed: {:#?}\n{}{}",
        errors.len(),
        plan.lines().count(),
        &errors[..errors.len().min(20)],
        String::from_utf8_lossy(&checked.stdout),
        String::from_utf8_lossy(&checked.stderr)
    );
}

#[test]
fn changes_agree_with_libhdf5_earliest() {
    compare("1", "earliest", false);
    compare("2", "earliest", true);
}

#[test]
fn changes_agree_with_libhdf5_v108() {
    compare("1", "v108", false);
    compare("2", "v108", true);
}

#[test]
fn changes_agree_with_libhdf5_v110() {
    compare("1", "v110", false);
    compare("2", "v110", true);
}

#[test]
fn changes_agree_with_libhdf5_latest() {
    compare("1", "latest", false);
    compare("2", "latest", true);
}
