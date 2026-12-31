//! Every file libhdf5 writes for `h5py_matrix.py` must read back the same here.
//!
//! The expected values come from libhdf5 itself, read in the file's own
//! datatype, so a conversion on either side cannot hide a difference. Skipped
//! when Python or h5py is missing.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

use oxih5::Value;

/// A directory of its own that disappears with the test.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("oxih5_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Split `u32 length + bytes` records; the length counts items of `width` bytes.
fn records(mut raw: &[u8], width: usize) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while let Some((len, rest)) = raw.split_first_chunk::<4>() {
        let (item, rest) = rest.split_at(u32::from_le_bytes(*len) as usize * width);
        out.push(item.to_vec());
        raw = rest;
    }
    out
}

fn same_bytes(got: &[u8], want: &[u8]) -> Result<(), String> {
    if got == want {
        return Ok(());
    }
    let at = got.iter().zip(want).position(|(a, b)| a != b);
    Err(format!(
        "{} bytes for {}, first difference at {at:?}",
        got.len(),
        want.len()
    ))
}

fn same_names(mut got: Vec<String>, want: &str) -> Result<(), String> {
    got.sort();
    let want: Vec<&str> = want.split(',').filter(|n| !n.is_empty()).collect();
    if got == want {
        return Ok(());
    }
    Err(format!("{} names for {}", got.len(), want.len()))
}

fn check(
    dir: &Path,
    opened: &mut Option<(String, oxih5::File)>,
    line: &[&str],
) -> Result<(), String> {
    let text = |e: oxih5::OxiH5Error| e.to_string();
    let [kind, file, path, rest @ ..] = line else {
        return Err("bad manifest line".into());
    };
    let bin = |name: &str| std::fs::read(dir.join(name)).map_err(|e| e.to_string());
    let f = match opened.take() {
        Some((name, f)) if name == *file => f,
        _ => oxih5::open(dir.join(file)).map_err(text)?,
    };
    let f = &opened.insert((file.to_string(), f)).1;
    match (*kind, rest) {
        ("data", [shape, name]) => {
            let ds = f.dataset(path).map_err(text)?;
            let got: Vec<String> = ds.shape.iter().map(usize::to_string).collect();
            if got.join(",") != *shape {
                return Err(format!("shape {got:?} for {shape}"));
            }
            let info = f.dataset_info(path).map_err(text)?;
            if info.shape() != ds.shape || *info.dtype() != ds.dtype {
                return Err(format!("dataset_info differs: {info:?}"));
            }
            same_bytes(&ds.data, &bin(name)?)
        }
        ("text", [name]) => {
            let got = f.dataset_strings(path).map_err(text)?;
            let got: Vec<Vec<u8>> = got.into_iter().map(String::into_bytes).collect();
            let values = f.dataset_values(path).map_err(text)?;
            let values: Vec<Vec<u8>> = values
                .into_iter()
                .map(|v| match v {
                    Value::Str(s) => s.into_bytes(),
                    other => format!("{other:?}").into_bytes(),
                })
                .collect();
            if values != got {
                return Err("dataset_values differs from dataset_strings".into());
            }
            if got == records(&bin(name)?, 1) {
                Ok(())
            } else {
                Err("strings differ".into())
            }
        }
        ("seq", [name]) => {
            let want: Vec<Value> = records(&bin(name)?, 4)
                .iter()
                .map(|r| {
                    Value::Sequence(
                        r.chunks_exact(4)
                            .map(|b| {
                                Value::Int(i32::from_le_bytes([b[0], b[1], b[2], b[3]]).into())
                            })
                            .collect(),
                    )
                })
                .collect();
            if f.dataset_values(path).map_err(text)? != want {
                return Err("dataset_values differs".into());
            }
            if f.dataset_vlen_sequences(path).map_err(text)? == want {
                Ok(())
            } else {
                Err("sequences differ".into())
            }
        }
        ("attrs", [names]) => {
            let addr = f.header_addr_of(path).map_err(text)?;
            let got = f.attrs_of(addr).map_err(text)?;
            same_names(got.into_iter().map(|a| a.name).collect(), names)
        }
        ("attr", [attr, name]) => {
            let addr = f.header_addr_of(path).map_err(text)?;
            let got = f.attrs_of(addr).map_err(text)?;
            let got = got
                .iter()
                .find(|a| a.name == *attr)
                .ok_or_else(|| format!("no attribute {attr}"))?;
            same_bytes(&got.data, &bin(name)?)
        }
        ("links", [names]) => {
            let g = match *path {
                "/" => f.root(),
                p => f.group(p),
            }
            .map_err(text)?;
            same_names(g.member_names().map_err(text)?, names)
        }
        ("kinds", [datasets, groups]) => {
            let g = f.root().map_err(text)?;
            same_names(g.datasets().map_err(text)?, datasets)?;
            same_names(g.groups().map_err(text)?, groups)
        }
        ("chunks", [want]) => {
            let mut got: Vec<String> = f
                .chunk_locations(path)
                .map_err(text)?
                .iter()
                .map(|c| {
                    let offset: Vec<String> = c.offset.iter().map(u64::to_string).collect();
                    let offset = offset.join("/");
                    format!("{offset}:{}:{}:{}", c.address, c.size, c.filter_mask)
                })
                .collect();
            got.sort();
            if got.join(",") == *want {
                Ok(())
            } else {
                Err(format!("{} chunks differ", got.len()))
            }
        }
        ("refuse", []) => match f.root() {
            Err(oxih5::OxiH5Error::NotImplemented(_)) => Ok(()),
            Err(e) => Err(format!("refused with {e}")),
            Ok(_) => Err("not refused".into()),
        },
        _ => Err("bad manifest line".into()),
    }
}

/// Failures of one check across elements of a file, as one line per message.
fn report(failures: &BTreeMap<String, Vec<String>>) -> String {
    let mut out = String::new();
    for (message, places) in failures {
        let shown = places.iter().take(12).cloned().collect::<Vec<_>>();
        out += &format!(
            "\n{:4} x {message}\n       {}",
            places.len(),
            shown.join(" ")
        );
    }
    out
}

#[test]
fn everything_h5py_writes_reads_the_same() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/h5py_matrix.py");
    let dir = TempDir::new("h5py_matrix");
    let Ok(out) = Command::new("python3").arg(script).arg(&dir.0).output() else {
        eprintln!("skipped: no python3");
        return;
    };
    if out.status.code() == Some(3) {
        eprintln!("skipped: no h5py");
        return;
    }
    let log = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "{log}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let manifest = std::fs::read_to_string(dir.0.join("manifest.txt")).expect("manifest");
    let lines: Vec<Vec<&str>> = manifest.lines().map(|l| l.split('\t').collect()).collect();
    // The lines of one file follow one another; each file is one thread's work.
    let files: Vec<&[Vec<&str>]> = lines.chunk_by(|a, b| a[1] == b[1]).collect();
    let next = AtomicUsize::new(0);
    let work = || {
        let mut failed = Vec::new();
        while let Some(lines) = files.get(next.fetch_add(1, Ordering::Relaxed)) {
            let mut opened = None;
            for fields in *lines {
                if let Err(message) = check(&dir.0, &mut opened, fields) {
                    failed.push((message, format!("{}:{}", fields[1], fields[2])));
                }
            }
        }
        failed
    };
    let mut failures: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let (total, mut failed) = (lines.len(), 0);
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..4).map(|_| s.spawn(work)).collect();
        for thread in threads {
            for (message, place) in thread.join().expect("a check panicked") {
                failed += 1;
                failures.entry(message).or_default().push(place);
            }
        }
    });
    assert!(total > 1000, "only {total} checks: {log}");
    assert!(
        failed == 0,
        "{failed} of {total} differ{}",
        report(&failures)
    );
}
