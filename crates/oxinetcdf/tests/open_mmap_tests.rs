//! Every way to open a file gives the same groups and values.

use std::path::{Path, PathBuf};

use oxinetcdf::{NcFile, NcFileWriter, NcGroup, NcType};

fn fixtures() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .expect("fixtures")
        .map(|entry| entry.expect("entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "nc"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    files
}

/// All there is in a group, values included.
fn describe(nc: &NcFile, group: &NcGroup, out: &mut Vec<String>) {
    out.push(format!("{group:?}"));
    for variable in &group.variables {
        // NaN is not equal to itself, but its text is.
        let numbers = variable.read_f64(nc).map_err(|e| e.to_string());
        let strings = variable.read_strings(nc).map_err(|e| e.to_string());
        out.push(format!("{} {numbers:?} {strings:?}", variable.name));
    }
    for child in &group.children {
        describe(nc, child, out);
    }
}

fn contents(nc: &NcFile) -> Vec<String> {
    let mut out = Vec::new();
    describe(nc, &nc.root_group().expect("root group"), &mut out);
    out
}

#[test]
fn mapped_files_read_like_loaded_ones() {
    for path in fixtures() {
        let loaded = contents(&NcFile::open(&path).expect("open"));
        assert!(loaded.len() > 1, "{}", path.display());
        let mapped = NcFile::open_mmap(&path).expect("open_mmap");
        assert_eq!(contents(&mapped), loaded, "{}", path.display());

        let file = std::fs::File::open(&path).expect("file");
        let h5 = oxih5::File::map(&file).expect("map");
        // The mapping does not need the open file.
        drop(file);
        assert_eq!(contents(&NcFile::from(h5)), loaded, "{}", path.display());
    }
}

/// The options of the HDF5 handle stay in force: here the limit on what a read
/// of a chunked variable may allocate.
#[test]
fn the_options_of_the_hdf5_handle_are_kept() {
    let mut writer = NcFileWriter::new();
    let time = writer.def_dim_unlimited("time", 0).expect("dimension");
    let x = writer
        .def_var("x", &[time], NcType::Float64)
        .expect("variable");
    writer.put_vara_f64(x, &[1.0, 2.0, 3.0]).expect("values");
    let path = std::env::temp_dir().join(format!("oxinetcdf_mmap_{}.nc", std::process::id()));
    writer.close(&path).expect("close");

    let read = |max| {
        let h5 = oxih5::File::open_mmap(&path).expect("open_mmap");
        let nc = NcFile::from(h5.with_max_read_bytes(max));
        let root = nc.root_group().expect("root group");
        root.variable("x").expect("x").read_f64(&nc)
    };
    assert_eq!(read(None).expect("no limit"), [1.0, 2.0, 3.0]);
    assert!(read(Some(8)).is_err());
    std::fs::remove_file(&path).expect("remove");
}

#[test]
fn a_missing_file_is_an_error() {
    let path = std::env::temp_dir().join("oxinetcdf_no_such_file.nc");
    assert!(NcFile::open_mmap(path).is_err());
}
