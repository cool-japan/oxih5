#![no_main]
use libfuzzer_sys::fuzz_target;

/// Members read of one file, so that a file whose groups contain one another
/// does not take forever.
const MAX_MEMBERS: usize = 200;

// Opens a file and reads whatever it says it has, through every kind of read.
// Useful seeds are small real files, such as those of h5py_matrix.py.
fuzz_target!(|data: &[u8]| {
    let Ok(file) = oxih5::File::open_from_bytes(data) else {
        return;
    };
    let file = file
        .with_max_read_bytes(Some(1 << 20))
        .with_source_dir("/nonexistent");
    let _ = file.info();
    let _ = file.superblock_extension();
    let Ok(root) = file.root() else {
        return;
    };
    let mut groups = vec![root];
    let mut left = MAX_MEMBERS;
    while let Some(group) = groups.pop() {
        for attribute in group.attr_views().unwrap_or_default() {
            let _ = attribute.as_strings();
        }
        for name in group.member_names().unwrap_or_default() {
            if left == 0 {
                return;
            }
            left -= 1;
            groups.extend(group.group(&name));
            let Ok(info) = group.dataset_info(&name) else {
                continue;
            };
            let _ = group.dataset(&name);
            let slab: Vec<_> = info
                .shape()
                .iter()
                .map(|&n| oxih5::DimSelection {
                    start: n as u64 / 3,
                    stride: 2,
                    count: n as u64 / 4,
                    block: 1,
                })
                .collect();
            let _ = group.dataset_hyperslab(&name, &slab);
            let _ = file.dataset_strings(&name);
            let _ = file.dataset_vlen_sequences(&name);
            let _ = file.chunk_locations(&name);
        }
    }
});
