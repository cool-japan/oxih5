#![no_main]
use libfuzzer_sys::fuzz_target;
use oxih5::{FileEditor, FileWriter, StorageLayout};
use oxih5_format::edit::{add_links, set_attributes, Changes, LinkTarget, ObjectHeader};

// Changes a file, first through the editor, then its groups and attributes in
// memory. The last byte chooses the sizes. Useful seeds are small real files.
fuzz_target!(|data: &[u8]| {
    let Some((&choice, data)) = data.split_last() else {
        return;
    };
    let Ok(file) = oxih5::File::open_from_bytes(data) else {
        return;
    };
    let file = file.with_max_read_bytes(Some(1 << 20));
    let names = file.dataset_names().unwrap_or_default();

    let links: Vec<_> = (0..1 + usize::from(choice) % 40)
        .map(|i| {
            let target = match i % 3 {
                0 => LinkTarget::Hard(96),
                1 => LinkTarget::Soft("/x".repeat(i)),
                _ if choice > 127 => LinkTarget::External {
                    file: "f".into(),
                    path: "p".repeat(200 * i),
                },
                _ => LinkTarget::Soft(String::new()),
            };
            (format!("new link {i}"), target)
        })
        .collect();
    let attributes: Vec<_> = (0..usize::from(choice) % 20)
        .map(|i| {
            let name = format!("a{i:02}");
            let mut message = vec![3, 0, 3, 0, 0, 0, 0, 0, 0];
            message.extend_from_slice(name.as_bytes());
            message.resize(20 + i * 400, 0);
            (name, message)
        })
        .collect();
    for path in std::iter::once("/").chain(names.iter().map(String::as_str)) {
        let Ok(address) = file.header_addr_of(path) else {
            continue;
        };
        let mut changes = Changes::new(data, data.len() as u64);
        let Ok(mut header) = ObjectHeader::read(&changes, address) else {
            continue;
        };
        let _ = add_links(&mut changes, &mut header, [4, 16], &links);
        let _ = set_attributes(&mut changes, &mut header, &attributes);
        let _ = header.write(&mut changes);
        let _ = changes.finish();
    }

    // Members and attributes for groups that exist and for new ones.
    let mut writer = FileWriter::new();
    let groups = file.root().and_then(|g| g.groups()).unwrap_or_default();
    let new = (0..usize::from(choice) % 20).map(|i| format!("new {i}"));
    for (i, group) in groups.into_iter().take(5).chain(new).enumerate() {
        let _ = writer.write_dataset_i32(&format!("{group}/added"), &[1; 9], &[9]);
        let _ = writer.set_chunking(&format!("{group}/added"), &[1 + i]);
        let _ = writer.create_vlen_string_dataset(&format!("{group}/text"), &["a", "bc"]);
        let _ = writer.set_shuffle(&format!("{group}/text"));
        let _ = writer.write_i64_attr(&group, "seen", 1);
        if let Some(name) = names.first() {
            let _ = writer.create_hard_link(&format!("{group}/alias"), name);
        }
    }
    let mut attributes = FileWriter::new();
    let _ = attributes.write_i64_array_attr("/", "numbers", &vec![1; usize::from(choice) * 40]);

    let path = std::env::temp_dir().join(format!("oxih5_fuzz_edit_{}", std::process::id()));
    if std::fs::write(&path, data).is_err() {
        return;
    }
    if let Ok(mut editor) = FileEditor::open(&path) {
        let _ = editor.add(&writer);
        for name in std::iter::once("/")
            .chain(names.iter().map(String::as_str))
            .take(20)
        {
            let _ = editor.set_attributes(name, &attributes);
        }
        for name in names.iter().take(20) {
            let Ok(info) = file.dataset_info(name) else {
                continue;
            };
            let shape = info.shape().to_vec();
            let bytes = shape
                .iter()
                .try_fold(info.dtype().stored_size().unwrap_or(0), |n, &d| {
                    n.checked_mul(d)
                });
            if bytes.is_none_or(|n| n > 1 << 16) {
                continue;
            }
            if let StorageLayout::Chunked(_) = info.layout() {
                let more: Vec<usize> = shape.iter().map(|&n| n + usize::from(choice % 7)).collect();
                let _ = editor.extend_dataset(name, &more);
            }
            let ranges: Vec<_> = shape.iter().map(|&n| n / 3..n / 2 + 1).collect();
            // Without any elements, their size and the other dimensions can be
            // anything.
            let size = info.dtype().stored_size().unwrap_or(0);
            let Some(len) = ranges
                .iter()
                .try_fold(size, |n, r| n.checked_mul(r.len()))
                .filter(|_| size <= 1 << 16)
                .filter(|&n| n <= 1 << 22)
            else {
                continue;
            };
            let _ = editor.write_dataset_slice(name, &ranges, &vec![choice; len]);
        }
    }
    let _ = std::fs::remove_file(&path);
});
