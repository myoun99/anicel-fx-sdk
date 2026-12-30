use std::path::PathBuf;

use fx_wgsl::{Frame, Value};

use crate::{DESCRIPTION, SOURCE, check, needing, pack, said, zip};

/// This crate's folder in the checkout the test runs in, read when it runs
/// (gpu_engine's kernels/shared/one_checkout.rs).
fn crate_dir() -> PathBuf {
    PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo runs the test"))
}

/// The SDK's examples, each a plugin's folder.
fn examples() -> Vec<PathBuf> {
    let folder = crate_dir().join("examples");
    let mut found: Vec<PathBuf> = std::fs::read_dir(&folder)
        .expect("the examples")
        .map(|entry| entry.expect("an example").path())
        .collect();
    found.sort();
    found
}

fn example(name: &str) -> PathBuf {
    crate_dir().join("examples").join(name)
}

#[test]
fn every_example_is_checked_clean_and_says_what_it_is() {
    let names: Vec<_> = examples().iter().map(|e| e.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, ["blink", "blur", "invert", "iris", "layer", "ripple", "shadow", "shared_blur"]);
    for folder in examples() {
        check(&folder).unwrap_or_else(|why| panic!("{why}"));
        assert!(folder.join(DESCRIPTION).is_file(), "{}", folder.display());
        // As git hands it to every checkout (.gitattributes): packed with
        // CRLF, an example packs on a Windows checkout to other bytes than
        // on every other.
        for file in [SOURCE, DESCRIPTION] {
            let path = folder.join(file);
            let bytes = std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            assert!(!bytes.contains(&b'\r'), "{}: CRLF — .gitattributes keeps the examples LF", path.display());
        }
    }
}

#[test]
fn the_command_says_what_a_turn_of_each_loop_spends() {
    let (blur, invert) = (example("blur"), example("invert"));
    let kernel = fx_wgsl::open(&check(&blur).unwrap()).unwrap();
    let [outer, inner] = kernel.loops() else { panic!("Box blur's two loops: {:?}", kernel.loops()) };
    let path = blur.join(SOURCE);
    let expected = [
        format!("{}: ok, for Anicel 1.0.1 and later", blur.display()),
        format!("{}:{}: a turn of this loop spends {}", path.display(), outer.line, outer.turn),
        format!("{}:{}: a turn of this loop spends {}", path.display(), inner.line, inner.turn),
    ];
    assert_eq!(said(&blur).unwrap(), expected.join("\n"));
    let source = std::fs::read_to_string(&path).unwrap();
    for (l, var) in [(outer, "dy"), (inner, "dx")] {
        let line = source.lines().nth(l.line as usize - 1).unwrap();
        assert!(line.contains(&format!("for (var {var} =")), "line {}: {line}", l.line);
    }
    let ok = format!("{}: ok, for Anicel 1.0.0 and later", invert.display());
    assert_eq!(said(&invert).unwrap(), ok, "it has no loop");
}

#[test]
fn the_command_says_what_another_device_may_draw_otherwise() {
    // Every example draws alike everywhere, Ripple with its floats too.
    for folder in examples() {
        assert!(!said(&folder).unwrap().contains("may"), "{}", folder.display());
    }
    assert!(said(&example("ripple")).unwrap().ends_with("ok, for Anicel 1.0.2 and later"));
    // The lines that hold one thing are told of in runs of them.
    let room = room("otherwise");
    let consts = "const a = sin(0.5);\nconst b = cos(0.5);\n\nconst c = exp(0.5);\n";
    let source = "fn anicel_reach() -> u32 { return 0u; }\n@compute @workgroup_size(8, 8)\n\
                  fn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) { anicel_out(u32(a + b + c)); }\n";
    std::fs::write(room.join(SOURCE), format!("{consts}{source}")).unwrap();
    let told = said(&room).unwrap();
    let floats = told.lines().nth(1).expect("a line of what may differ");
    let why = "plugin.wgsl:1-2, 4: another device may draw it otherwise — worked out from numbers alone";
    assert!(floats.contains(why), "{told}");
}

#[test]
fn the_command_says_what_a_device_may_give_less_of() {
    let room = room("large");
    let source = "var<workgroup> kept: array<u32, 512>;\nfn anicel_reach() -> u32 { return 0u; }\n\
                  @compute @workgroup_size(32, 16)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {\n  kept[0] = 1u;\n\n  kept[1] = 1u;\n}\n";
    std::fs::write(room.join(SOURCE), source).unwrap();
    let path = room.join(SOURCE);
    let said = said(&room).unwrap();
    let lines: Vec<_> = said.lines().collect();
    assert_eq!(lines.len(), 3, "{said}");
    assert!(lines[1].starts_with(&format!("{}:5, 7: another device may", path.display())), "{said}");
    assert_eq!(lines[2], format!("{}: a device may give less — 512 invocations a group, of 256", path.display()));
}

/// A packed file's description, as its entry holds it: the last entry's
/// bytes, stored, up to the directory.
fn described(packed: &[u8]) -> String {
    let word = |at: usize| u32::from_le_bytes(packed[at..at + 4].try_into().unwrap()) as usize;
    let first = 30 + SOURCE.len() + word(18);
    let from = first + 30 + DESCRIPTION.len();
    String::from_utf8(packed[from..from + word(first + 18)].to_vec()).unwrap()
}

#[test]
fn a_packed_plugin_says_the_anicel_it_needs_last_in_its_description() {
    for folder in examples() {
        let name = folder.file_name().unwrap().to_string_lossy().into_owned();
        let needs = match &*name {
            "ripple" => "1.0.2",
            "blur" | "shared_blur" => "1.0.1",
            _ => "1.0.0",
        };
        let own = std::fs::read_to_string(folder.join(DESCRIPTION)).unwrap();
        let fields = own.trim_end().strip_suffix("\n}").expect("an example ends its object on a line");
        assert_eq!(described(&pack(&folder).unwrap()), format!("{fields},\n  \"anicel\": \"{needs}\"\n}}\n"), "{name}");
    }
}

#[test]
fn what_a_maker_writes_is_followed_by_what_the_plugin_needs() {
    let needs = fx_wgsl::Anicel(1, 0, 1);
    let said = needing("{\"anicel\": \"0.1.0\", \"spec\": 2}\n\n", needs);
    assert_eq!(said.as_deref(), Some("{\"anicel\": \"0.1.0\", \"spec\": 2,\n  \"anicel\": \"1.0.1\"\n}\n"));
    for none in ["", "[1]", "{\"spec\": 2} no"] {
        assert_eq!(needing(none, needs), None, "{none:?}");
    }
}

#[test]
fn a_description_that_is_no_object_is_not_packed() {
    let room = room("no_object");
    std::fs::copy(example("invert").join(SOURCE), room.join(SOURCE)).unwrap();
    std::fs::write(room.join(DESCRIPTION), "[]\n").unwrap();
    assert_eq!(pack(&room).err(), Some(format!("{}: not a JSON object", room.join(DESCRIPTION).display())));
}

#[test]
fn a_refusal_is_the_apps_own_at_its_place_in_the_file() {
    let room = room("refused");
    let source = "fn anicel_reach() -> u32 {\n  return u32(0.5);\n}\n\n@compute @workgroup_size(8, 8)\nfn anicel_render(@builtin(global_invocation_id) at: vec3<u32>) {\n}\n";
    std::fs::write(room.join(SOURCE), source).unwrap();
    let refusal = fx_wgsl::open(source).err().expect("a float in the reach is refused");
    assert_ne!(refusal.line, 0, "the check names the place");
    let why = format!("{}:{}:{}: {}", room.join(SOURCE).display(), refusal.line, refusal.column, refusal.why);
    assert_eq!(check(&room), Err(why.clone()));
    assert_eq!(said(&room), Err(why), "what the command says of it");
}

#[test]
fn a_shader_the_check_refuses_is_not_packed() {
    let room = room("unpacked");
    std::fs::write(room.join(SOURCE), "fn anicel_reach() -> f32 { return 0.5; }\n").unwrap();
    std::fs::copy(example("invert").join(DESCRIPTION), room.join(DESCRIPTION)).unwrap();
    assert_eq!(pack(&room).err(), check(&room).err(), "refused in the check's words");
    assert!(pack(&room).is_err());
}

#[test]
fn a_folder_without_its_description_is_not_packed() {
    let room = room("undescribed");
    std::fs::copy(example("invert").join(SOURCE), room.join(SOURCE)).unwrap();
    let said = pack(&room).expect_err("no description");
    assert!(said.starts_with(&room.join(DESCRIPTION).display().to_string()), "{said}");
}

// ↩️The packed Shadow was held here to the file the app's test opens, by a
// path out of this folder into the app's repository. Moved out of it, the
// SDK holds no file of the app's: the app, which keeps that file, holds it
// to this pack from the tag it takes (the-fx-sdk-zip-has-no-public-path,
// 2026-12-09).

#[test]
fn a_zip_is_its_entries_stored_with_their_checksums() {
    let bytes = zip(&[("a.txt", b"hi"), ("b", b"")]);
    // An entry: its header, its name, its bytes as they are.
    assert_eq!(&bytes[0..4], &[0x50, 0x4b, 0x03, 0x04]);
    assert_eq!(u16::from_le_bytes([bytes[8], bytes[9]]), 0, "stored");
    assert_eq!(u32::from_le_bytes(bytes[14..18].try_into().unwrap()), crc32fast::hash(b"hi"));
    assert_eq!(&bytes[30..35], b"a.txt");
    assert_eq!(&bytes[35..37], b"hi");
    // The directory's end: two entries, where the directory starts.
    let end = bytes.len() - 22;
    assert_eq!(&bytes[end..end + 4], &[0x50, 0x4b, 0x05, 0x06]);
    assert_eq!(u16::from_le_bytes([bytes[end + 10], bytes[end + 11]]), 2);
    let start = u32::from_le_bytes(bytes[end + 16..end + 20].try_into().unwrap()) as usize;
    assert_eq!(&bytes[start..start + 4], &[0x50, 0x4b, 0x01, 0x02]);
    assert_eq!(zip(&[("a.txt", b"hi"), ("b", b"")]), bytes, "no clock in it");
}

/// The Shadow example run as the app's CPU runs it: an opaque red pixel
/// at (0, 0), moved 2 across and 1 down in black at 0.6.
#[test]
fn the_shadow_draws_the_picture_over_its_moved_alpha() {
    let source = check(&example("shadow")).unwrap();
    let kernel = fx_wgsl::open(&source).unwrap();
    let mut input = vec![0u32; 16];
    input[0] = 0xff00_00ff;
    let black = (0.6f64 * 65535.0).round() as i32;
    let values = [[2 << 16, 0, 0, 0], [1 << 16, 0, 0, 0], [0, 0, 0, black]].map(|words| Value { words, ..Value::default() });
    let frame = |scale_q16: i32| Frame {
        size: [4, 4],
        out_origin: [0, 0],
        out_size: [4, 4],
        in_origin: [0, 0],
        in_size: [4, 4],
        frame: 0,
        time_q16: 0,
        rate_q16: 24 << 16,
        scale_q16,
        fuel: 1 << 20,
        input: &input,
        rows: &[],
        values: &values,
    };
    let mut output = vec![0u32; 16];
    kernel.render(&frame(1 << 16), &mut output).unwrap();
    let mut drawn = vec![0u32; 16];
    drawn[0] = 0xff00_00ff;
    // 0.6 of 255 is 153: the shadow's alpha where the picture's was 255.
    drawn[4 + 2] = 153 << 24;
    assert_eq!(output, drawn);
    assert_eq!(kernel.reach(&frame(1 << 16)), Ok([2; 4]), "as far as it moves");
    assert_eq!(kernel.reach(&frame(1 << 15)), Ok([1; 4]), "in output pixels: half the canvas's at half its scale");
}

/// A folder of this test's own, empty.
fn room(name: &str) -> PathBuf {
    let room = std::env::temp_dir().join(format!("anicel_fx_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&room);
    std::fs::create_dir_all(&room).unwrap();
    room
}
