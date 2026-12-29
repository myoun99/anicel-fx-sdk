//! The `anicel-fx` command's work: a plugin's folder checked by what
//! Anicel itself reads a plugin with (fx_wgsl — the same refusal, in the
//! same words), and packed into the `.anifx` Anicel opens.
//!
//! SPDX-License-Identifier: MIT
//! Copyright (c) 2026 PARK GUNWOO — this folder's LICENSE.
//!
//! 🗣️유저 fx-plugin-sdk-publish-Q10 (2026-12-02, 「2번으로 가자」): the
//! SDK's check and pack are Rust a maker builds, on the source the app
//! checks with. ⛔The description (plugin.json) is checked by the app
//! alone, when the file is opened: its law is the app's
//! (lib/src/models/fx_plugin_description.dart), and a second reading of it
//! here would be a copy that parts from it. What [`pack`] adds to it — the
//! Anicel the plugin needs — it adds at its end, reading none of it.

// The checkout this crate is built from, different in each: a build that
// another checkout left in the shared target folder is built again here,
// never run as this one's (gpu_engine's kernels/shared/one_checkout.rs).
const _CHECKOUT: Option<&str> = option_env!("QA_CHECKOUT");

use std::path::Path;

/// Where an `.anifx` keeps the plugin's WGSL, and the folder it is packed
/// from (fx_plugin_bundle.dart, which reads both names).
pub const SOURCE: &str = "plugin.wgsl";

/// Where an `.anifx` keeps what the plugin says of itself.
pub const DESCRIPTION: &str = "plugin.json";

/// The plugin's WGSL in `folder`, checked: its text, or what the command
/// says of it — the app's own refusal, at the line and column it names.
pub fn check(folder: &Path) -> Result<String, String> {
    opened(folder).map(|(source, _)| source)
}

/// What the command says of a plugin [`check`] passes: ok, the first Anicel
/// that reads it, and under it each of its loops with what a turn of it
/// spends — what a maker adds up in `anicel_spends` —, the lines another
/// device may draw otherwise, a why with every line it holds for, and what
/// it asks of a device past what every one gives.
///
/// 🗣️an-endless-plugin-stalls-the-app-Q14 (유저 2026-11-10): 「기기마다 같게
/// 할수있는 방법만 확실하면됨. 그걸 안내한다거나?」 — a plugin with no such
/// line draws the same picture on every device.
pub fn said(folder: &Path) -> Result<String, String> {
    let (_, kernel) = opened(folder)?;
    let path = folder.join(SOURCE);
    let mut said = format!("{}: ok, for Anicel {} and later", folder.display(), kernel.needs());
    for l in kernel.loops() {
        said += &format!("\n{}:{}: a turn of this loop spends {}", path.display(), l.line, l.turn);
    }
    let mut whys: Vec<&str> = Vec::new();
    for differs in kernel.differs() {
        if !whys.contains(&differs.why) {
            whys.push(differs.why);
        }
    }
    for why in whys {
        let lines: Vec<u32> = kernel.differs().iter().filter(|differs| differs.why == why).map(|differs| differs.line).collect();
        said += &format!("\n{}:{}: another device may draw it otherwise — {why}", path.display(), spans(&lines));
    }
    for asked in kernel.asks().past(&fx_wgsl::EVERY_DEVICE) {
        said += &format!("\n{}: a device may give less — {asked}", path.display());
    }
    Ok(said)
}

/// `lines`, which rise, as they are read out: `4, 7-9`.
fn spans(lines: &[u32]) -> String {
    let runs = lines.chunk_by(|line, next| line + 1 == *next);
    let said = runs.map(|run| match *run {
        [first, .., last] => format!("{first}-{last}"),
        [only] => only.to_string(),
        [] => String::new(),
    });
    said.collect::<Vec<_>>().join(", ")
}

/// The plugin's WGSL in `folder` and what it opens as, or what the command
/// says of it.
fn opened(folder: &Path) -> Result<(String, fx_wgsl::Kernel), String> {
    let path = folder.join(SOURCE);
    let source = text(&path)?;
    match fx_wgsl::open(&source) {
        Ok(kernel) => Ok((source, kernel)),
        Err(refusal) if refusal.line == 0 => Err(format!("{}: {refusal}", path.display())),
        Err(refusal) => Err(format!("{}:{refusal}", path.display())),
    }
}

/// What a packed description says the Anicel the plugin needs under.
pub const ANICEL: &str = "anicel";

/// `folder` packed as an `.anifx`: its WGSL once [`check`] passes it, and
/// its description with the Anicel the plugin needs said in it
/// ([`fx_wgsl::Kernel::needs`]).
pub fn pack(folder: &Path) -> Result<Vec<u8>, String> {
    let (source, kernel) = opened(folder)?;
    let path = folder.join(DESCRIPTION);
    let description = needing(&text(&path)?, kernel.needs())
        .ok_or_else(|| format!("{}: not a JSON object", path.display()))?;
    Ok(zip(&[(SOURCE, source.as_bytes()), (DESCRIPTION, description.as_bytes())]))
}

/// `description` with [`ANICEL`] said last in it — none where it ends no
/// JSON object. Last, because a reader keeps the last of a name said twice
/// (Dart's `jsonDecode`, as JavaScript's): the plugin needs what it uses,
/// whatever its maker wrote there.
fn needing(description: &str, anicel: fx_wgsl::Anicel) -> Option<String> {
    let fields = description.trim_end().strip_suffix('}')?.trim_end();
    Some(format!("{fields},\n  \"{ANICEL}\": \"{anicel}\"\n}}\n"))
}

/// A file's text — the app reads both files as UTF-8.
fn text(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    String::from_utf8(bytes).map_err(|_| format!("{}: not UTF-8", path.display()))
}

/// A zip of `entries`, each stored as it is: no compression, and the same
/// bytes for the same files on every machine — no clock is written (each
/// entry is dated 1980-01-01, the format's first day).
pub fn zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
    const DATE: u16 = (1 << 5) | 1;
    let mut out = Vec::new();
    let mut central = Vec::new();
    for &(name, data) in entries {
        let offset = out.len() as u32;
        let crc = crc32fast::hash(data);
        let size = data.len() as u32;
        let head = |signature: u32| {
            let mut bytes = signature.to_le_bytes().to_vec();
            if signature == CENTRAL {
                bytes.extend(20u16.to_le_bytes());
            }
            for word in [10u16, 0, 0, 0, DATE] {
                bytes.extend(word.to_le_bytes());
            }
            for word in [crc, size, size] {
                bytes.extend(word.to_le_bytes());
            }
            bytes.extend((name.len() as u16).to_le_bytes());
            bytes.extend(0u16.to_le_bytes());
            bytes
        };
        out.extend(head(LOCAL));
        out.extend(name.as_bytes());
        out.extend(data);
        central.extend(head(CENTRAL));
        for word in [0u16, 0, 0] {
            central.extend(word.to_le_bytes());
        }
        central.extend(0u32.to_le_bytes());
        central.extend(offset.to_le_bytes());
        central.extend(name.as_bytes());
    }
    let start = out.len() as u32;
    let count = entries.len() as u16;
    out.extend(&central);
    out.extend(END.to_le_bytes());
    for word in [0u16, 0, count, count] {
        out.extend(word.to_le_bytes());
    }
    out.extend((central.len() as u32).to_le_bytes());
    out.extend(start.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out
}

/// The zip format's signatures: an entry's own header, its record in the
/// central directory, and the directory's end.
const LOCAL: u32 = 0x0403_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const END: u32 = 0x0605_4b50;

#[cfg(test)]
mod tests;
