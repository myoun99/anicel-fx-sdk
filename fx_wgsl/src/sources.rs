//! The SDK's plugins as source — its examples (`anicel_fx/examples`)
//! and the shaders the check and the run are held to (`fixtures/`) — for a
//! host's tests that open what the SDK opens, read from the tag the host
//! takes and never from a copy of its own (Anicel's engine, card
//! the-fx-sdk-zip-has-no-public-path, 2026-12-09). Behind the
//! `test-sources` feature, so no host's build carries them; this crate's
//! own tests read them here too, so each file is named in one place.

/// An example plugin: its folder's name, its shader and its description.
#[derive(Clone, Copy, Debug)]
pub struct Example {
    pub name: &'static str,
    pub wgsl: &'static str,
    pub json: &'static str,
}

macro_rules! example {
    ($name:literal) => {
        Example {
            name: $name,
            wgsl: include_str!(concat!("../../anicel_fx/examples/", $name, "/plugin.wgsl")),
            json: include_str!(concat!("../../anicel_fx/examples/", $name, "/plugin.json")),
        }
    };
}

macro_rules! fixture {
    ($name:literal) => {
        include_str!(concat!("../fixtures/", $name, ".wgsl"))
    };
}

/// Blink.
pub const BLINK: Example = example!("blink");
/// Box blur.
pub const BLUR: Example = example!("blur");
/// Invert.
pub const INVERT: Example = example!("invert");
/// Iris.
pub const IRIS: Example = example!("iris");
/// Fill from a layer.
pub const LAYER: Example = example!("layer");
/// Ripple.
pub const RIPPLE: Example = example!("ripple");
/// Shadow.
pub const SHADOW: Example = example!("shadow");
/// Shared box blur.
pub const SHARED_BLUR: Example = example!("shared_blur");

/// Every example, by its folder's name.
pub const EXAMPLES: [Example; 8] = [BLINK, BLUR, INVERT, IRIS, LAYER, RIPPLE, SHADOW, SHARED_BLUR];

/// Reads one of its layers far, on one side alone.
pub const BESIDE: &str = fixture!("beside");
/// Moves each pixel by what the input holds — each read hangs on the one
/// before it.
pub const DISPLACE: &str = fixture!("displace");
/// Never ends, in its render and in its reach — what the count cuts.
pub const ENDLESS: &str = fixture!("endless");
/// Halves the red channel through a float.
pub const FLOAT: &str = fixture!("float");
/// A group's sum through its workgroup's memory and barriers.
pub const GROUP_SUM: &str = fixture!("group_sum");
/// Counts by atomics, read only after a barrier.
pub const HISTOGRAM: &str = fixture!("histogram");
/// The input mirrored across the column a value names.
pub const MIRROR: &str = fixture!("mirror");
/// A blur along a group's row, each pixel read once and shared.
pub const ROW_BLUR: &str = fixture!("row_blur");

/// Every fixture, by its file's name.
pub const FIXTURES: [(&str, &str); 8] = [
    ("beside", BESIDE),
    ("displace", DISPLACE),
    ("endless", ENDLESS),
    ("float", FLOAT),
    ("group_sum", GROUP_SUM),
    ("histogram", HISTOGRAM),
    ("mirror", MIRROR),
    ("row_blur", ROW_BLUR),
];
