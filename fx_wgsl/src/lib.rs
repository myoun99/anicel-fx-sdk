//! A GPU fx plugin (fx spec 2): one WGSL compute kernel, read, checked and
//! counted here before any device compiles it — the same function for the
//! host that opens a plugin and the SDK's check command (design 2/3 ③,
//! an-endless-plugin-stalls-the-app).
//!
//! 🗣️Q4 (유저 2026-11-08): plugins are GPU kernels (WGSL), not WebAssembly
//! or native libraries. A plugin is `plugin.wgsl` with
//! `@compute fn anicel_render(@builtin(global_invocation_id) …)`, one
//! invocation per output pixel, and `fn anicel_reach() -> u32`, how many
//! pixels past each edge it reads — or `-> vec4<u32>`, each edge its own;
//! it reaches its pictures and values through the host's prelude
//! (prelude.wgsl) alone.
//!
//! 🗣️Q1 · Q19: a plugin that does not end is cut, at the same place on
//! every device. count.rs puts a charge at the top of every loop — the
//! turn's size in IR, fixed by the source — against each invocation's
//! share: one pixel's, the setting itself (🗣️Q19, 유저 2026-11-10 16:36 —
//! ↩️the limit over the pixels till then, Q5). Straight code is bounded by
//! the program's size and WGSL has no recursion, so every invocation ends.
//!
//! 🗣️a-plugin-render-makes-its-buffers-anew-each-time-Q1 (유저 2026-12-18:
//! 「플러그인이 자기 몫을 적는다」, 「제일 근본적인 해결이면 문제없음」): a
//! plugin may say what a pixel of it spends at the most for the values it
//! is handed — `fn anicel_spends() -> u32` —, and is held to that where it
//! is less than the share ([`Kernel::held`]), so a host sends the device as
//! much of a picture at a time as such a pixel allows ([`Kernel::most`]).
//! ⛔No number beside the description: what a pixel spends hangs on the
//! values — a blur of radius 64 spends two hundred times what one of 4
//! does — and one number for every value is the dearest's.
//!
//! 🗣️-Q14 · -Q15 · -Q16 (유저 2026-11-10: 「권고대로 — 네 묶음 그대로」,
//! 「그리는 코드에서만 float 를 연다」, 「기기 최대까지 열고 얼마나 쓸지는
//! 만드는 사람이 고른다」): what a plugin draws with is its maker's — floats,
//! a group's shared memory, barriers and atomics as WGSL has them — but for
//! what would stop the app (group.rs ⓐ). ↩️The integer law held it all till
//! 2.5.0 (gpu-int-spec-canvas). A float is answered alike everywhere, each
//! operation on one put through the host's own (same.rs). Where a line may be
//! answered otherwise on another device, the check says which and why
//! ([`Kernel::differs`]); a plugin with no such line draws the same picture
//! on every one, and the CPU's run of it is the reference its GPU's is held
//! to. What the host
//! asks before it draws is integers still: the chain's plan is made of it,
//! on the CPU, before anything is dispatched.
//!
//! The CPU runs the same counted module as the device (run.rs), each
//! invocation of a group on its own thread, and meets them at each barrier.

// The checkout this crate is built from, different in each: a build that
// another checkout left in the shared target folder is built again here,
// never run as this one's (gpu_engine's kernels/shared/one_checkout.rs).
const _CHECKOUT: Option<&str> = option_env!("QA_CHECKOUT");

mod anicel;
mod answer;
mod check;
mod count;
mod frame;
mod group;
mod run;
mod same;
mod scan;
mod uniform;
mod walk;

#[cfg(any(test, feature = "test-sources"))]
pub mod sources;
#[cfg(test)]
mod same_tests;
#[cfg(test)]
mod tests;

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

pub use anicel::Anicel;
pub use check::{Asks, Differs, EVERY_DEVICE};
pub use frame::{Bound, CHUNK_WORD, Cut, FRAME, Frame, INPUT, OUTPUT, ROWS, TOLD, TOLD_WORDS, Value};

/// The host's prelude, appended after every plugin's source.
pub const PRELUDE: &str = include_str!("prelude.wgsl");

/// The entry point a plugin draws with.
pub const RENDER: &str = "anicel_render";

/// The function a plugin answers its reach with.
pub const REACH: &str = "anicel_reach";

/// The function a plugin may say with what a pixel of it spends at the most
/// ([`Kernel::held`]).
pub const SPENDS: &str = "anicel_spends";

/// The prelude's words for the moment a frame is at: its number and its
/// time. The rate and the scale are the cut's and the canvas's, alike at
/// every frame of it.
const MOMENT: [&str; 2] = ["anicel_frame", "anicel_time"];

/// Why a plugin was not opened, and where in its source when a place is
/// known (1-based; 0 when none is).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub line: u32,
    pub column: u32,
    pub why: String,
}

impl Refusal {
    fn nowhere(why: impl Into<String>) -> Self {
        Refusal { line: 0, column: 0, why: why.into() }
    }

    fn at(source: &str, span: naga::Span, why: impl Into<String>) -> Self {
        match span.to_range() {
            Some(range) if range.start < source.len() => {
                let location = span.location(source);
                Refusal { line: location.line_number, column: location.line_position, why: why.into() }
            }
            _ => Refusal::nowhere(why),
        }
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.line == 0 {
            write!(f, "{}", self.why)
        } else {
            write!(f, "{}:{}: {}", self.line, self.column, self.why)
        }
    }
}

/// A loop of a plugin's: the line it is written on (1-based), and what one
/// turn of it spends of an invocation's share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loop {
    pub line: u32,
    pub turn: u64,
}

/// An opened plugin: its source as the device compiles it, and the
/// counted module the CPU runs, its floats answered alike in both.
pub struct Kernel {
    source: String,
    module: naga::Module,
    info: ModuleInfo,
    loops: Vec<Loop>,
    /// What an invocation of the render runs once, and whether it comes to
    /// a loop ([`Kernel::most`]).
    straight: u64,
    spends: bool,
    /// Whether the plugin has an [`SPENDS`] ([`Kernel::held`]).
    says: bool,
    needs: Anicel,
    differs: Vec<Differs>,
    asks: Asks,
    cut: bool,
    moment: bool,
    shares: bool,
    floats: bool,
}

impl Kernel {
    /// The lines a device answers its own way, and why, in the order they
    /// are written — so another may draw them otherwise. A plugin with none
    /// draws the same picture on every device.
    pub fn differs(&self) -> &[Differs] {
        &self.differs
    }

    /// What the plugin asks of a device: one that gives less
    /// ([`Asks::past`]) does not run it, and every one that Anicel opens on
    /// gives [`EVERY_DEVICE`].
    pub fn asks(&self) -> Asks {
        self.asks
    }

    /// The WGSL the device compiles — the plugin with its charges, or with
    /// none where it was opened not to be cut ([`open_uncut`]), then the
    /// prelude. Of a plugin that holds a float, that with each operation on
    /// one put through the host's (same.rs), as naga writes it.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Whether the device's run is cut once an invocation spends its
    /// share: false for a plugin opened by [`open_uncut`].
    pub fn cut(&self) -> bool {
        self.cut
    }

    /// The plugin's loops, in the order they are written.
    pub fn loops(&self) -> &[Loop] {
        &self.loops
    }

    /// The most an invocation of the render runs on `share`: its straight
    /// code, which runs once and spends nothing, and the share where it
    /// comes to a loop — loops alone spend one. What a host sizes a
    /// dispatch by: a plugin without a loop is its straight code whatever
    /// the share.
    pub fn most(&self, share: u32) -> u32 {
        let spent = if self.spends { share } else { 0 };
        u32::try_from(self.straight).unwrap_or(u32::MAX).saturating_add(spent)
    }

    /// The first Anicel that reads the plugin — by what it uses of this
    /// spec, whatever its maker says ([`Anicel`]).
    pub fn needs(&self) -> Anicel {
        self.needs
    }

    /// Whether the plugin reads the moment — the frame's number or its
    /// time. One that does not draws the same picture of the same values
    /// at every frame, so the host keeps one step of it for them all
    /// (card a-plugin-step-is-keyed-by-a-moment-it-may-not-read).
    pub fn reads_the_moment(&self) -> bool {
        self.moment
    }

    /// Whether the plugin keeps a memory its group shares: a pixel of one
    /// may draw from what any invocation of its group read, so how far a
    /// pixel's own invocation read ([`TOLD`]) does not bound what it draws
    /// from, and the host runs such a plugin over its whole output.
    /// ⚖️Card first-ink ② (design accepted by 관제 2026-11-25 07:3x): the
    /// reach widened by a group's size would bound such a pixel too — a
    /// second law, for the few plugins that share, not taken.
    pub fn shares_a_group(&self) -> bool {
        self.shares
    }

    /// Whether the plugin holds a float. Each operation on one is answered
    /// by the host's (same.rs), and those stand on a device's own sum and
    /// product being the nearest float — which no specification says and
    /// every device met does —, so the host asks its device that before it
    /// draws with such a plugin.
    pub fn holds_floats(&self) -> bool {
        self.floats
    }

    /// The counted module, validated.
    pub fn module(&self) -> &naga::Module {
        &self.module
    }

    /// The module's validation info.
    pub fn info(&self) -> &ModuleInfo {
        &self.info
    }

    /// The render entry point's workgroup size.
    pub fn workgroup_size(&self) -> [u32; 3] {
        self.render_entry().workgroup_size
    }

    fn render_entry(&self) -> &naga::EntryPoint {
        &self.module.entry_points[self.render_index()]
    }

    fn render_index(&self) -> usize {
        self.module.entry_points.iter().position(|entry| entry.name == RENDER).expect("the check found it")
    }
}

/// Reads `plugin`, checks it, counts its loops and reads the counted
/// source again — the kernel, or why not.
pub fn open(plugin: &str) -> Result<Kernel, Refusal> {
    opened(plugin, true)
}

/// [`open`], the device's source left without its charges: no run of it
/// is cut on the device. 🗣️an-endless-plugin-stalls-the-app-Q18 (유저
/// 2026-11-10): 「기본은 끊고, 설정에 『끊지 않음』을 더한다」 — the CPU's
/// module is counted all the same, so the reach still ends at the share
/// it is given.
pub fn open_uncut(plugin: &str) -> Result<Kernel, Refusal> {
    opened(plugin, false)
}

fn opened(written: &str, cut: bool) -> Result<Kernel, Refusal> {
    let plugin = &*scan::overrides_are_constants(written).map_err(|at| {
        let span = naga::Span::new(at as u32, at as u32 + 1);
        Refusal::at(written, span, "an `override` says what it is, `= …`: the host sets none")
    })?;
    let (module, info) = read(&format!("{plugin}\n{PRELUDE}"), plugin)?;
    let mut found = check::check(&module, &info, plugin)?;
    if plugin != written {
        found.opened();
    }
    let (late, stay) = same::put_off(plugin, &found.folded);
    stay.into_iter().for_each(|offset| found.stays_folded(offset));
    let plugin = &*late;
    let shares = !group::shared_of(&module, plugin).is_empty();
    let answers = Answers { floats: found.floats, switches: shares && same::chooses(&module) };
    let (module, info) = if answers.floats { read(&answers.after(plugin), plugin)? } else { (module, info) };
    let (counted, loops) = count::count(&module, &info, plugin, true);
    let (counted, counted_module, counted_info) = answers.reread(counted)?;
    let straight = count::straight(&counted_module, &counted_info);
    let spends = count::loops(&counted_module, &counted_module.entry_points[0].function);
    let source = if cut { counted } else { answers.reread(count::count(&module, &info, plugin, false).0)?.0 };
    let (source, counted_module, counted_info) = answers.given(source, counted_module, counted_info)?;
    let called = |name: &str| calls(&module, plugin, &|called| called == name);
    let has = |name: &str| check::answers(&module, plugin, name).is_some();
    Ok(Kernel {
        source,
        straight,
        spends,
        module: counted_module,
        info: counted_info,
        loops,
        says: has(SPENDS),
        needs: anicel::needed(|name| has(name) || called(name)).max(found.since),
        differs: found.differs,
        asks: group::asks(&module, &module.entry_points[0], plugin),
        cut,
        moment: MOMENT.iter().any(|name| called(name)),
        shares,
        floats: found.floats,
    })
}

/// What of a plugin the host answers itself (same.rs), so that every device
/// draws it alike.
#[derive(Clone, Copy)]
struct Answers {
    floats: bool,
    switches: bool,
}

impl Answers {
    /// `plugin`'s text with the host's after it: the answers to its floats
    /// too where it holds one.
    fn after(self, plugin: &str) -> String {
        let library = if self.floats { same::LIBRARY } else { "" };
        format!("{plugin}\n{PRELUDE}{library}")
    }

    /// The host's edit of a plugin's text, read again.
    fn reread(self, edited: String) -> Result<(String, naga::Module, ModuleInfo), Refusal> {
        let text = self.after(&edited);
        let (module, info) = read(&text, &text).map_err(broke)?;
        Ok((text, module, info))
    }

    /// The `source` the device is given and the `module` the CPU runs, both
    /// answered: as they are where the host answers nothing of them.
    fn given(
        self,
        source: String,
        module: naga::Module,
        info: ModuleInfo,
    ) -> Result<(String, naga::Module, ModuleInfo), Refusal> {
        if !self.floats && !self.switches {
            return Ok((source, module, info));
        }
        let made = |made: naga::Module| {
            let info = validated(&made, Capabilities::empty());
            let info = info.map_err(|error| broke(Refusal::nowhere(error.as_inner().to_string())))?;
            Ok::<_, Refusal>((made, info))
        };
        let (drawn, drawn_info) = read(&source, &source).map_err(broke)?;
        let (drawn, drawn_info) = made(same::drawn_alone(&same::alike(&drawn, &drawn_info, self.floats)))?;
        let source = same::written(&drawn, &drawn_info).map_err(|error| broke(Refusal::nowhere(error.to_string())))?;
        let (module, info) = made(same::alike(&module, &info, self.floats))?;
        Ok((source, module, info))
    }
}

/// Why a plugin the check let through was not opened after all.
fn broke(refusal: Refusal) -> Refusal {
    Refusal::nowhere(format!("the host's counting broke the plugin: {refusal}"))
}

/// Whether a function of the plugin's calls one whose name `is` says yes
/// to. A call no invocation comes to counts: it is what the plugin says it
/// reads — the moment ([`MOMENT`]), which is reached no other way, a plugin
/// naming none of the host's bindings (check.rs) —, and what an Anicel that
/// has no such function refuses.
fn calls(module: &naga::Module, plugin: &str, is: &impl Fn(&str) -> bool) -> bool {
    let asks = |statement: &naga::Statement| match statement {
        naga::Statement::Call { function, .. } => module.functions[*function].name.as_deref().is_some_and(is),
        _ => false,
    };
    let functions = &module.functions;
    let own = functions.iter().filter(|(handle, _)| check::is_plugins(functions.get_span(*handle), plugin));
    let entries = module.entry_points.iter().map(|entry| &entry.function);
    own.map(|(_, function)| function).chain(entries).any(|function| walk::holds(&function.body, &asks))
}

/// Parses and validates `whole`, placing an error in `plugin` (its first
/// part) where it lies there.
fn read(whole: &str, plugin: &str) -> Result<(naga::Module, ModuleInfo), Refusal> {
    let module = naga::front::wgsl::parse_str(whole).map_err(|error| match error.location(whole) {
        Some(location) if (location.offset as usize) < plugin.len() => Refusal {
            line: location.line_number,
            column: location.line_position,
            why: error.message().to_string(),
        },
        _ => Refusal::nowhere(error.emit_to_string(whole)),
    })?;
    let info = validated(&module, Capabilities::SHADER_FLOAT16_IN_FLOAT32).map_err(|error| {
        let why = error.as_inner().to_string();
        match error.spans().next() {
            Some((span, _)) => Refusal::at(plugin, *span, why),
            None => Refusal::nowhere(why),
        }
    })?;
    Ok((module, info))
}

/// `module`'s info, or why it is not valid — by the rules of a device that
/// gives `past` WebGPU's own: nothing where a device is given it, and in
/// what a plugin writes the builtins of half floats, which naga counts to
/// that and the host answers in integers (same.wgsl).
fn validated(
    module: &naga::Module,
    past: Capabilities,
) -> Result<ModuleInfo, naga::WithSpan<naga::valid::ValidationError>> {
    Validator::new(ValidationFlags::all(), past).validate(module)
}
