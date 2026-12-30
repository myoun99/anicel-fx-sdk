//! What a plugin may be (design 2/3 ③): over naga's own parse and the
//! validator wgpu runs, the host's shape — and what in it may draw
//! otherwise on another device.
//!
//! 🗣️an-endless-plugin-stalls-the-app-Q14 (유저 2026-11-10): 「권고대로 —
//! 네 묶음 그대로」, 「기기마다 같게 할수있는 방법만 확실하면됨. 그걸
//! 안내한다거나?」. ↩️Till 2.5.0 what a device settles its own way was
//! refused; the same judgements now open it and say so, each at its line
//! ([`Differs`]): a plugin they say nothing of draws the same picture on
//! every device.
//!
//! - ⛔What is still refused is what would stop the app of whoever opens
//!   the project, or take the host's place: a barrier the group does not
//!   meet together (group.rs ⓐ), an `anicel_` name, a binding of the
//!   plugin's own, a shape the host cannot dispatch.
//! - What the host asks before it draws ([`REACH`], [`SPENDS`]) is held to
//!   the integer law whole, with all it reads: the chain's plan is made of
//!   it, on the CPU, and one device's may not be another's (run.rs runs it).
//! - One entry point, `@compute fn anicel_render`, one deep, taking its
//!   `global_invocation_id`; `fn anicel_reach() -> u32`, or `-> vec4<u32>`
//!   for each side its own; and, where the plugin has one, `fn
//!   anicel_spends() -> u32`.
//! - How large a group and its shared memory are is the maker's to pick
//!   (🗣️-Q16 「기기 최대까지 열고 얼마나 쓸지는 만드는 사람이 고른다」):
//!   the device that gives less refuses the plugin by [`crate::Asks`].
//! - The `anicel_` names are the host's: a plugin declares none but those
//!   three, and names no `anicel_host_` function and none of the prelude's
//!   bindings.

use std::collections::HashSet;

use naga::valid::{FunctionInfo, ModuleInfo};
use naga::{
    AddressSpace, AtomicFunction, Binding, BuiltIn, Expression, Function, FunctionArgument, Handle, MathFunction, Module,
    ScalarKind, ShaderStage, Span, Statement, TypeInner,
};

use crate::anicel::{Anicel, OPENED};
use crate::{REACH, RENDER, Refusal, SPENDS};

/// The builtins on integers that every device answers alike, every one the
/// CPU's run computes as WGSL defines it.
pub(crate) const INTEGER_MATHS: [MathFunction; 22] = [
    MathFunction::Abs,
    MathFunction::Min,
    MathFunction::Max,
    MathFunction::Clamp,
    MathFunction::Sign,
    MathFunction::Dot,
    MathFunction::CountTrailingZeros,
    MathFunction::CountLeadingZeros,
    MathFunction::CountOneBits,
    MathFunction::ReverseBits,
    MathFunction::ExtractBits,
    MathFunction::InsertBits,
    MathFunction::FirstTrailingBit,
    MathFunction::FirstLeadingBit,
    MathFunction::Pack4xI8,
    MathFunction::Pack4xU8,
    MathFunction::Pack4xI8Clamp,
    MathFunction::Pack4xU8Clamp,
    MathFunction::Unpack4xI8,
    MathFunction::Unpack4xU8,
    MathFunction::Dot4I8Packed,
    MathFunction::Dot4U8Packed,
];

/// The builtins an entry point may take — none a device chooses for itself
/// (a subgroup's size is one, and is refused).
const INVOCATION_BUILTINS: [BuiltIn; 5] = [
    BuiltIn::GlobalInvocationId,
    BuiltIn::LocalInvocationId,
    BuiltIn::LocalInvocationIndex,
    BuiltIn::WorkGroupId,
    BuiltIn::NumWorkGroups,
];

/// A line of the plugin's that a device answers its own way, so that two may
/// draw it otherwise — by which of a group's invocations comes first, or by
/// a last bit of a number worked out beforehand.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Differs {
    pub line: u32,
    pub why: &'static str,
}

/// Why a builtin of numbers alone may differ where it is to be known before
/// the plugin is run.
const FOLDED: &str = "worked out from numbers alone before the plugin is run, in a last place of that device's own: \
                      write the number it comes to, or a `let` in a function";

/// What the check found of a plugin it lets through.
pub(crate) struct Found<'a> {
    plugin: &'a str,
    pub(crate) differs: Vec<Differs>,
    /// The first Anicel that reads what was found.
    pub(crate) since: Anicel,
    /// Whether it holds a float, which the host answers itself (same.rs).
    pub(crate) floats: bool,
    /// Where each builtin naga worked out by the machine's maths is written
    /// ([`BY_THE_MACHINE`]).
    pub(crate) folded: Vec<usize>,
}

impl Found<'_> {
    /// Told that what `span` holds may differ, and why — once a line. An
    /// Anicel before [`OPENED`] refused it. What stands nowhere is on no
    /// line: naga reads a variable by its name with no place of its own,
    /// and what was put in it is told of where that was written.
    pub(crate) fn differs(&mut self, span: Span, why: &'static str) {
        self.opened();
        let line = Refusal::at(self.plugin, span, "").line;
        if line == 0 {
            return;
        }
        let differs = Differs { line, why };
        if let Err(at) = self.differs.binary_search(&differs) {
            self.differs.insert(at, differs);
        }
    }

    /// Told that the plugin holds a float.
    fn floats(&mut self) {
        self.opened();
        self.floats = true;
    }

    /// Told that the [`Found::folded`] at `offset` stays as it is worked out.
    pub(crate) fn stays_folded(&mut self, offset: usize) {
        self.differs(Span::new(offset as u32, offset as u32 + 1), FOLDED);
    }

    /// Told of something an Anicel before [`OPENED`] refused.
    pub(crate) fn opened(&mut self) {
        self.since = self.since.max(OPENED);
    }
}

/// Whether `span` lies in the plugin's text (the prelude follows it).
pub(crate) fn is_plugins(span: Span, plugin: &str) -> bool {
    span.to_range().is_some_and(|range| range.start < plugin.len())
}

/// Whether `argument` is the render's `global_invocation_id`.
pub(crate) fn is_invocation(argument: &FunctionArgument) -> bool {
    matches!(argument.binding, Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)))
}

pub(crate) fn check<'a>(module: &Module, info: &ModuleInfo, plugin: &'a str) -> Result<Found<'a>, Refusal> {
    let refuse = |span: Span, why: String| Err(Refusal::at(plugin, span, why));
    let mut found = Found { plugin, differs: Vec::new(), since: Anicel::FIRST, floats: false, folded: Vec::new() };
    names(module, plugin)?;
    for (handle, ty) in module.types.iter() {
        if let Some(why) = refused_type(&ty.inner) {
            return refuse(module.types.get_span(handle), why.into());
        }
    }
    for (handle, global) in module.global_variables.iter() {
        let span = module.global_variables.get_span(handle);
        if !is_plugins(span, plugin) {
            continue;
        }
        match global.space {
            AddressSpace::Private | AddressSpace::WorkGroup => {}
            _ => return refuse(span, "a plugin binds nothing: the pictures and values are the prelude's".into()),
        }
    }
    entry(module, plugin, &mut found)?;
    match answers(module, plugin, REACH) {
        Some(Answer::Word) => {}
        Some(Answer::Sides) => found.opened(),
        _ => {
            return Err(Refusal::nowhere(
                "a plugin answers its reach: `fn anicel_reach() -> u32`, or `-> vec4<u32>` for its left, top, right and bottom",
            ));
        }
    }
    if !matches!(answers(module, plugin, SPENDS), None | Some(Answer::Word)) {
        return Err(Refusal::nowhere("a plugin says what a pixel spends as `fn anicel_spends() -> u32`"));
    }
    floats_in_text(module, plugin, &mut found)?;
    let asked = asked_before_it_draws(module);
    for (handle, function) in module.functions.iter() {
        if is_plugins(module.functions.get_span(handle), plugin) {
            let side = if asked.contains(&handle) { Side::Asked } else { Side::Drawn };
            body(&Code { module, info: &info[handle], plugin, side }, function, &mut found)?;
        }
    }
    let (index, render) = module.entry_points.iter().enumerate().find(|(_, entry)| entry.name == RENDER).expect("entry");
    let render_info = info.get_entry_point(index);
    body(&Code { module, info: render_info, plugin, side: Side::Drawn }, &render.function, &mut found)?;
    crate::group::check(&crate::group::Group { module, infos: info, render, render_info, plugin }, &mut found)?;
    Ok(found)
}

/// What runs before the picture is there: [`REACH`], [`SPENDS`] and every
/// function they come to.
fn asked_before_it_draws(module: &Module) -> HashSet<Handle<Function>> {
    let named = |name: &str| module.functions.iter().find(|(_, f)| f.name.as_deref() == Some(name)).map(|(handle, _)| handle);
    let mut asked = HashSet::new();
    let mut left: Vec<_> = [REACH, SPENDS].into_iter().filter_map(named).collect();
    while let Some(handle) = left.pop() {
        if asked.insert(handle) {
            crate::walk::each(&module.functions[handle].body, &mut |statement| {
                if let Statement::Call { function, .. } = statement {
                    left.push(*function);
                }
            });
        }
    }
    asked
}

/// The `anicel_` names are the host's.
fn names(module: &Module, plugin: &str) -> Result<(), Refusal> {
    let reserved = |name: &Option<String>| name.as_deref().is_some_and(|name| name.starts_with("anicel_"));
    let refusal = |span: Span, name: &Option<String>| {
        Err(Refusal::at(plugin, span, format!("`{}`: the `anicel_` names are the host's", name.as_deref().unwrap_or(""))))
    };
    for (handle, function) in module.functions.iter() {
        let span = module.functions.get_span(handle);
        let its_own = matches!(function.name.as_deref(), Some(REACH | SPENDS));
        if is_plugins(span, plugin) && reserved(&function.name) && !its_own {
            return refusal(span, &function.name);
        }
    }
    for (handle, global) in module.global_variables.iter() {
        let span = module.global_variables.get_span(handle);
        if is_plugins(span, plugin) && reserved(&global.name) {
            return refusal(span, &global.name);
        }
    }
    for (handle, constant) in module.constants.iter() {
        let span = module.constants.get_span(handle);
        if is_plugins(span, plugin) && reserved(&constant.name) {
            return refusal(span, &constant.name);
        }
    }
    for (handle, ty) in module.types.iter() {
        let span = module.types.get_span(handle);
        if is_plugins(span, plugin) && reserved(&ty.name) {
            return refusal(span, &ty.name);
        }
    }
    Ok(())
}

/// The float names WGSL has for a type — besides `mat…`, every matrix
/// being float.
const FLOAT_TYPES: &[&str] = &["f32", "f16", "vec2f", "vec3f", "vec4f", "vec2h", "vec3h", "vec4h"];

/// The builtins that make or take a float.
const FLOAT_BUILTINS: &[&str] = &[
    "acos", "acosh", "asin", "asinh", "atan", "atanh", "atan2", "ceil", "cos", "cosh", "cross", "degrees",
    "determinant", "distance", "exp", "exp2", "faceForward", "floor", "fma", "fract", "frexp", "inverseSqrt",
    "ldexp", "length", "log", "log2", "mix", "modf", "normalize", "pow", "quantizeToF16", "radians",
    "reflect", "refract", "round", "saturate", "sin", "sinh", "smoothstep", "sqrt", "step", "tan",
    "tanh", "transpose", "trunc", "pack4x8snorm", "pack4x8unorm", "pack2x16snorm", "pack2x16unorm",
    "pack2x16float", "unpack4x8snorm", "unpack4x8unorm", "unpack2x16snorm", "unpack2x16unorm",
    "unpack2x16float", "dpdx", "dpdxCoarse", "dpdxFine", "dpdy", "dpdyCoarse", "dpdyFine", "fwidth",
    "fwidthCoarse", "fwidthFine",
];

/// Those of them that naga works out by the maths of the machine it runs on
/// where it is handed numbers alone (its proc/constant_evaluator.rs): the
/// rest are exact, or the nearest float.
const BY_THE_MACHINE: &[&str] = &[
    "acos", "acosh", "asin", "asinh", "atan", "atanh", "atan2", "cos", "cosh", "exp", "exp2", "log", "log2", "pow", "sin",
    "sinh", "tan", "tanh",
];

/// Every float the text writes: naga folds a constant expression when it
/// parses — `u32(sqrt(4.0))` reaches the IR as `2u` — and folds a float
/// with the host's own maths, whose last place differs from OS to OS
/// (`sin` · `pow` are the device's library, as native/audio's pins found;
/// one_maths.rs). So a float literal, type or builtin call is found where it
/// is written, folded or not: refused where the host asks before it draws —
/// in [`REACH`], [`SPENDS`] or what they name, however far —, and kept
/// elsewhere where that maths worked it out, no answer of same.rs's in it.
/// A builtin's name alone is none: WGSL lets a plugin name a value `round`
/// or its own function `length`, and those make no float.
fn floats_in_text(module: &Module, plugin: &str, found: &mut Found<'_>) -> Result<(), Refusal> {
    let declared = crate::scan::declarations(plugin);
    let words = crate::scan::words(plugin);
    let named = |word: &str| declared.iter().position(|declaration| declaration.name == word);
    let called = |offset: usize, word: &str| crate::scan::next_byte(plugin, offset + word.len()) == Some(b'(');
    let float_word = |&(offset, word): &(usize, &str)| {
        FLOAT_TYPES.contains(&word)
            || (word.starts_with("mat") && word.as_bytes().get(3).is_some_and(u8::is_ascii_digit))
            || (FLOAT_BUILTINS.contains(&word) && called(offset, word) && named(word).is_none())
    };
    let mut asked = vec![false; declared.len()];
    let mut left: Vec<usize> = [REACH, SPENDS].into_iter().filter_map(named).collect();
    while let Some(at) = left.pop() {
        if !std::mem::replace(&mut asked[at], true) {
            let range = &declared[at].range;
            left.extend(words.iter().filter(|(offset, _)| range.contains(offset)).filter_map(|&(_, word)| named(word)));
        }
    }
    let literals = crate::scan::float_literals(plugin).into_iter().map(|offset| (offset, None));
    let written = words.iter().filter(|word| float_word(word)).map(|&(offset, word)| (offset, Some(word)));
    let mut floats: Vec<_> = literals.chain(written).collect();
    floats.sort_unstable();
    let kept = builtins_kept(module);
    for (offset, word) in floats {
        let span = Span::new(offset as u32, offset as u32 + 1);
        if declared.iter().zip(&asked).any(|(declaration, asked)| *asked && declaration.range.contains(&offset)) {
            let what = word.map(|word| format!("`{word}` — ")).unwrap_or_default();
            return Err(Refusal::at(plugin, span, format!("{what}{ASKED_IN_INTEGERS}")));
        }
        found.floats();
        if word.is_some_and(|word| BY_THE_MACHINE.contains(&word)) && !kept.contains(&offset) {
            found.folded.push(offset);
        }
    }
    Ok(())
}

/// Where each builtin that is still called as the module is run is written:
/// one that is not was folded into what it comes to.
fn builtins_kept(module: &Module) -> HashSet<usize> {
    let functions = module.functions.iter().map(|(_, function)| function);
    let entries = module.entry_points.iter().map(|entry| &entry.function);
    functions
        .chain(entries)
        .flat_map(|function| {
            function.expressions.iter().filter_map(|(handle, expression)| match expression {
                Expression::Math { .. } => function.expressions.get_span(handle).to_range().map(|written| written.start),
                _ => None,
            })
        })
        .collect()
}

/// Why a float is refused in what the host asks before it draws.
const ASKED_IN_INTEGERS: &str = "no float in what `anicel_reach` or `anicel_spends` reads: the host asks them before it \
                                 draws, and every device is to answer alike";

/// Whether `inner` is a float, or made of floats alone.
fn is_float(inner: &TypeInner) -> bool {
    match *inner {
        TypeInner::Scalar(scalar) | TypeInner::Vector { scalar, .. } | TypeInner::ValuePointer { scalar, .. } => {
            matches!(scalar.kind, ScalarKind::Float | ScalarKind::AbstractFloat)
        }
        TypeInner::Matrix { .. } => true,
        _ => false,
    }
}

/// Why a type cannot be a plugin's, if it cannot.
fn refused_type(inner: &TypeInner) -> Option<&'static str> {
    match *inner {
        TypeInner::Atomic(scalar) if scalar.kind == ScalarKind::Float => Some("no float atomic: not every device has one"),
        TypeInner::Image { .. }
        | TypeInner::Sampler { .. }
        | TypeInner::AccelerationStructure { .. }
        | TypeInner::RayQuery { .. }
        | TypeInner::BindingArray { .. } => Some("no texture or sampler: a plugin reads its pictures through the prelude"),
        _ => None,
    }
}

/// One `@compute fn anicel_render` taking its `global_invocation_id`.
fn entry(module: &Module, plugin: &str, found: &mut Found<'_>) -> Result<(), Refusal> {
    let nowhere = |why: &str| Err(Refusal::nowhere(why));
    let [render] = module.entry_points.as_slice() else {
        return nowhere("a plugin has one entry point, `@compute fn anicel_render`");
    };
    if render.name != RENDER || render.stage != ShaderStage::Compute {
        return nowhere("a plugin has one entry point, `@compute fn anicel_render`");
    }
    if invocations(render) > EVERY_DEVICE.invocations {
        found.opened();
    }
    // Q4's one invocation a pixel: a group deeper than one would have its
    // invocations at one place across and down write that pixel each.
    if render.workgroup_size[2] != 1 {
        return nowhere("`anicel_render`'s workgroup is one deep: one invocation writes each pixel");
    }
    if render.function.result.is_some() {
        return nowhere("`anicel_render` returns nothing: it writes its pixel with `anicel_out`");
    }
    for argument in &render.function.arguments {
        let allowed = match argument.binding {
            Some(Binding::BuiltIn(builtin)) => INVOCATION_BUILTINS.contains(&builtin),
            _ => false,
        };
        if !allowed {
            return nowhere(
                "`anicel_render` takes builtins alone, each its own argument: global_invocation_id, \
                 local_invocation_id, local_invocation_index, workgroup_id, num_workgroups",
            );
        }
    }
    if render.function.arguments.iter().filter(|argument| is_invocation(argument)).count() != 1 {
        return nowhere("`anicel_render` takes its `@builtin(global_invocation_id)`");
    }
    if crate::scan::function_at(plugin, RENDER).and_then(|at| crate::scan::body_open(plugin, at)).is_none() {
        return nowhere("`anicel_render`'s body was not found");
    }
    Ok(())
}

/// How many invocations `render`'s group is.
pub(crate) fn invocations(render: &naga::EntryPoint) -> u32 {
    render.workgroup_size.iter().fold(1, |all, &size| all.saturating_mul(size))
}

/// What a function the host may ask answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Answer {
    /// `-> u32`.
    Word,
    /// `-> vec4<u32>`: a reach for each side, left, top, right and bottom.
    Sides,
    /// Anything else: nothing the host can ask.
    Other,
}

/// What the plugin's own function `name`, which takes nothing, answers — or
/// none where it has no such function.
pub(crate) fn answers(module: &Module, plugin: &str, name: &str) -> Option<Answer> {
    let (_, function) = module.functions.iter().find(|(handle, function)| {
        function.name.as_deref() == Some(name) && is_plugins(module.functions.get_span(*handle), plugin)
    })?;
    let word = naga::Scalar::U32;
    let answered = function.result.as_ref().filter(|result| result.binding.is_none() && function.arguments.is_empty());
    Some(match answered.map(|result| &module.types[result.ty].inner) {
        Some(TypeInner::Scalar(scalar)) if *scalar == word => Answer::Word,
        Some(TypeInner::Vector { size: naga::VectorSize::Quad, scalar }) if *scalar == word => Answer::Sides,
        _ => Answer::Other,
    })
}

/// Which law a function is held to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    /// The host asks it before it draws: integers alone, and no group.
    Asked,
    /// The render's: what a device settles its own way is told of.
    Drawn,
}

/// Where a function's code is read: the module and the function's info,
/// the plugin's text, and which law it is held to.
struct Code<'a> {
    module: &'a Module,
    info: &'a FunctionInfo,
    plugin: &'a str,
    side: Side,
}

/// The plugin's code in one function: what it may run and name.
fn body(code: &Code<'_>, function: &Function, found: &mut Found<'_>) -> Result<(), Refusal> {
    let module = code.module;
    for (handle, expression) in function.expressions.iter() {
        let span = function.expressions.get_span(handle);
        let refuse = |why: String| Err(Refusal::at(code.plugin, span, why));
        let ty = code.info[handle].ty.inner_with(&module.types);
        if let Some(why) = refused_type(ty) {
            return refuse(why.into());
        }
        if is_float(ty) {
            match code.side {
                Side::Asked => return refuse(ASKED_IN_INTEGERS.into()),
                Side::Drawn => found.floats(),
            }
        }
        match *expression {
            Expression::Literal(_)
            | Expression::Constant(_)
            | Expression::ZeroValue(_)
            | Expression::Compose { .. }
            | Expression::Access { .. }
            | Expression::AccessIndex { .. }
            | Expression::Splat { .. }
            | Expression::Swizzle { .. }
            | Expression::FunctionArgument(_)
            | Expression::LocalVariable(_)
            | Expression::Load { .. }
            | Expression::Unary { .. }
            | Expression::Binary { .. }
            | Expression::Select { .. }
            | Expression::As { .. }
            | Expression::Relational { .. }
            | Expression::CallResult(_)
            | Expression::AtomicResult { .. }
            | Expression::WorkGroupUniformLoadResult { .. } => {}
            Expression::Math { fun, .. } => {
                if code.side == Side::Asked && !INTEGER_MATHS.contains(&fun) {
                    return refuse(format!("`{fun:?}` — {ASKED_IN_INTEGERS}"));
                }
            }
            Expression::GlobalVariable(global) => {
                let declared = &module.global_variables[global];
                if !is_plugins(module.global_variables.get_span(global), code.plugin) {
                    let name = declared.name.as_deref().unwrap_or("");
                    return refuse(format!("`{name}` is the host's: a plugin reaches it through the `anicel_` functions"));
                }
                if declared.space == AddressSpace::WorkGroup && code.side == Side::Asked {
                    return refuse(ASKED_ALONE.into());
                }
            }
            ref other => return refuse(format!("a plugin cannot use {}", kind_of(other))),
        }
    }
    statements(code, &function.body, found)
}

/// Why shared memory or a barrier is refused in what the host asks before
/// it draws.
const ASKED_ALONE: &str = "no shared memory and no barrier in what `anicel_reach` or `anicel_spends` runs: the host asks \
                           them alone, with no group";

/// Why an atomic that swaps may differ, or one whose answer is read.
const ORDER: &str = "an atomic that swaps, or whose answer is read: the order a group's invocations come in is the device's";

fn statements(code: &Code<'_>, block: &naga::Block, found: &mut Found<'_>) -> Result<(), Refusal> {
    let module = code.module;
    for (statement, span) in block.span_iter() {
        let refuse = |why: String| Err(Refusal::at(code.plugin, *span, why));
        match statement {
            Statement::Emit(_) | Statement::Break | Statement::Continue | Statement::Return { .. } | Statement::Store { .. } => {}
            Statement::Block(inner) => statements(code, inner, found)?,
            Statement::If { accept, reject, .. } => {
                statements(code, accept, found)?;
                statements(code, reject, found)?;
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    statements(code, &case.body, found)?;
                }
            }
            Statement::Loop { body, continuing, .. } => {
                statements(code, body, found)?;
                statements(code, continuing, found)?;
            }
            Statement::Call { function, .. } => {
                let name = module.functions[*function].name.as_deref().unwrap_or("");
                if name.starts_with("anicel_host_") {
                    return refuse(format!("`{name}` is the host's"));
                }
            }
            Statement::ControlBarrier(barrier) if *barrier != naga::Barrier::WORK_GROUP => {
                return refuse("the one barrier a plugin has is `workgroupBarrier`: it owns no storage, texture or subgroup".into());
            }
            Statement::ControlBarrier(_) | Statement::WorkGroupUniformLoad { .. } => {
                if code.side == Side::Asked {
                    return refuse(ASKED_ALONE.into());
                }
            }
            // One in what is asked before the picture has nothing to aim
            // at: an atomic lives in shared memory, which that cannot name,
            // or in storage, of which a plugin has none.
            Statement::Atomic { fun, result, .. } => {
                let read = result.is_some_and(|result| code.info[result].ref_count > 0);
                if matches!(fun, AtomicFunction::Exchange { .. }) || read {
                    found.differs(*span, ORDER);
                }
                if !matches!(fun, AtomicFunction::Add | AtomicFunction::Min | AtomicFunction::Max) {
                    found.opened();
                }
            }
            other => return refuse(format!("a plugin cannot use {}", kind_of(other))),
        }
    }
    Ok(())
}

/// The variant's name of an IR node, for a refusal.
fn kind_of(node: &impl std::fmt::Debug) -> String {
    let debug = format!("{node:?}");
    debug.split(|c: char| !c.is_alphanumeric()).next().unwrap_or("this").to_string()
}

/// What a plugin asks of a device beyond what every one gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Asks {
    /// The invocations of its group ...
    pub invocations: u32,
    /// ... across and down.
    pub across: u32,
    pub down: u32,
    /// The bytes its group shares, the host's own word among them, each
    /// variable rounded up to 16 as WebGPU's pipeline rule counts it.
    pub shared_bytes: u32,
}

/// What every device Anicel opens on gives a plugin: WebGPU's own defaults.
pub const EVERY_DEVICE: Asks = Asks { invocations: 256, across: 256, down: 256, shared_bytes: 16384 };

impl Asks {
    /// Each thing this asks past what `gives` does, in words: `512
    /// invocations a group, of 256`. Empty where the device runs it.
    pub fn past(&self, gives: &Asks) -> Vec<String> {
        [
            (self.invocations, gives.invocations, "invocations a group"),
            (self.across, gives.across, "invocations across a group"),
            (self.down, gives.down, "invocations down a group"),
            (self.shared_bytes, gives.shared_bytes, "bytes of a group's shared memory"),
        ]
        .into_iter()
        .filter(|(asked, given, _)| asked > given)
        .map(|(asked, given, what)| format!("{asked} {what}, of {given}"))
        .collect()
    }
}
