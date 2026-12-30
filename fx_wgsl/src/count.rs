//! The charges (design 2/3 ②, 🗣️Q1 「명령 수 — 정한 수만큼 실행하면
//! 끊는다」 · Q19 「화소 하나의 몫」): the top of every loop of the plugin's
//! spends what one turn costs from the invocation's share, and breaks when
//! the share cannot pay — `anicel_host_spend` in the prelude. A loop of the
//! group's that waits at a barrier is charged with
//! `anicel_host_spend_together` instead: each invocation pays from its own
//! share, and the group breaks when any of it could not (Q6 ⓐ), so none is
//! left waiting at a barrier the others no longer reach.
//!
//! A turn's cost is the loop's size in IR, read from the plugin's own
//! module: one for every statement and every expression its body and
//! continuing emit, and for every call the straight size of what it calls
//! (a callee's loops pay for themselves), never less than one. A float's
//! builtin or quotient that the host answers itself is such a call
//! (same.rs): it costs what the function that answers it is. A `switch`
//! costs one for each word it may choose by (same/ways.rs). The source
//! fixes it, so a plugin is cut at the same turn on every device and on the
//! CPU, which runs this same counted text (run.rs).
//!
//! The charge goes in as text, just inside the loop's `{`, and the counted
//! text is read again (lib.rs `open`): what the device compiles is WGSL the
//! parser and validator saw, not IR this crate assembled.
//!
//! 🔧Each of the plugin's builtins over four bytes in a word — the packs,
//! the unpacks and the packed dots — is called through the prelude's
//! `anicel_host_` function of that name, which writes it out in 32-bit
//! shifts, so every device compiles the same 32-bit code for it:
//! * naga 30.0.1's SPIR-V writer makes the packs and unpacks 8-bit vectors
//!   (back/spv/block.rs, `write_pack4x8_optimized` · `write_unpack4x8_
//!   optimized`) on a device that takes 8-bit integers (Vulkan's
//!   shaderInt8), and the packed dots the device's own dot instruction
//!   where it has one — code no kernel of the app's asks, which a device
//!   need not compile as it compiles the rest: a Galaxy Tab S9's Adreno
//!   did not compile the Shadow example (board fx-plugin-sdk-publish,
//!   2026-12-17);
//! * and its HLSL writer (back/hlsl/writer.rs, `Function::Pack4xU8`) wrote
//!   an unsigned pack as `(v[0] & 0xFF) | ((v[1] & 0xFF) << 8) | …` with no
//!   parentheses around it, so on D3D12 `x ^ pack4xU8Clamp(v)` came out
//!   `(x ^ v[0]) | …` (kernels/plugin's parity test, 2026-11-08).
//! The CPU's run reads the prelude's as it reads the plugin's own code.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use naga::valid::{FunctionInfo, ModuleInfo};
use naga::{
    BinaryOperator, Binding, Block, BuiltIn, EntryPoint, Expression, Function, Handle, MathFunction, Module, ScalarKind,
    Statement,
};

use crate::answer::{Code, Past};
use crate::{Loop, RENDER, scan, walk::Comes};

/// The plugin's source with its charges — where `charged`; none in a
/// plugin opened not to be cut (🗣️-Q18) —, its builtins over four bytes
/// in a word called through the prelude, its shifts' amounts held under 32,
/// the products it shifts down kept whole, and `anicel_host_enter` first in
/// its render; and its loops, in the order they are written.
pub(crate) fn count(module: &Module, info: &ModuleInfo, plugin: &str, charged: bool) -> (String, Vec<Loop>) {
    let mut sizes = Sizes::of(module, info);
    let waiting = Comes::to(module, crate::group::waits);
    let words = scan::words(plugin);
    let mut spends = Vec::new();
    let mut inserts = Vec::new();
    let mut edits = Vec::new();
    for (handle, function) in module.functions.iter() {
        if crate::check::is_plugins(module.functions.get_span(handle), plugin) {
            let code = Code { module, function, info: &info[handle] };
            sizes.charge(code, &function.body, plugin, &waiting, &mut spends);
            byte_words(function, &mut inserts);
            masked_shifts(function, &words, &mut edits);
            whole_products(module, function, &info[handle], &mut edits);
        }
    }
    let at = module.entry_points.iter().position(|entry| entry.name == RENDER).expect("the check found it");
    let render = &module.entry_points[at];
    let code = Code { module, function: &render.function, info: info.get_entry_point(at) };
    sizes.charge(code, &render.function.body, plugin, &waiting, &mut spends);
    byte_words(&render.function, &mut inserts);
    masked_shifts(&render.function, &words, &mut edits);
    whole_products(module, &render.function, info.get_entry_point(at), &mut edits);
    let (renamed, taken) = chunked_ids(render, plugin);
    edits.extend(renamed);
    let enter = format!(" anicel_host_enter({});", invocation_name(&render.function));
    inserts.push((render_open(plugin), format!("{taken}{enter}")));
    if charged {
        edits.extend(spends.into_iter().map(|(at, text)| (at, (2, 0), text)));
    }
    edits.extend(inserts.into_iter().map(|(at, text)| (at, (2, 0), text)));
    edits.sort_by_key(|&(at, order, _)| (at, order));
    let mut counted = String::with_capacity(plugin.len() + edits.len() * 48);
    let mut written = 0;
    for (at, _, text) in edits {
        counted.push_str(&plugin[written..at]);
        counted.push_str(&text);
        written = at;
    }
    counted.push_str(&plugin[written..]);
    sizes.turns.sort_unstable();
    let line = |at: usize| 1 + plugin[..at].matches('\n').count() as u32;
    (counted, sizes.turns.into_iter().map(|(at, turn)| Loop { line: line(at), turn }).collect())
}

/// What an invocation of `render` runs once, whatever its share: its
/// straight size, a loop in it one — its turns pay for themselves.
pub(crate) fn straight(module: &Module, info: &ModuleInfo) -> u64 {
    let at = module.entry_points.iter().position(|entry| entry.name == RENDER).expect("the check found it");
    let render = &module.entry_points[at].function;
    Sizes::of(module, info).size(Code { module, function: render, info: info.get_entry_point(at) }, &render.body)
}

/// Whether `render` comes to a loop, one of its own or of what it calls.
pub(crate) fn loops(module: &Module, render: &Function) -> bool {
    Comes::to(module, |statement| matches!(statement, Statement::Loop { .. })).in_block(&render.body)
}

/// The render's ids as one dispatch of the whole run would hand them, in a
/// run dispatched in chunks (an-endless-plugin-stalls-the-app 11-10 16:44
/// ②: the plugin sees what it would see undivided): its
/// `global_invocation_id`, `workgroup_id` and `num_workgroups` arguments
/// renamed `anicel_host_raw_…`, and each taken again under its own name
/// just inside the body — the chunk's own and where the chunk starts
/// (`anicel_host_frame.chunk`), or the run's groups from its output's
/// size. The renames, and the text that takes them again.
fn chunked_ids(render: &EntryPoint, plugin: &str) -> (Vec<(usize, (u8, usize), String)>, String) {
    let [across, down, _] = render.workgroup_size;
    let signature = scan::function_at(plugin, RENDER).expect("the check found it");
    let words: Vec<_> =
        scan::words(&plugin[..render_open(plugin)]).into_iter().filter(|&(at, _)| at >= signature).collect();
    let (mut renamed, mut taken) = (Vec::new(), String::new());
    for argument in &render.function.arguments {
        let (Some(Binding::BuiltIn(builtin)), Some(name)) = (argument.binding.as_ref(), argument.name.as_deref())
        else {
            continue;
        };
        let raw = format!("anicel_host_raw_{name}");
        let (written, again) = match builtin {
            BuiltIn::GlobalInvocationId => (
                "global_invocation_id",
                format!("{raw} + vec3<u32>(anicel_host_frame.chunk * vec2<u32>({across}u, {down}u), 0u)"),
            ),
            BuiltIn::WorkGroupId => ("workgroup_id", format!("{raw} + vec3<u32>(anicel_host_frame.chunk, 0u)")),
            BuiltIn::NumWorkGroups => (
                "num_workgroups",
                format!(
                    "vec3<u32>((vec2<u32>(anicel_host_frame.out_size) + vec2<u32>({}u, {}u)) \
                     / vec2<u32>({across}u, {down}u), 1u)",
                    across - 1,
                    down - 1,
                ),
            ),
            _ => continue,
        };
        let at = words
            .windows(3)
            .find(|word| word[0].1 == "builtin" && word[1].1 == written && word[2].1 == name)
            .map(|word| word[2].0)
            .expect("the parser read the argument as it is written");
        renamed.push((at, (2, 0), "anicel_host_raw_".to_string()));
        taken.push_str(&format!(" let {name} = {again};"));
    }
    (renamed, taken)
}

/// Each shift's amount `function` writes, wrapped as `((amount) % 32u)`:
/// the amount WGSL shifts by — taken mod the word's 32 bits — held there
/// on every device. 🔧naga 30's SPIR-V and MSL writers hand the amount on
/// as it is, and a shift by 32 or more is undefined in both
/// (an-endless-plugin-stalls-the-app 11-10 16:44 「앞서 받은 것」). `%`, not
/// `& 31u`: a vector's amount takes a scalar `%`, not a scalar `&`.
///
/// Where a closing and an opening land on one place, the closings go
/// first, the innermost of them first; the openings then, the outermost
/// first — so wrapped amounts nest as the shifts do.
fn masked_shifts(function: &Function, words: &[(usize, &str)], edits: &mut Vec<(usize, (u8, usize), String)>) {
    for (handle, expression) in function.expressions.iter() {
        if let Expression::Binary { op: BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight, right, .. } = *expression
            && let Some(shift) = function.expressions.get_span(handle).to_range()
        {
            let amount = amount_written(function.expressions.get_span(right).to_range(), &shift, words);
            edits.push((amount.start, (1, usize::MAX - amount.end), "((".to_string()));
            edits.push((amount.end, (0, usize::MAX - amount.start), ") % 32u)".to_string()));
        }
    }
}

/// Each product by a number that `function` shifts down, with the host's
/// spare word — a zero no compiler knows — added where it is written.
/// 🔧A Galaxy Tab S9's Adreno 740 shifts the number and not the product:
/// `(5 * x) >> 1u` came out there as twice x (📏gpu_engine's
/// no_product_shifted_down.rs, 2026-12-29). A sum it reads right, so the
/// app keeps its own shaders from writing one and adds a zero to a
/// plugin's, which is told of nothing: it draws alike everywhere.
fn whole_products(
    module: &Module,
    function: &Function,
    info: &FunctionInfo,
    edits: &mut Vec<(usize, (u8, usize), String)>,
) {
    let mut kept = HashSet::new();
    for (_, expression) in function.expressions.iter() {
        let Expression::Binary { op: BinaryOperator::ShiftRight, left, .. } = *expression else { continue };
        let product = under_casts(function, left);
        let Some(end) = function.expressions.get_span(product).to_range().map(|written| written.end) else { continue };
        let zero = match info[product].ty.inner_with(&module.types).scalar_kind() {
            Some(ScalarKind::Sint) => " + i32(anicel_host_frame.spare)",
            Some(ScalarKind::Uint) => " + anicel_host_frame.spare",
            // A float's product is made an integer before it is shifted.
            _ => continue,
        };
        if by_a_number(function, product) && kept.insert(product) {
            edits.push((end, (0, 0), zero.to_string()));
        }
    }
}

/// What `value` is a cast of, however many times over.
fn under_casts(function: &Function, value: Handle<Expression>) -> Handle<Expression> {
    match function.expressions[value] {
        Expression::As { expr, .. } => under_casts(function, expr),
        _ => value,
    }
}

/// Whether `value` is a product, a number the text says among what it
/// multiplies.
fn by_a_number(function: &Function, value: Handle<Expression>) -> bool {
    let is_number = |factor: Handle<Expression>| match function.expressions[under_casts(function, factor)] {
        Expression::Literal(_) | Expression::Constant(_) | Expression::Splat { .. } | Expression::Compose { .. } => true,
        _ => by_a_number(function, factor),
    };
    match function.expressions[value] {
        Expression::Binary { op: BinaryOperator::Multiply, left, right } => is_number(left) || is_number(right),
        _ => false,
    }
}

/// Where `shift`'s amount is written: the amount's own place where that
/// lies in the shift, and otherwise the name the shift ends with. 🔧naga
/// 30 hands a name's value the place it was declared at — a `let`'s its
/// initializer's, an argument's its signature's — or none, a `var`'s load
/// (front/wgsl/lower `LocalVariable(var), Span::UNDEFINED`); wrapping
/// that place changed the `let` for every other use of it (the integers
/// test, 2026-11-11). A shift's operands are unary expressions, so an
/// amount written by name is that name, in parentheses or not.
fn amount_written(own: Option<Range<usize>>, shift: &Range<usize>, words: &[(usize, &str)]) -> Range<usize> {
    match own {
        Some(own) if shift.start <= own.start && own.end <= shift.end => own,
        _ => {
            let &(at, name) = words
                .iter()
                .rev()
                .find(|&&(at, _)| shift.start <= at && at < shift.end)
                .expect("a shift ends with its amount");
            at..at + name.len()
        }
    }
}

/// The prelude's name before each builtin over four bytes in a word that
/// `function` calls — where its call starts, the builtin's name.
fn byte_words(function: &Function, edits: &mut Vec<(usize, String)>) {
    for (handle, expression) in function.expressions.iter() {
        if let Expression::Math {
            fun:
                MathFunction::Pack4xI8
                | MathFunction::Pack4xU8
                | MathFunction::Pack4xI8Clamp
                | MathFunction::Pack4xU8Clamp
                | MathFunction::Unpack4xI8
                | MathFunction::Unpack4xU8
                | MathFunction::Dot4I8Packed
                | MathFunction::Dot4U8Packed,
            ..
        } = expression
        {
            let call = function.expressions.get_span(handle).to_range().expect("a call the parser read has a place");
            edits.push((call.start, "anicel_host_".to_string()));
        }
    }
}

/// Just inside the render's body.
fn render_open(plugin: &str) -> usize {
    scan::function_at(plugin, RENDER)
        .and_then(|declared| scan::body_open(plugin, declared))
        .expect("the check found the render's body")
}

/// The name the render gives its `global_invocation_id`.
fn invocation_name(render: &Function) -> &str {
    render
        .arguments
        .iter()
        .find(|argument| crate::check::is_invocation(argument))
        .and_then(|argument| argument.name.as_deref())
        .expect("the check found it")
}

/// What a turn costs: the sizes, with each function's straight size kept
/// once it is known, and each loop's turn where its charge goes.
struct Sizes<'m> {
    module: &'m Module,
    info: &'m ModuleInfo,
    straight: HashMap<Handle<Function>, u64>,
    turns: Vec<(usize, u64)>,
}

impl<'m> Sizes<'m> {
    fn of(module: &'m Module, info: &'m ModuleInfo) -> Self {
        Sizes { module, info, straight: HashMap::new(), turns: Vec::new() }
    }

    /// Records a charge at the top of every loop in `block` of `code`, nested
    /// ones included: the group's together where the loop comes to a barrier.
    fn charge(
        &mut self,
        code: Code<'m>,
        block: &Block,
        plugin: &str,
        waiting: &Comes,
        charges: &mut Vec<(usize, String)>,
    ) {
        for (statement, span) in block.span_iter() {
            match statement {
                Statement::Loop { body, continuing, break_if } => {
                    let turn = (self.size(code, body) + self.size(code, continuing) + u64::from(break_if.is_some())).max(1);
                    let start = span.to_range().expect("a loop the parser read has a place").start;
                    let open = scan::body_open(plugin, start).expect("a loop has a body");
                    let together = waiting.in_block(body) || waiting.in_block(continuing);
                    let spend = if together { "anicel_host_spend_together" } else { "anicel_host_spend" };
                    charges.push((open, format!(" if {spend}({turn}u) {{ break; }}")));
                    self.turns.push((open, turn));
                    self.charge(code, body, plugin, waiting, charges);
                    self.charge(code, continuing, plugin, waiting, charges);
                }
                Statement::Block(inner) => self.charge(code, inner, plugin, waiting, charges),
                Statement::If { accept, reject, .. } => {
                    self.charge(code, accept, plugin, waiting, charges);
                    self.charge(code, reject, plugin, waiting, charges);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        self.charge(code, &case.body, plugin, waiting, charges);
                    }
                }
                _ => {}
            }
        }
    }

    /// The straight size of `block` of `code`: its statements and emitted
    /// expressions, what its calls call, and a nested loop as one — held
    /// at the most a size can be, which helpers that each call the next
    /// twice pass in sixty-four steps.
    fn size(&mut self, code: Code<'m>, block: &Block) -> u64 {
        summed(block.iter().map(|statement| {
            let held = match statement {
                Statement::Emit(range) => {
                    summed(range.clone().map(|handle| self.answered(code, handle).saturating_add(1)))
                }
                Statement::Block(inner) => self.size(code, inner),
                Statement::If { accept, reject, .. } => {
                    self.size(code, accept).saturating_add(self.size(code, reject))
                }
                Statement::Switch { cases, .. } => {
                    summed(cases.iter().map(|case| self.size(code, &case.body).saturating_add(1)))
                }
                Statement::Call { function, .. } => self.called(*function),
                _ => 0,
            };
            held.saturating_add(1)
        }))
    }

    fn called(&mut self, function: Handle<Function>) -> u64 {
        if let Some(&known) = self.straight.get(&function) {
            return known;
        }
        let (module, info) = (self.module, &self.info[function]);
        let code = Code { module, function: &module.functions[function], info };
        let size = self.size(code, &code.function.body);
        self.straight.insert(function, size);
        size
    }

    /// What the host's answer to `handle` of `code` costs past the one
    /// operation it is written as: the function that gives it as often as it
    /// is called, or a matrix's sums.
    fn answered(&mut self, code: Code<'m>, handle: Handle<Expression>) -> u64 {
        match code.past_what_is_written(handle) {
            Past::Operations(more) => more.into(),
            Past::Calls(name, times) => {
                let named = |(_, function): &(Handle<Function>, &Function)| function.name.as_deref() == Some(&*name);
                let (function, _) = self.module.functions.iter().find(named).expect("the library has it");
                self.called(function).saturating_mul(times.into())
            }
        }
    }
}

/// `sizes` added up, the most a size may be where they come to more.
fn summed(sizes: impl Iterator<Item = u64>) -> u64 {
    sizes.fold(0, u64::saturating_add)
}
