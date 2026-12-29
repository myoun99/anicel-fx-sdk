//! A group's shared memory, its barriers and its atomics (Q6 answer
//! 「허락한다 — ⓐⓑⓒ 규칙으로, 첫 약속부터」 · Q8 · Q9 · Q10, 2026-11-08; -Q14
//! 「권고대로 — 네 묶음 그대로」, 2026-11-10), in `anicel_render` and what
//! it calls:
//!
//! - ⓐ ⛔A loop that waits at a barrier is left by the whole group at once:
//!   every way out of it is taken under uniform conditions (uniform.rs),
//!   and count.rs charges it with the group's word, so a cut takes the
//!   group out together. Refused where that is not shown: one left waiting
//!   would hold the device, and the app of whoever opened the project.
//! - ⓑ Atomics that add, or take the least, the most or a bit's and, or or
//!   xor, leave the same last value in any order — each kind among its own.
//! - ⓒ Shared memory starts zeroed — wgpu's
//!   `zero_initialize_workgroup_memory`, on by default; the CPU's run
//!   zeroes it for each group.
//!
//! What a group may do and two devices answer otherwise is opened, and told
//! of at its line ([`Found::differs`]): shared memory written past the
//! invocation's own cell — the index its own `local_invocation_index`, or
//! its `local_invocation_id`'s components for each axis the group spans,
//! within the array's length —, and what is written and read past that, or
//! by atomics of two kinds, with no barrier between. ↩️Each was refused
//! (Q8 · Q9 · Q10), and shared memory was `anicel_render`'s alone: the
//! proof did not follow calls.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

use naga::valid::{FunctionInfo, ModuleInfo};
use naga::{
    AddressSpace, AtomicFunction, Binding, Block, BuiltIn, EntryPoint, Expression, Function, Handle, Module, Span,
    Statement, TypeInner,
};

use crate::check::{Asks, EVERY_DEVICE, Found, invocations};
use crate::{Refusal, uniform, walk::Comes};

/// Whether `statement` waits at a barrier.
pub(crate) fn waits(statement: &Statement) -> bool {
    matches!(statement, Statement::ControlBarrier(_) | Statement::WorkGroupUniformLoad { .. })
}

/// The host's own word in shared memory: prelude.wgsl's
/// `anicel_host_group_cut`, one `atomic<u32>`, rounded up.
const HOST_SHARED_BYTES: u32 = 16;

/// What the check of a group reads.
#[derive(Clone, Copy)]
pub(crate) struct Group<'a> {
    pub(crate) module: &'a Module,
    pub(crate) infos: &'a ModuleInfo,
    pub(crate) render: &'a EntryPoint,
    pub(crate) render_info: &'a FunctionInfo,
    pub(crate) plugin: &'a str,
}

pub(crate) fn check(group: &Group<'_>, found: &mut Found<'_>) -> Result<(), Refusal> {
    let render = &group.render.function;
    let uniform: Vec<bool> = (0..render.arguments.len()).map(|i| uniform::uniform_argument(render, i)).collect();
    let waiting = Comes::to(group.module, waits);
    Together { group, waiting: &waiting, shown: HashSet::new(), callees: HashMap::new() }.function(render, None, uniform)?;
    if asks(group.module, group.render, group.plugin).shared_bytes > EVERY_DEVICE.shared_bytes {
        found.opened();
    }
    let shared = shared_of(group.module, group.plugin);
    let names = |function: &Function| {
        function.expressions.iter().any(|(_, expression)| matches!(expression, Expression::GlobalVariable(global) if shared.contains(global)))
    };
    let shares = |handle: &Handle<Function>| names(&group.module.functions[*handle]);
    let helpers: Vec<_> = group.module.functions.iter().map(|(handle, _)| handle).filter(shares).collect();
    if !helpers.is_empty() || waiting_helper(group, &waiting) {
        found.opened();
    }
    if shared.is_empty() {
        return Ok(());
    }
    let numbers = render.arguments.iter().map(|argument| match argument.binding {
        Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)) => Some(Own::Whole),
        Some(Binding::BuiltIn(BuiltIn::LocalInvocationId)) => Some(Own::Axes),
        _ => None,
    });
    let intervals = Intervals {
        group,
        function: render,
        info: group.render_info,
        numbers: numbers.collect(),
        shared: &shared,
        found: &RefCell::new(found),
        known: &RefCell::new(HashMap::new()),
    };
    intervals.run(vec![Interval::default(); shared.len()]);
    Ok(())
}

/// Whether a function of the plugin's waits at a barrier.
fn waiting_helper(group: &Group<'_>, waiting: &Comes) -> bool {
    let functions = &group.module.functions;
    functions.iter().any(|(handle, function)| {
        crate::check::is_plugins(functions.get_span(handle), group.plugin) && waiting.in_block(&function.body)
    })
}

/// What `render`'s group is, and what it shares.
pub(crate) fn asks(module: &Module, render: &EntryPoint, plugin: &str) -> Asks {
    let bytes = shared_of(module, plugin)
        .iter()
        .map(|&global| module.types[module.global_variables[global].ty].inner.size(module.to_ctx()))
        .fold(HOST_SHARED_BYTES, |all, size| all.saturating_add(size.checked_next_multiple_of(16).unwrap_or(u32::MAX)));
    let [across, down, _] = render.workgroup_size;
    Asks { invocations: invocations(render), across, down, shared_bytes: bytes }
}

/// The plugin's own shared memory: its workgroup variables, which the
/// host's `anicel_host_group_cut` is not among.
pub(crate) fn shared_of(module: &Module, plugin: &str) -> Vec<Handle<naga::GlobalVariable>> {
    module
        .global_variables
        .iter()
        .filter(|(handle, global)| {
            global.space == AddressSpace::WorkGroup && crate::check::is_plugins(module.global_variables.get_span(*handle), plugin)
        })
        .map(|(handle, _)| handle)
        .collect()
}

/// ⓐ over the render and every function it calls that waits, each as it is
/// called: with the arguments the whole group holds alike there.
struct Together<'a> {
    group: &'a Group<'a>,
    waiting: &'a Comes,
    shown: HashSet<(Handle<Function>, Vec<bool>)>,
    callees: HashMap<Handle<Function>, bool>,
}

impl Together<'_> {
    fn function(&mut self, function: &Function, handle: Option<Handle<Function>>, arguments: Vec<bool>) -> Result<(), Refusal> {
        if let Some(handle) = handle
            && !self.shown.insert((handle, arguments.clone()))
        {
            return Ok(());
        }
        let module = self.group.module;
        let uniformity = uniform::analyse(module, function, &arguments, &mut self.callees, self.waiting);
        // The loop first: a barrier in a loop left apart is passed by apart
        // too, and the loop is what to change.
        self.loops(&function.body, &uniformity)?;
        if let Some(span) = uniformity.barrier_apart() {
            return Err(Refusal::at(
                self.group.plugin,
                span,
                "a barrier is met by the whole group: it stands where every invocation goes alike (Q6 ⓐ)",
            ));
        }
        for (callee, arguments) in uniformity.waiting_calls() {
            self.function(&module.functions[*callee], Some(*callee), arguments.clone())?;
        }
        Ok(())
    }

    /// Every loop that waits at a barrier is left by the group together.
    fn loops(&self, block: &Block, uniformity: &uniform::Uniformity) -> Result<(), Refusal> {
        for (statement, span) in block.span_iter() {
            match statement {
                Statement::Loop { body, continuing, .. } => {
                    let waits = self.waiting.in_block(body) || self.waiting.in_block(continuing);
                    if waits && !uniformity.leaves_together(body) {
                        return Err(Refusal::at(
                            self.group.plugin,
                            *span,
                            "a loop that waits at a barrier is left by the whole group at once: its way out \
                             is decided by values every invocation holds alike (Q6 ⓐ)",
                        ));
                    }
                    self.loops(body, uniformity)?;
                    self.loops(continuing, uniformity)?;
                }
                Statement::Block(inner) => self.loops(inner, uniformity)?,
                Statement::If { accept, reject, .. } => {
                    self.loops(accept, uniformity)?;
                    self.loops(reject, uniformity)?;
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        self.loops(&case.body, uniformity)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Why shared memory written past the own cell may differ.
const ONE_CELL: &str = "shared memory written past the invocation's own cell (its local_invocation_index, or its \
                        local_invocation_id for each axis): where two write one, the device picks which stays";

/// Why what no barrier parts may differ.
const UNPARTED: &str = "shared memory written and read, or written two ways by atomics, with no workgroupBarrier \
                        between: the device picks which comes first";

/// What one shared variable has had since the last barrier.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
struct Interval {
    written: bool,
    read_past_own: bool,
    atomic_read: bool,
    /// The kinds of atomics that wrote it, a bit each ([`kind_of`]).
    atomics: u8,
    /// Whether it was told of that these stand in one another's way.
    told: bool,
}

impl Interval {
    /// Whether an invocation reads what another writes, or two write it
    /// ways whose order shows.
    fn unparted(&self) -> bool {
        (self.written && self.read_past_own) || (self.atomics != 0 && self.atomic_read) || self.atomics.count_ones() > 1
    }

    fn join(&self, other: &Interval) -> Interval {
        Interval {
            written: self.written || other.written,
            read_past_own: self.read_past_own || other.read_past_own,
            atomic_read: self.atomic_read || other.atomic_read,
            atomics: self.atomics | other.atomics,
            told: self.told || other.told,
        }
    }
}

/// The bit of the kind of atomics `fun` is of: those of one leave the same
/// last value in any order.
fn kind_of(fun: &AtomicFunction) -> u8 {
    match fun {
        AtomicFunction::Add | AtomicFunction::Subtract => 1,
        AtomicFunction::Min => 2,
        AtomicFunction::Max => 4,
        AtomicFunction::And => 8,
        AtomicFunction::InclusiveOr => 16,
        AtomicFunction::ExclusiveOr => 32,
        AtomicFunction::Exchange { .. } => 64,
    }
}

/// The bit of an atomic's plain store.
const STORED: u8 = 128;

fn join(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    a.iter().zip(b).map(|(a, b)| a.join(b)).collect()
}

/// What the ways out of the loop, switch or function being walked carry:
/// the state at each `break`, at each `continue` (which goes to the
/// continuing) and at each `return`.
#[derive(Default)]
struct Exits {
    breaks: Option<Vec<Interval>>,
    continues: Option<Vec<Interval>>,
    returns: Option<Vec<Interval>>,
}

/// `state` joined into what a way out has carried so far.
fn carry(into: &mut Option<Vec<Interval>>, state: &[Interval]) {
    *into = Some(match into.take() {
        Some(known) => join(&known, state),
        None => state.to_vec(),
    });
}

/// `state` with what a way out carried, if it carried anything.
fn with(state: Vec<Interval>, carried: &Option<Vec<Interval>>) -> Vec<Interval> {
    match carried {
        Some(carried) => join(&state, carried),
        None => state,
    }
}

/// A place in shared memory a pointer names.
struct Place {
    slot: usize,
    atomic: bool,
    own: bool,
}

/// What a value is of the invocation's own numbers in its group.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Own {
    /// Its `local_invocation_index`.
    Whole,
    /// Its `local_invocation_id`.
    Axes,
    /// A component of that.
    Axis(usize),
}

/// A call as it is walked: the function, what each argument is of the
/// invocation's own numbers, and what shared memory has had before it.
type Called = (Handle<Function>, Vec<Option<Own>>, Vec<Interval>);

/// The walk of one function, as it is called.
struct Intervals<'a, 'f, 'p> {
    group: &'a Group<'a>,
    function: &'a Function,
    info: &'a FunctionInfo,
    numbers: Vec<Option<Own>>,
    shared: &'a [Handle<naga::GlobalVariable>],
    found: &'a RefCell<&'f mut Found<'p>>,
    /// What each call walked left: helpers that each call the next twice
    /// are walked once each.
    known: &'a RefCell<HashMap<Called, Vec<Interval>>>,
}

impl Intervals<'_, '_, '_> {
    /// What shared memory has had once the function, begun at `state`, is
    /// through.
    fn run(&self, state: Vec<Interval>) -> Vec<Interval> {
        let mut exits = Exits::default();
        let end = self.block(&self.function.body, state, &mut exits);
        with(end, &exits.returns)
    }

    /// [`Self::run`] of `callee`, called with `arguments` at `state`.
    fn called(&self, callee: Handle<Function>, arguments: &[Handle<Expression>], state: Vec<Interval>) -> Vec<Interval> {
        let module = self.group.module;
        if !crate::check::is_plugins(module.functions.get_span(callee), self.group.plugin) {
            return state;
        }
        let numbers: Vec<_> = arguments.iter().map(|&argument| self.own_number(argument)).collect();
        let call = (callee, numbers.clone(), state.clone());
        if let Some(left) = self.known.borrow().get(&call) {
            return left.clone();
        }
        let inner = Intervals { function: &module.functions[callee], info: &self.group.infos[callee], numbers, ..*self };
        let left = inner.run(state);
        self.known.borrow_mut().insert(call, left.clone());
        left
    }

    /// Walks `block`; what each statement leaves standing in one another's
    /// way is told of at the first that shows it.
    fn block(&self, block: &Block, mut state: Vec<Interval>, exits: &mut Exits) -> Vec<Interval> {
        for (statement, span) in block.span_iter() {
            state = self.statement(statement, *span, state, exits);
            for interval in state.iter_mut().filter(|interval| interval.unparted() && !interval.told) {
                interval.told = true;
                self.found.borrow_mut().differs(*span, UNPARTED);
            }
        }
        state
    }

    fn statement(&self, statement: &Statement, span: Span, mut state: Vec<Interval>, exits: &mut Exits) -> Vec<Interval> {
        match *statement {
            Statement::Emit(ref range) => {
                for handle in range.clone() {
                    if let Expression::Load { pointer } = self.function.expressions[handle]
                        && let Some(place) = self.place(pointer)
                    {
                        read(&mut state, &place);
                    }
                }
            }
            Statement::Store { pointer, .. } => {
                if let Some(place) = self.place(pointer) {
                    if !place.own {
                        self.found.borrow_mut().differs(span, ONE_CELL);
                    }
                    let interval = &mut state[place.slot];
                    if place.atomic {
                        interval.atomics |= STORED;
                        self.found.borrow_mut().opened();
                    } else {
                        interval.written = true;
                    }
                }
            }
            Statement::Atomic { pointer, ref fun, .. } => {
                if let Some(place) = self.place(pointer) {
                    state[place.slot].atomics |= kind_of(fun);
                }
            }
            // `workgroupBarrier`, the one the check lets through.
            Statement::ControlBarrier(_) => state = vec![Interval::default(); state.len()],
            Statement::WorkGroupUniformLoad { pointer, .. } => {
                // A barrier, the load, a barrier.
                state = vec![Interval::default(); state.len()];
                debug_assert!(self.place(pointer).is_some(), "a uniform load reads shared memory");
            }
            Statement::Break => carry(&mut exits.breaks, &state),
            Statement::Continue => carry(&mut exits.continues, &state),
            Statement::Return { .. } => carry(&mut exits.returns, &state),
            Statement::Call { function, ref arguments, .. } => state = self.called(function, arguments, state),
            Statement::Block(ref inner) => state = self.block(inner, state, exits),
            Statement::If { ref accept, ref reject, .. } => {
                let accepted = self.block(accept, state.clone(), exits);
                let rejected = self.block(reject, state, exits);
                state = join(&accepted, &rejected);
            }
            Statement::Switch { ref cases, .. } => {
                // A break leaves the switch; a continue, the loop around it.
                // Each case starts from the switch's state: a case WGSL
                // falls through from is one of `case 1, 2:`'s selectors,
                // and its body is empty.
                let mut inner = Exits { breaks: None, continues: exits.continues.take(), returns: exits.returns.take() };
                let mut out = state.clone();
                for case in cases {
                    out = join(&out, &self.block(&case.body, state.clone(), &mut inner));
                }
                exits.continues = inner.continues;
                exits.returns = inner.returns;
                state = with(out, &inner.breaks);
            }
            Statement::Loop { ref body, ref continuing, .. } => {
                // Round the back edge until nothing new reaches the top; the
                // loop is left by a break, or by its `break if` after the
                // continuing.
                let mut top = state.clone();
                loop {
                    let mut inner = Exits { returns: exits.returns.take(), ..Exits::default() };
                    let end = self.block(body, top.clone(), &mut inner);
                    let after = self.block(continuing, with(end, &inner.continues), &mut Exits::default());
                    exits.returns = inner.returns;
                    let next = join(&state, &after);
                    if next == top {
                        state = with(after, &inner.breaks);
                        break;
                    }
                    top = next;
                }
            }
            _ => {}
        }
        state
    }

    /// The shared place `pointer` names, if it names one.
    fn place(&self, pointer: Handle<Expression>) -> Option<Place> {
        let module = self.group.module;
        let mut steps = Vec::new();
        let mut at = pointer;
        let global = loop {
            match self.function.expressions[at] {
                Expression::Access { base, index } => {
                    steps.push(Some(index));
                    at = base;
                }
                Expression::AccessIndex { base, .. } => {
                    steps.push(None);
                    at = base;
                }
                Expression::GlobalVariable(global) => break global,
                _ => return None,
            }
        };
        let slot = self.shared.iter().position(|&shared| shared == global)?;
        steps.reverse();
        let pointee = match *self.info[pointer].ty.inner_with(&module.types) {
            TypeInner::Pointer { base, .. } => &module.types[base].inner,
            ref other => other,
        };
        let atomic = matches!(pointee, TypeInner::Atomic(_));
        Some(Place { slot, atomic, own: self.own(module.global_variables[global].ty, &steps) })
    }

    /// Whether every array level down from `ty` is indexed by the
    /// invocation's own number alone (Q9), each long enough that no index
    /// is clamped onto another's (Restrict), and together they tell the
    /// group's invocations apart — the whole index, or each axis the group
    /// spans.
    fn own(&self, mut ty: Handle<naga::Type>, steps: &[Option<Handle<Expression>>]) -> bool {
        let size = self.group.render.workgroup_size;
        let mut covered = [false; 3];
        let mut whole = false;
        for step in steps {
            let TypeInner::Array { base, size: naga::ArraySize::Constant(length), .. } = self.group.module.types[ty].inner else {
                break;
            };
            let Some(index) = step else { return false };
            let reach = match self.own_number(*index) {
                Some(Own::Whole) => {
                    whole = true;
                    invocations(self.group.render)
                }
                Some(Own::Axis(axis)) => {
                    covered[axis] = true;
                    size[axis]
                }
                Some(Own::Axes) | None => return false,
            };
            if length.get() < reach {
                return false;
            }
            ty = base;
        }
        whole || (0..3).all(|axis| covered[axis] || size[axis] == 1)
    }

    /// What `value` is of the invocation's own numbers, if it is one.
    fn own_number(&self, value: Handle<Expression>) -> Option<Own> {
        match self.function.expressions[value] {
            Expression::FunctionArgument(argument) => self.numbers[argument as usize],
            Expression::AccessIndex { base, index: axis } => match self.own_number(base) {
                Some(Own::Axes) => Some(Own::Axis(axis as usize)),
                _ => None,
            },
            Expression::As { expr, .. } => self.own_number(expr),
            _ => None,
        }
    }
}

fn read(state: &mut [Interval], place: &Place) {
    let interval = &mut state[place.slot];
    if place.atomic {
        interval.atomic_read = true;
    } else if !place.own {
        interval.read_past_own = true;
    }
}
