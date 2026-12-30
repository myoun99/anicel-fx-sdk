//! WHAT A DEVICE ANSWERS ITS OWN WAY, ALIKE ON EVERY ONE: each operation on
//! floats a plugin's kernel holds put through one that answers the same
//! everywhere (answer.rs, same.wgsl), and each `switch` taken apart into
//! `if`s (same/ways.rs) — over naga's own IR, as the plugin is opened.
//!
//! 🗣️유저 2026-12-30 (card a-plugin-may-draw-with-floats-and-the-devices-
//! limits): 「전플랫폼 동일결과는 지켜지는거지? 그거만 지켜지면 뭘 하든
//! 상관없어」, 「목표는 너가 말한대로 열고 앱이 같게 만들어주는것」. ↩️Till
//! then floats were opened and told of: each device rounded them in a last
//! place of its own.
//!
//! What makes two devices differ, and what is done of it:
//!
//! * A sum or a product alone is the nearest float on every one. What
//!   differs is what a compiler makes of several — a product and a sum
//!   fused into one step, a sum moved past another —, and what is tiny, past
//!   the largest or a signed zero. So each one's result goes through
//!   integers with a zero no compiler knows, and those three are made one.
//! * A quotient, a root, a sine or a power is each device's own, a few last
//!   places apart. A quotient and a root are guessed by the device and put
//!   right in integers; the rest are polynomials, made of such sums.
//!
//! 🔬Surface Pro 11 (Arc, D3D12), an A18 Pro and an M5 (Metal), 2026-12-30:
//! nineteen operations over 262,144 pairs of numbers each and three
//! pictures, bit for bit alike; as they are written, sixteen of the nineteen
//! differed. It costs a kernel of floats four to seven times its time.
//!
//! 📐That a device's sum or product alone is one of the two floats beside
//! the true one is what D3D's, Metal's and Vulkan's specifications say of
//! 32-bit ones. Which of the two, none does: D3D 11 lets a device cut the
//! rest off, Metal's (8.2) lets one round toward zero, and Vulkan's leaves
//! it to each ("the rounding mode is not specified"). Every device met takes
//! the nearest; ⚠️a host asks its own before it draws with a plugin that
//! holds floats ([`crate::Kernel::holds_floats`]). How near a guess of a
//! quotient or a root is does not matter past a few last places.
//!
//! A division by a number written there is a product with what is nearest to
//! one over it: within a last place and a half, and alike.
//!
//! A sine, a power or a logarithm of numbers alone is worked out by naga as
//! it reads them, with the maths of the machine it runs on: it is put off
//! till the plugin is run ([`put_off`]), and what cannot be is told of.

mod ways;

use std::collections::HashMap;

use naga::compact::{KeepUnused, compact};
use naga::proc::Emitter;
use naga::valid::ModuleInfo;
use naga::{
    Arena, AtomicFunction, BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, MathFunction,
    Module, Scalar, Span, Statement, TypeInner, VectorSize,
};

use crate::answer::{Answer, Code, LEFT, Shape, full, held};
pub(crate) use ways::chooses;

/// The functions a float is answered by, appended after the prelude where a
/// plugin holds one.
pub(crate) const LIBRARY: &str = include_str!("same.wgsl");

/// What the rest of [`LIBRARY`]'s names begin with, by how each is itself
/// taken.
const LIGHT: &str = "anicel_host_light_";
const SAME: &str = "anicel_host_same_";

/// `plugin` with each of `folded` — where a builtin that naga works out is
/// written — put off: its first number is a sum with a zero that is known
/// only as the plugin is run. And those that stay, for WGSL is to know them
/// before: in a `const`, or in what a variable outside a function starts as.
pub(crate) fn put_off(plugin: &str, folded: &[usize]) -> (String, Vec<usize>) {
    let with = |offsets: &[usize]| {
        let mut text = plugin.to_string();
        for &offset in offsets.iter().rev() {
            let open = offset + plugin[offset..].find('(').expect("a builtin is called");
            text.insert_str(open + 1, &format!("{LEFT}none() + "));
        }
        text
    };
    let reads = |text: &str| naga::front::wgsl::parse_str(&format!("{text}\n{}{LIBRARY}", crate::PRELUDE)).is_ok();
    let all = with(folded);
    if folded.is_empty() || reads(&all) {
        return (all, Vec::new());
    }
    let (late, stay): (Vec<_>, Vec<_>) = folded.iter().partition(|&&offset| reads(&with(&[offset])));
    (with(&late), stay)
}

/// `module` — a plugin's with the prelude after it — with each `switch` taken
/// apart, and each operation on floats put through its answer where the
/// plugin holds some: [`LIBRARY`] is in it then. Valid where `module` is.
pub(crate) fn alike(module: &Module, info: &ModuleInfo, floats: bool) -> Module {
    let mut turn =
        Turn { floats, made: module.clone(), moved: HashMap::new(), named: HashMap::new(), swapped: HashMap::new() };
    turn.made.functions = Arena::new();
    turn.name_the_nameless();
    for (_, expression) in turn.made.global_expressions.iter_mut() {
        hold_number(expression);
    }
    // The library first, as it is written: the plugin's come to call it.
    let is_library = |function: &Function| {
        let name = function.name.as_deref().unwrap_or("");
        [LEFT, LIGHT, SAME].into_iter().any(|begins| name.starts_with(begins))
    };
    let mut order: Vec<_> = module.functions.iter().collect();
    order.sort_by_key(|(_, function)| !is_library(function));
    for (handle, function) in order {
        let name = function.name.clone().unwrap_or_default();
        let code = Code { module, function, info: &info[handle] };
        let made = if code.is_left() { function.clone() } else { turn.function(code, name.starts_with(LIGHT)) };
        let at = turn.made.functions.append(made, module.functions.get_span(handle));
        turn.moved.insert(handle, at);
        turn.named.insert(name, at);
    }
    for (index, entry) in module.entry_points.iter().enumerate() {
        let code = Code { module, function: &entry.function, info: info.get_entry_point(index) };
        turn.made.entry_points[index].function = turn.function(code, false);
    }
    turn.made
}

/// `module` as WGSL.
pub(crate) fn written(module: &Module, info: &ModuleInfo) -> Result<String, naga::back::wgsl::Error> {
    naga::back::wgsl::write_string(module, info, naga::back::wgsl::WriterFlags::empty())
}

/// `module` with what its entry point comes to alone.
pub(crate) fn drawn_alone(module: &Module) -> Module {
    let mut alone = module.clone();
    compact(&mut alone, KeepUnused::No);
    alone
}

/// A number the text says, held as every other float is.
fn hold_number(expression: &mut Expression) {
    if let Expression::Literal(Literal::F32(number)) = expression {
        *number = held(*number);
    }
}

/// A module on its way to its answers.
struct Turn {
    /// Whether the floats in it are answered: the prelude's are none that is
    /// drawn with where the plugin holds none.
    floats: bool,
    made: Module,
    /// Where each function that is made lies now, by where it lay ...
    moved: HashMap<Handle<Function>, Handle<Function>>,
    /// ... and by its name.
    named: HashMap<String, Handle<Function>>,
    /// What WGSL has no name for ([`Turn::name_the_nameless`]): where it lies
    /// now, by where the one with a name in its place does.
    swapped: HashMap<Handle<naga::Type>, Handle<naga::Type>>,
}

impl Turn {
    /// Gives a name to each type WGSL has none for — what `modf`, `frexp` and
    /// `atomicCompareExchangeWeak` give —, so that a variable the plugin keeps
    /// one in can be written.
    fn name_the_nameless(&mut self) {
        let made = &mut self.made;
        for (at, ty) in made.special_types.predeclared_types.values_mut().enumerate() {
            let nameless = made.types[*ty].clone();
            let named = naga::Type { name: Some(format!("AnicelHostTwo{at}")), inner: nameless.inner.clone() };
            made.types.replace(*ty, named);
            let nameless = made.types.insert(nameless, Span::default());
            self.swapped.insert(*ty, nameless);
            *ty = nameless;
        }
    }

    /// `code`'s function, its floats answered — `light` of one whose sums
    /// are kept apart and no more.
    fn function(&mut self, code: Code<'_>, light: bool) -> Function {
        let old = code.function;
        let mut body = Body {
            turn: self,
            code,
            light,
            made: Arena::new(),
            map: HashMap::new(),
            emitter: Emitter::default(),
            variables: Arena::new(),
            goes_on: None,
        };
        for (handle, expression) in old.expressions.iter() {
            if expression.needs_pre_emit() {
                let mut expression = expression.clone();
                hold_number(&mut expression);
                let at = body.made.append(expression, old.expressions.get_span(handle));
                body.map.insert(handle, at);
            }
        }
        // The old ones first, so each keeps its place; what a `switch` needs
        // comes after (Body::apart).
        for (handle, variable) in old.local_variables.iter() {
            let init = variable.init.map(|init| body.start(init));
            body.variables.append(LocalVariable { init, ..variable.clone() }, old.local_variables.get_span(handle));
        }
        let block = body.block(&old.body);
        Function {
            name: old.name.clone(),
            arguments: old.arguments.clone(),
            result: old.result.clone(),
            local_variables: body.variables,
            expressions: body.made,
            named_expressions: Default::default(),
            body: block,
            diagnostic_filter_leaf: old.diagnostic_filter_leaf,
        }
    }
}

/// A function on its way to its answers: its expressions made anew, in the
/// order they are computed, and where each of the old ones lies now.
struct Body<'t, 'm> {
    turn: &'t mut Turn,
    code: Code<'m>,
    light: bool,
    made: Arena<Expression>,
    map: HashMap<Handle<Expression>, Handle<Expression>>,
    emitter: Emitter,
    variables: Arena<LocalVariable>,
    /// Where a `continue` is told of that stands in a loop a `switch` was
    /// taken apart into, and is of the loop around that ([`Body::apart`]).
    goes_on: Option<Handle<Expression>>,
}

impl Body<'_, '_> {
    fn put(&mut self, expression: Expression) -> Handle<Expression> {
        self.made.append(expression, Span::default())
    }

    fn flush(&mut self, out: &mut Block) {
        if let Some((statement, span)) = self.emitter.finish(&self.made) {
            out.push(statement, span);
        }
    }

    /// A number, which stands in no range that is emitted.
    fn number(&mut self, out: &mut Block, number: f32) -> Handle<Expression> {
        self.flush(out);
        let made = self.put(Expression::Literal(Literal::F32(number)));
        self.emitter.start(&self.made);
        made
    }

    /// What the library's `name` answers `arguments`.
    fn call(&mut self, out: &mut Block, name: &str, arguments: Vec<Handle<Expression>>) -> Handle<Expression> {
        let made = self.turn.named.get(name);
        let function = *made.unwrap_or_else(|| unreachable!("same.wgsl has no `{name}` before what comes to it"));
        self.flush(out);
        let result = self.put(Expression::CallResult(function));
        out.push(Statement::Call { function, arguments, result: Some(result) }, Span::default());
        self.emitter.start(&self.made);
        result
    }

    /// What the device made of `size` components, held.
    fn held(&mut self, out: &mut Block, size: u32, made: Handle<Expression>) -> Handle<Expression> {
        let kept = if self.light { "apart" } else { "held" };
        self.call(out, &format!("{LEFT}{kept}{size}"), vec![made])
    }

    /// The `at`th component, or column, of what is `made`.
    fn part(&mut self, made: Handle<Expression>, at: u32) -> Handle<Expression> {
        self.put(Expression::AccessIndex { base: made, index: at })
    }

    /// Floats put together: a vector of `parts`, a matrix of them where each
    /// has `rows`, or the one there is.
    fn together(&mut self, parts: Vec<Handle<Expression>>, rows: Option<VectorSize>) -> Handle<Expression> {
        self.together_of(parts, rows, Scalar::F32)
    }

    fn together_of(
        &mut self,
        parts: Vec<Handle<Expression>>,
        rows: Option<VectorSize>,
        scalar: Scalar,
    ) -> Handle<Expression> {
        let size = match parts.len() {
            1 => return parts[0],
            2 => VectorSize::Bi,
            3 => VectorSize::Tri,
            _ => VectorSize::Quad,
        };
        let inner = match rows {
            Some(rows) => TypeInner::Matrix { columns: size, rows, scalar },
            None => TypeInner::Vector { size, scalar },
        };
        let ty = self.turn.made.types.insert(naga::Type { name: None, inner }, Span::default());
        self.put(Expression::Compose { ty, components: parts })
    }

    /// The library's `name` of each component of `arguments`; one that has
    /// no components is every component's.
    fn each(&mut self, out: &mut Block, name: &str, count: u32, arguments: &[Handle<Expression>]) -> Handle<Expression> {
        let parts = self.of_each(out, name, count, arguments);
        self.together(parts, None)
    }

    fn of_each(
        &mut self,
        out: &mut Block,
        name: &str,
        count: u32,
        arguments: &[Handle<Expression>],
    ) -> Vec<Handle<Expression>> {
        (0..count)
            .map(|at| {
                let of = arguments.iter().map(|argument| {
                    let made = self.map[argument];
                    if self.code.components(*argument) == 1 { made } else { self.part(made, at) }
                });
                let of = of.collect();
                self.call(out, name, of)
            })
            .collect()
    }

    /// The two parts of `x`, as `fun` gives them in one: what is past the
    /// point and the whole of it, or a half to one and the power of two it is
    /// times.
    fn two(
        &mut self,
        out: &mut Block,
        fun: MathFunction,
        x: Handle<Expression>,
        ty: Handle<naga::Type>,
    ) -> Handle<Expression> {
        let count = self.code.components(x);
        let components = if fun == MathFunction::Modf {
            let x = self.map[&x];
            let fun = MathFunction::Trunc;
            let whole = self.put(Expression::Math { fun, arg: x, arg1: None, arg2: None, arg3: None });
            let whole = self.held(out, count, whole);
            let part = self.put(Expression::Binary { op: BinaryOperator::Subtract, left: x, right: whole });
            vec![self.held(out, count, part), whole]
        } else {
            let part = self.each(out, &full("left_half_part"), count, &[x]);
            let power = self.of_each(out, &full("left_half_power"), count, &[x]);
            vec![part, self.together_of(power, None, Scalar::I32)]
        };
        self.put(Expression::Compose { ty, components })
    }

    /// Computes the old expression `handle`, answered as [`Code::answer`]
    /// says.
    fn compute(&mut self, out: &mut Block, handle: Handle<Expression>) {
        let old = &self.code.function.expressions[handle];
        let answer = if self.turn.floats { self.code.answer(handle) } else { Answer::AsIs };
        let made = match (answer, old) {
            (Answer::Held, _) => {
                let raw = self.as_it_was(old);
                self.held(out, self.code.components(handle), raw)
            }
            (Answer::Times(over), &Expression::Binary { left, .. }) => {
                let right = self.number(out, over);
                let raw = self.put(Expression::Binary { op: BinaryOperator::Multiply, left: self.map[&left], right });
                self.held(out, self.code.components(handle), raw)
            }
            (Answer::Between, _) => {
                let [x, low, high] = handed(old)[..] else { unreachable!("a clamp takes three") };
                let (x, low, high) = (self.map[&x], self.map[&low], self.map[&high]);
                let of = |fun, arg, arg1| Expression::Math { fun, arg, arg1: Some(arg1), arg2: None, arg3: None };
                let most = self.put(of(MathFunction::Max, x, low));
                self.put(of(MathFunction::Min, most, high))
            }
            (Answer::Each(name), _) => self.each(out, &full(name), self.code.components(handle), &handed(old)),
            (Answer::Whole(name), &Expression::Math { arg, .. }) => {
                let arguments = handed(old).iter().map(|argument| self.map[argument]).collect();
                self.call(out, &self.code.whole(name, arg), arguments)
            }
            (Answer::Named(name), _) => {
                let arguments = handed(old).iter().map(|argument| self.map[argument]).collect();
                self.call(out, &full(name), arguments)
            }
            (Answer::Rows, &Expression::Binary { left, right, .. }) => self.rows(out, left, right),
            (Answer::Columns, &Expression::Binary { op, left, right }) => self.columns(out, op, left, right),
            (Answer::Two, &Expression::Math { fun, arg, .. }) => {
                let naga::proc::TypeResolution::Handle(ty) = self.code.info[handle].ty else {
                    unreachable!("a type of its own")
                };
                self.two(out, fun, arg, ty)
            }
            _ => self.as_it_was(old),
        };
        self.map.insert(handle, made);
    }

    /// `left` and `right` by `op`, a column at a time: a matrix with another
    /// of its shape, or with one number.
    fn columns(
        &mut self,
        out: &mut Block,
        op: BinaryOperator,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        let shapes = [self.code.float(left), self.code.float(right)];
        let (columns, rows) = shapes
            .into_iter()
            .find_map(|shape| match shape {
                Some(Shape::Matrix(columns, rows)) => Some((columns, rows)),
                _ => None,
            })
            .expect("a matrix is one side");
        let made = [self.map[&left], self.map[&right]];
        let parts = (0..columns as u32)
            .map(|at| {
                let [left, right] = [0, 1].map(|side| match shapes[side] {
                    Some(Shape::Matrix(..)) => self.part(made[side], at),
                    _ => made[side],
                });
                let raw = self.put(Expression::Binary { op, left, right });
                self.held(out, rows as u32, raw)
            })
            .collect();
        self.together(parts, Some(rows))
    }

    /// The product of two of which one is a matrix and the other a matrix or
    /// a vector.
    fn rows(&mut self, out: &mut Block, left: Handle<Expression>, right: Handle<Expression>) -> Handle<Expression> {
        let made = [self.map[&left], self.map[&right]];
        match (self.code.float(left), self.code.float(right)) {
            (Some(Shape::Matrix(columns, rows)), Some(Shape::Vector(_))) => self.combined(out, made, columns, rows),
            (Some(Shape::Matrix(columns, rows)), Some(Shape::Matrix(across, _))) => {
                let parts = (0..across as u32)
                    .map(|at| {
                        let column = self.part(made[1], at);
                        self.combined(out, [made[0], column], columns, rows)
                    })
                    .collect();
                self.together(parts, Some(rows))
            }
            (Some(Shape::Vector(size)), Some(Shape::Matrix(columns, _))) => {
                let dot = format!("{SAME}dot{}", size as u32);
                let parts = (0..columns as u32)
                    .map(|at| {
                        let column = self.part(made[1], at);
                        self.call(out, &dot, vec![made[0], column])
                    })
                    .collect();
                self.together(parts, None)
            }
            other => unreachable!("no product of a matrix: {other:?}"),
        }
    }

    /// The `columns` of a matrix, each times its component of a vector,
    /// summed in the order they stand.
    fn combined(
        &mut self,
        out: &mut Block,
        [matrix, vector]: [Handle<Expression>; 2],
        columns: VectorSize,
        rows: VectorSize,
    ) -> Handle<Expression> {
        let mut sum = None;
        for at in 0..columns as u32 {
            let (column, by) = (self.part(matrix, at), self.part(vector, at));
            let product = self.put(Expression::Binary { op: BinaryOperator::Multiply, left: column, right: by });
            let product = self.held(out, rows as u32, product);
            sum = Some(match sum {
                None => product,
                Some(sum) => {
                    let raw = self.put(Expression::Binary { op: BinaryOperator::Add, left: sum, right: product });
                    self.held(out, rows as u32, raw)
                }
            });
        }
        sum.expect("a matrix has columns")
    }

    /// What a variable starts as: made of numbers alone, and emitted nowhere.
    fn start(&mut self, handle: Handle<Expression>) -> Handle<Expression> {
        if let Some(&made) = self.map.get(&handle) {
            return made;
        }
        let old = &self.code.function.expressions[handle];
        match old {
            Expression::Compose { components, .. } => components.iter().for_each(|&part| {
                self.start(part);
            }),
            Expression::Splat { value, .. } => {
                self.start(*value);
            }
            other => unreachable!("naga folds what a variable starts as, and this one is {other:?}"),
        }
        let made = self.as_it_was(old);
        self.map.insert(handle, made);
        made
    }

    /// `old` of what its own are now.
    fn as_it_was(&mut self, old: &Expression) -> Handle<Expression> {
        let at = |handle: Handle<Expression>| self.map[&handle];
        let made = match *old {
            Expression::Compose { ty, ref components } => {
                Expression::Compose { ty, components: components.iter().map(|&part| at(part)).collect() }
            }
            Expression::Access { base, index } => Expression::Access { base: at(base), index: at(index) },
            Expression::AccessIndex { base, index } => Expression::AccessIndex { base: at(base), index },
            Expression::Splat { size, value } => Expression::Splat { size, value: at(value) },
            Expression::Swizzle { size, vector, pattern } => Expression::Swizzle { size, vector: at(vector), pattern },
            Expression::Load { pointer } => Expression::Load { pointer: at(pointer) },
            Expression::Unary { op, expr } => Expression::Unary { op, expr: at(expr) },
            Expression::Binary { op, left, right } => Expression::Binary { op, left: at(left), right: at(right) },
            Expression::Select { condition, accept, reject } => {
                Expression::Select { condition: at(condition), accept: at(accept), reject: at(reject) }
            }
            Expression::Relational { fun, argument } => Expression::Relational { fun, argument: at(argument) },
            Expression::Math { fun, arg, arg1, arg2, arg3 } => {
                Expression::Math { fun, arg: at(arg), arg1: arg1.map(at), arg2: arg2.map(at), arg3: arg3.map(at) }
            }
            Expression::As { expr, kind, convert } => Expression::As { expr: at(expr), kind, convert },
            Expression::ArrayLength(array) => Expression::ArrayLength(at(array)),
            ref other => unreachable!("the check refuses {other:?}"),
        };
        self.put(made)
    }

    /// What a statement gives, which stands for `old` from there on.
    fn given(&mut self, old: Handle<Expression>, made: Expression) -> Handle<Expression> {
        let at = self.put(made);
        self.map.insert(old, at);
        at
    }

    fn block(&mut self, old: &Block) -> Block {
        let mut out = Block::with_capacity(old.len());
        for (statement, &span) in old.span_iter() {
            if let Statement::Emit(range) = statement {
                self.emitter.start(&self.made);
                for handle in range.clone() {
                    self.compute(&mut out, handle);
                }
                self.flush(&mut out);
            } else if let Statement::Switch { selector, cases } = statement {
                let selector = self.map[selector];
                self.apart(&mut out, selector, cases);
            } else if let (Statement::Continue, Some(told)) = (statement, self.goes_on) {
                self.tell(&mut out, told, true);
                out.push(Statement::Break, span);
            } else if let Statement::Atomic { pointer, fun, value, result } = statement {
                self.atomic(&mut out, self.map[pointer], fun, self.map[value], *result);
            } else {
                let made = self.statement(statement);
                out.push(made, span);
            }
        }
        out
    }

    /// An atomic, and what it gives: the two of one that compares put
    /// together again under the name they have here.
    fn atomic(
        &mut self,
        out: &mut Block,
        pointer: Handle<Expression>,
        fun: &AtomicFunction,
        value: Handle<Expression>,
        result: Option<Handle<Expression>>,
    ) {
        let fun = match *fun {
            AtomicFunction::Exchange { compare } => {
                AtomicFunction::Exchange { compare: compare.map(|compare| self.map[&compare]) }
            }
            other => other,
        };
        let old = result.map(|old| (old, self.code.function.expressions[old].clone()));
        let (result, two) = match old {
            Some((old, Expression::AtomicResult { ty, comparison: true })) => {
                let nameless = self.turn.swapped[&ty];
                let made = self.put(Expression::AtomicResult { ty: nameless, comparison: true });
                (Some(made), Some((old, made, ty)))
            }
            Some((old, given)) => (Some(self.given(old, given)), None),
            None => (None, None),
        };
        out.push(Statement::Atomic { pointer, fun, value, result }, Span::default());
        if let Some((old, made, ty)) = two {
            self.emitter.start(&self.made);
            let components = vec![self.part(made, 0), self.part(made, 1)];
            self.given(old, Expression::Compose { ty, components });
            self.flush(out);
        }
    }

    fn statement(&mut self, statement: &Statement) -> Statement {
        let at = |body: &Self, handle: &Handle<Expression>| body.map[handle];
        match statement {
            Statement::Block(inner) => Statement::Block(self.block(inner)),
            Statement::If { condition, accept, reject } => {
                Statement::If { condition: at(self, condition), accept: self.block(accept), reject: self.block(reject) }
            }
            Statement::Loop { body, continuing, break_if } => {
                let around = self.goes_on.take();
                let (body, continuing) = (self.block(body), self.block(continuing));
                self.goes_on = around;
                Statement::Loop { body, continuing, break_if: break_if.map(|condition| self.map[&condition]) }
            }
            Statement::Return { value } => Statement::Return { value: value.map(|value| self.map[&value]) },
            Statement::Store { pointer, value } => Statement::Store { pointer: at(self, pointer), value: at(self, value) },
            Statement::Call { function, arguments, result } => {
                let function = self.turn.moved[function];
                let arguments = arguments.iter().map(|argument| self.map[argument]).collect();
                let result = result.map(|old| self.given(old, Expression::CallResult(function)));
                Statement::Call { function, arguments, result }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                let pointer = at(self, pointer);
                let result = self.given(*result, self.code.function.expressions[*result].clone());
                Statement::WorkGroupUniformLoad { pointer, result }
            }
            Statement::Break | Statement::Continue | Statement::ControlBarrier(_) => statement.clone(),
            other => unreachable!("the check refuses {other:?}"),
        }
    }
}

/// What an operation is handed, in its order.
fn handed(expression: &Expression) -> Vec<Handle<Expression>> {
    match *expression {
        Expression::Unary { expr, .. } | Expression::As { expr, .. } => vec![expr],
        Expression::Binary { left, right, .. } => vec![left, right],
        Expression::Math { arg, arg1, arg2, arg3, .. } => [Some(arg), arg1, arg2, arg3].into_iter().flatten().collect(),
        ref other => unreachable!("answered by none of the library's: {other:?}"),
    }
}
