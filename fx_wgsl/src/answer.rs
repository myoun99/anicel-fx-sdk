//! How each operation on floats is answered (same.rs has why): by the
//! device's own held, or by which of the library's functions (same.wgsl) —
//! what the pass puts it through, and what count.rs charges for it.

use naga::valid::FunctionInfo;
use naga::{
    Arena, BinaryOperator, Expression, Function, Handle, Literal, LocalVariable, MathFunction, Module, ScalarKind,
    TypeInner, UnaryOperator, VectorSize,
};

/// What a name of same.wgsl begins with where the function is left as it is
/// written.
pub(crate) const LEFT: &str = "anicel_host_left_";

/// The smallest and the largest a float is held to, as its bits without the
/// sign (same.wgsl's `anicel_host_left_held1`).
const LEAST: u32 = 0x0100_0000;
const PAST: u32 = 0x7f80_0000;

/// `x` as same.wgsl holds it.
pub(crate) fn held(x: f32) -> f32 {
    let bits = x.to_bits();
    let size = bits & 0x7fff_ffff;
    f32::from_bits(match size {
        _ if size < LEAST => 0,
        _ if size >= PAST => (bits & 0x8000_0000) | (PAST - 1),
        _ => bits,
    })
}

/// Code of a module's: a function of it, and what naga's validator found of
/// the function.
#[derive(Clone, Copy)]
pub(crate) struct Code<'m> {
    pub(crate) module: &'m Module,
    pub(crate) function: &'m Function,
    pub(crate) info: &'m FunctionInfo,
}

/// The components a float has: one, a vector's, or a matrix's columns and
/// rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    One,
    Vector(VectorSize),
    Matrix(VectorSize, VectorSize),
}

impl Shape {
    fn count(self) -> u32 {
        match self {
            Shape::One => 1,
            Shape::Vector(size) => size as u32,
            Shape::Matrix(columns, rows) => columns as u32 * rows as u32,
        }
    }
}

/// How an operation is answered.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Answer {
    /// As the device does: no float is made, or one is chosen or moved.
    AsIs,
    /// The device's own, held: the nearest float, or exact.
    Held,
    /// What is divided, times this, held.
    Times(f32),
    /// The least of the high and the most of the low: a device's own is
    /// another's where the low is past the high.
    Between,
    /// This of the library's, a component at a time.
    Each(&'static str),
    /// This of the library's, of the whole: its name ends with how many
    /// components what it is handed has.
    Sized(&'static str),
    /// This of the library's, whose name says how many.
    Named(&'static str),
    /// Products summed, a matrix one side of them.
    Rows,
    /// A matrix's columns, each the device's own, held.
    Columns,
    /// A number's two parts, as `modf` or `frexp` gives them in one.
    Two,
}

/// How an operation on whole numbers is answered that a device may have
/// wrong (whole.wgsl has which, and which device).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Whole {
    /// This of whole.wgsl's, a component at a time.
    Each(&'static str),
    /// The device's own, this side of it a number no compiler knows.
    Late(Handle<Expression>),
}

/// What a pointer points into.
#[derive(PartialEq)]
enum Root {
    /// A variable of the function's own ...
    Own(Handle<LocalVariable>),
    /// ... of its caller's, by which argument it was handed ...
    Handed(u32),
    /// ... or of the whole invocation's.
    Invocation,
}

impl<'m> Code<'m> {
    fn inner(self, handle: Handle<Expression>) -> &'m TypeInner {
        self.info[handle].ty.inner_with(&self.module.types)
    }

    /// The shape of a float, none of what is no float.
    pub(crate) fn float(self, handle: Handle<Expression>) -> Option<Shape> {
        match *self.inner(handle) {
            TypeInner::Scalar(scalar) if scalar.kind == ScalarKind::Float => Some(Shape::One),
            TypeInner::Vector { size, scalar } if scalar.kind == ScalarKind::Float => Some(Shape::Vector(size)),
            TypeInner::Matrix { columns, rows, .. } => Some(Shape::Matrix(columns, rows)),
            _ => None,
        }
    }

    /// The components of a scalar or a vector, whatever it is made of.
    pub(crate) fn components(self, handle: Handle<Expression>) -> u32 {
        match *self.inner(handle) {
            TypeInner::Vector { size, .. } => size as u32,
            _ => 1,
        }
    }

    /// How the operation `handle` is answered.
    pub(crate) fn answer(self, handle: Handle<Expression>) -> Answer {
        let float = self.float(handle);
        match self.function.expressions[handle] {
            Expression::Binary { op, left, right } if float.is_some() => self.sum(op, left, right),
            Expression::Unary { op: UnaryOperator::Negate, .. } if float.is_some() => Answer::Each("left_negated"),
            Expression::Math { fun, arg, .. } if float.is_some() || self.float(arg).is_some() => {
                of_builtin(fun).unwrap_or_else(|| unreachable!("the check refuses {fun:?} of floats"))
            }
            // Another number's bits, whatever float they make.
            Expression::As { kind: ScalarKind::Float, convert: None, .. } => Answer::Held,
            Expression::As { expr, kind: ScalarKind::Float, .. } => match self.inner(expr).scalar_kind() {
                Some(ScalarKind::Sint | ScalarKind::Uint) if self.few(expr) => Answer::AsIs,
                Some(ScalarKind::Sint) => Answer::Each("same_from_i32"),
                Some(ScalarKind::Uint) => Answer::Each("same_from_u32"),
                _ => Answer::AsIs,
            },
            _ => Answer::AsIs,
        }
    }

    /// How `handle` is answered where it is of whole numbers and a device may
    /// have it wrong; none of one that is a shift or a mask by another name,
    /// by a power of two the text says.
    pub(crate) fn whole(self, handle: Handle<Expression>) -> Option<Whole> {
        let signed = match self.inner(handle).scalar_kind()? {
            ScalarKind::Sint => true,
            ScalarKind::Uint => false,
            _ => return None,
        };
        let each = |of_u32, of_i32| Some(Whole::Each(if signed { of_i32 } else { of_u32 }));
        match self.function.expressions[handle] {
            Expression::Binary { op: BinaryOperator::Divide | BinaryOperator::Modulo, right, .. }
                if !signed && self.says(right, u32::is_power_of_two) =>
            {
                None
            }
            Expression::Binary { op: BinaryOperator::Divide, .. } => each("whole_over_u32", "whole_over_i32"),
            Expression::Binary { op: BinaryOperator::Modulo, .. } => each("whole_rest_u32", "whole_rest_i32"),
            Expression::Math { fun: MathFunction::CountLeadingZeros, .. } => each("left_zeros_u32", "left_zeros_i32"),
            Expression::Binary { op: BinaryOperator::Multiply, left, right }
            | Expression::Math { fun: MathFunction::Dot, arg: left, arg1: Some(right), .. } => {
                let shifts = |side| self.says(side, |word| word == 0 || word.is_power_of_two());
                let said = |side: &Handle<Expression>| self.says(*side, |_| true);
                // One the text says, for that costs nothing as it is run.
                let late = [left, right].into_iter().find(said).unwrap_or(right);
                (!shifts(left) && !shifts(right)).then_some(Whole::Late(late))
            }
            _ => None,
        }
    }

    /// Whether the text says what whole number each component of `handle` is
    /// and `is` says yes to all.
    fn says(self, handle: Handle<Expression>, is: impl Fn(u32) -> bool) -> bool {
        self.said(&self.function.expressions, handle, &is)
    }

    fn said(self, within: &Arena<Expression>, handle: Handle<Expression>, is: &impl Fn(u32) -> bool) -> bool {
        match within[handle] {
            Expression::Literal(Literal::U32(word)) => is(word),
            Expression::Literal(Literal::I32(word)) => is(word as u32),
            Expression::Constant(constant) => {
                self.said(&self.module.global_expressions, self.module.constants[constant].init, is)
            }
            Expression::Splat { value, .. } => self.said(within, value, is),
            Expression::Compose { ref components, .. } => components.iter().all(|&part| self.said(within, part, is)),
            _ => false,
        }
    }

    /// Whether the `at`th of `arguments`, a pointer, is to the whole of a
    /// variable of the function's or its caller's, and no other of them into
    /// that one.
    pub(crate) fn is_handed_alone(self, at: usize, arguments: &[Handle<Expression>]) -> bool {
        let (whole, root) = self.root(arguments[at]);
        let into_it = arguments.iter().filter(|&&argument| self.root(argument).1 == root).count();
        whole && root != Root::Invocation && into_it == 1
    }

    /// Whether `pointer` is to the whole of what it points into, and that. Of
    /// what is no pointer, nothing a pointer to a function's own points into.
    fn root(self, mut pointer: Handle<Expression>) -> (bool, Root) {
        let mut whole = true;
        loop {
            let root = match self.function.expressions[pointer] {
                Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                    (whole, pointer) = (false, base);
                    continue;
                }
                Expression::LocalVariable(own) => Root::Own(own),
                Expression::FunctionArgument(at) => Root::Handed(at),
                _ => Root::Invocation,
            };
            return (whole, root);
        }
    }

    /// The size of a vector of whole numbers, none of one alone, and whether
    /// they are signed.
    pub(crate) fn whole_shape(self, handle: Handle<Expression>) -> (Option<VectorSize>, bool) {
        let inner = self.inner(handle);
        let size = match *inner {
            TypeInner::Vector { size, .. } => Some(size),
            _ => None,
        };
        (size, inner.scalar_kind() == Some(ScalarKind::Sint))
    }

    fn sum(self, op: BinaryOperator, left: Handle<Expression>, right: Handle<Expression>) -> Answer {
        let matrix = |side| matches!(self.float(side), Some(Shape::Matrix(..)));
        let one = |side| self.float(side) == Some(Shape::One);
        match op {
            BinaryOperator::Multiply if (matrix(left) && !one(right)) || (matrix(right) && !one(left)) => Answer::Rows,
            _ if matrix(left) || matrix(right) => Answer::Columns,
            BinaryOperator::Divide => self.one_over(right).map_or(Answer::Each("left_quotient"), Answer::Times),
            BinaryOperator::Modulo => Answer::Each("same_remainder"),
            _ => Answer::Held,
        }
    }

    /// What is nearest to one over a number the text says — none where that
    /// or the number is no float this holds.
    fn one_over(self, handle: Handle<Expression>) -> Option<f32> {
        let number = match self.function.expressions[handle] {
            Expression::Literal(Literal::F32(number)) => number,
            Expression::Splat { value, .. } => return self.one_over(value),
            Expression::Constant(constant) => {
                let global = &self.module.global_expressions;
                let Expression::Literal(Literal::F32(number)) = global[self.module.constants[constant].init] else {
                    return None;
                };
                number
            }
            _ => return None,
        };
        let over = 1.0 / number;
        (held(number) == number && held(over) == over && over != 0.0).then_some(over)
    }

    /// Whether a whole number is of 24 bits at the most by how it is written
    /// — a byte of a word, masked, shifted out or unpacked —, so a float as
    /// it is.
    fn few(self, handle: Handle<Expression>) -> bool {
        let word = |handle: Handle<Expression>| match self.function.expressions[handle] {
            Expression::Literal(Literal::U32(word)) => Some(word),
            Expression::Literal(Literal::I32(word)) => u32::try_from(word).ok(),
            _ => None,
        };
        match self.function.expressions[handle] {
            Expression::Literal(Literal::U32(word)) => word <= 1 << 24,
            Expression::Literal(Literal::I32(word)) => word.unsigned_abs() <= 1 << 24,
            Expression::Binary { op: BinaryOperator::And, left, right } => {
                [left, right].into_iter().any(|side| word(side).is_some_and(|mask| mask < 1 << 24))
            }
            Expression::Binary { op: BinaryOperator::ShiftRight, right, .. } => {
                word(right).is_some_and(|by| (8..32).contains(&by))
            }
            Expression::Compose { ref components, .. } => components.iter().all(|&part| self.few(part)),
            Expression::Splat { value, .. } => self.few(value),
            // A component of what is few, or several.
            Expression::AccessIndex { base, .. } => self.few(base),
            Expression::Swizzle { vector, .. } => self.few(vector),
            Expression::CallResult(function) => matches!(
                self.module.functions[function].name.as_deref(),
                Some("anicel_host_unpack4xU8" | "anicel_host_unpack4xI8")
            ),
            _ => false,
        }
    }

    /// What the answer to `handle` costs past the operation as it is written:
    /// the library's function that answers it with how often it is called, or
    /// how many operations a matrix's is made of (count.rs). Nothing of what
    /// the library leaves as it is written.
    pub(crate) fn past_what_is_written(self, handle: Handle<Expression>) -> Past {
        if self.is_left() {
            return Past::Operations(0);
        }
        let of = |name: String, times: u32| Past::Calls(name, times);
        match (self.answer(handle), &self.function.expressions[handle]) {
            (Answer::Each(name), _) => of(full(name), self.components(handle)),
            (Answer::Named(name), _) => of(full(name), 1),
            (Answer::Sized(name), &Expression::Math { arg, .. }) => of(self.sized(name, arg), 1),
            (Answer::Rows, &Expression::Binary { left, right, .. }) => {
                let count = |side| self.float(side).map_or(1, Shape::count);
                // A product and a sum for each of the matrix's, times the
                // columns the other side has.
                let columns = |side| match self.float(side) {
                    Some(Shape::Matrix(columns, _)) => columns as u32,
                    _ => 1,
                };
                Past::Operations(2 * count(left).max(count(right)) * columns(left).min(columns(right)))
            }
            (Answer::Columns, _) => Past::Operations(self.float(handle).map_or(1, Shape::count)),
            (Answer::Between, _) => Past::Operations(1),
            (Answer::Two, &Expression::Math { arg, .. }) => Past::Operations(8 * self.components(arg)),
            _ => Past::Operations(0),
        }
    }

    /// Whether this is what the library leaves as it is written.
    pub(crate) fn is_left(self) -> bool {
        self.function.name.as_deref().is_some_and(|name| name.starts_with(LEFT))
    }

    /// The library's `name` for what has as many components as `argument`.
    pub(crate) fn sized(self, name: &str, argument: Handle<Expression>) -> String {
        let size = match self.float(argument) {
            Some(Shape::Vector(size) | Shape::Matrix(size, _)) => size as u32,
            _ => 1,
        };
        format!("{}{size}", full(&format!("same_{name}")))
    }
}

/// What an answer costs past the one operation that is written.
pub(crate) enum Past {
    /// A call of this function of the library's, so many times.
    Calls(String, u32),
    /// So many operations more.
    Operations(u32),
}

/// `name` as the library has it.
pub(crate) fn full(name: &str) -> String {
    format!("anicel_host_{name}")
}

/// How `fun` of floats is answered; `None` of one that is no float's. ⛔No
/// `_`: a builtin that naga reads from the day it is taken newer is to have
/// its answer written here before the crate is built with it.
fn of_builtin(fun: MathFunction) -> Option<Answer> {
    use MathFunction as F;
    Some(match fun {
        F::Abs | F::Min | F::Max | F::Saturate | F::Sign | F::Step | F::Transpose => Answer::AsIs,
        F::Floor | F::Ceil | F::Trunc | F::Round => Answer::Held,
        F::Modf | F::Frexp => Answer::Two,
        F::Clamp => Answer::Between,
        F::Sin => Answer::Each("same_sin"),
        F::Cos => Answer::Each("same_cos"),
        F::Tan => Answer::Each("same_tan"),
        F::Asin => Answer::Each("same_asin"),
        F::Acos => Answer::Each("same_acos"),
        F::Atan => Answer::Each("same_atan"),
        F::Atan2 => Answer::Each("same_atan2"),
        F::Sinh => Answer::Each("same_sinh"),
        F::Cosh => Answer::Each("same_cosh"),
        F::Tanh => Answer::Each("same_tanh"),
        F::Asinh => Answer::Each("same_asinh"),
        F::Acosh => Answer::Each("same_acosh"),
        F::Atanh => Answer::Each("same_atanh"),
        F::Radians => Answer::Each("same_radians"),
        F::Degrees => Answer::Each("same_degrees"),
        F::Fract => Answer::Each("same_fract"),
        F::Exp => Answer::Each("same_exp"),
        F::Exp2 => Answer::Each("same_exp2"),
        F::Log => Answer::Each("same_log"),
        F::Log2 => Answer::Each("same_log2"),
        F::Pow => Answer::Each("same_pow"),
        F::Fma => Answer::Each("same_fma"),
        F::Mix => Answer::Each("same_mix"),
        F::SmoothStep => Answer::Each("same_smoothstep"),
        F::InverseSqrt => Answer::Each("same_inverse_root"),
        F::Sqrt => Answer::Each("left_root"),
        F::Ldexp => Answer::Each("left_scaled"),
        F::Dot => Answer::Sized("dot"),
        F::Length => Answer::Sized("length"),
        F::Distance => Answer::Sized("distance"),
        F::Normalize => Answer::Sized("normalize"),
        F::Cross => Answer::Sized("cross"),
        F::FaceForward => Answer::Sized("face_forward"),
        F::Reflect => Answer::Sized("reflect"),
        F::Refract => Answer::Sized("refract"),
        F::Determinant => Answer::Sized("determinant"),
        F::Pack4x8snorm => Answer::Named("same_pack4x8snorm"),
        F::Pack4x8unorm => Answer::Named("same_pack4x8unorm"),
        F::Pack2x16snorm => Answer::Named("same_pack2x16snorm"),
        F::Pack2x16unorm => Answer::Named("same_pack2x16unorm"),
        F::Unpack4x8snorm => Answer::Named("same_unpack4x8snorm"),
        F::Unpack4x8unorm => Answer::Named("same_unpack4x8unorm"),
        F::Unpack2x16snorm => Answer::Named("same_unpack2x16snorm"),
        F::Unpack2x16unorm => Answer::Named("same_unpack2x16unorm"),
        F::Pack2x16float => Answer::Named("same_pack2x16float"),
        F::Unpack2x16float => Answer::Named("same_unpack2x16float"),
        F::QuantizeToF16 => Answer::Each("same_quantized"),
        F::Dot4I8Packed
        | F::Dot4U8Packed
        | F::CountTrailingZeros
        | F::CountLeadingZeros
        | F::CountOneBits
        | F::ReverseBits
        | F::ExtractBits
        | F::InsertBits
        | F::FirstTrailingBit
        | F::FirstLeadingBit
        | F::Pack4xI8
        | F::Pack4xU8
        | F::Pack4xI8Clamp
        | F::Pack4xU8Clamp
        | F::Unpack4xI8
        | F::Unpack4xU8 => return None,
        // Another language's: WGSL has no name for either.
        F::Outer | F::Inverse => return None,
    })
}

