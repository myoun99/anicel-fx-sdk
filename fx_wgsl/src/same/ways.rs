//! A `switch` taken apart into `if`s, which every driver goes the right way
//! in (same.rs builds the rest of a function around them).
//!
//! 🚨A `switch` IS TAKEN APART because Intel's driver (32.0.101.8425, Arc
//! 140V, D3D12) goes the wrong way in one that chooses by a word of a
//! group's shared memory: 🔬3,752 of 4,096 answers wrong, the same DXIL
//! right on Windows' own software device (2026-12-30, card an-intel-driver-
//! takes-a-switch-over-shared-arrays-wrongly). `if`s it takes right. ⛔Not
//! the chosen word changed on its way — a mask, a shift, a sum with a zero no
//! compiler knows went wrong as it did; a `min` went right, for no reason
//! that is ours to rely on.

use naga::{
    BinaryOperator, Block, Expression, Handle, Literal, LocalVariable, Module, Scalar, Span, Statement, SwitchCase,
    SwitchValue, TypeInner,
};

use super::Body;

/// Whether any of `module`'s functions holds a `switch`.
pub(crate) fn chooses(module: &Module) -> bool {
    let functions = module.functions.iter().map(|(_, function)| function);
    let mut all = functions.chain(module.entry_points.iter().map(|entry| &entry.function));
    all.any(|function| crate::walk::holds(&function.body, &|statement| matches!(statement, Statement::Switch { .. })))
}

impl Body<'_, '_> {
    /// Writes `truth` where `told` points.
    pub(super) fn tell(&mut self, out: &mut Block, told: Handle<Expression>, truth: bool) {
        let value = self.put(Expression::Literal(Literal::Bool(truth)));
        out.push(Statement::Store { pointer: told, value }, Span::default());
    }

    /// A `switch` over `selector` as an `if` for each of its ways, one after
    /// the other: no two of them take one word, and the default's is taken
    /// where none did — with no `if` where every other way returns, so that a
    /// function that ends with them still does.
    ///
    /// A `break` that is not a way's last word needs something to leave: a
    /// loop of one turn around them. A `continue` in that is the loop's
    /// around it, so it is told of, and taken once this one is left.
    pub(super) fn apart(&mut self, out: &mut Block, selector: Handle<Expression>, cases: &[SwitchCase]) {
        let ways = ways(cases);
        let leaves = ways.iter().any(|(_, body)| breaks(body));
        let around = self.goes_on;
        if !leaves {
            return self.each_way(out, selector, &ways);
        }
        let told = ways.iter().any(|(_, body)| goes_on(body)).then(|| {
            let ty = naga::Type { name: None, inner: TypeInner::Scalar(Scalar::BOOL) };
            let ty = self.turn.made.types.insert(ty, Span::default());
            let kept = self.variables.append(LocalVariable { name: None, ty, init: None }, Span::default());
            self.put(Expression::LocalVariable(kept))
        });
        if let Some(told) = told {
            self.tell(out, told, false);
        }
        self.goes_on = told;
        let mut once = Block::new();
        self.each_way(&mut once, selector, &ways);
        once.push(Statement::Break, Span::default());
        out.push(Statement::Loop { body: once, continuing: Block::new(), break_if: None }, Span::default());
        self.goes_on = around;
        if let Some(told) = told {
            self.emitter.start(&self.made);
            let condition = self.put(Expression::Load { pointer: told });
            self.flush(out);
            let accept = self.block(&Block::from_vec(vec![Statement::Continue]));
            out.push(Statement::If { condition, accept, reject: Block::new() }, Span::default());
        }
    }

    /// An `if` for each of `ways`, the default's last.
    fn each_way(&mut self, out: &mut Block, selector: Handle<Expression>, ways: &[Way<'_>]) {
        let mut taken: Option<Handle<Expression>> = None;
        let by_name = ways.iter().filter(|(values, _)| !values.contains(&SwitchValue::Default));
        for (values, body) in by_name {
            let its = self.is_one_of(out, selector, values).expect("a way has a word");
            taken = Some(match taken {
                None => its,
                Some(taken) => self.either(out, taken, its),
            });
            let accept = self.block(&Block::from_vec(body.to_vec()));
            out.push(Statement::If { condition: its, accept, reject: Block::new() }, Span::default());
        }
        let default = ways.iter().find(|(values, _)| values.contains(&SwitchValue::Default));
        let (_, body) = default.expect("a switch has a default");
        let mut body = self.block(&Block::from_vec(body.to_vec()));
        let all_return = ways.iter().all(|(values, body)| values.contains(&SwitchValue::Default) || returns(body));
        match taken {
            Some(condition) if !all_return => {
                out.push(Statement::If { condition, accept: Block::new(), reject: body }, Span::default());
            }
            _ => out.append(&mut body),
        }
    }

    /// Whether `selector` is one of `values`, none where there are none.
    fn is_one_of(
        &mut self,
        out: &mut Block,
        selector: Handle<Expression>,
        values: &[SwitchValue],
    ) -> Option<Handle<Expression>> {
        values.iter().fold(None, |met, value| {
            let right = self.put(Expression::Literal(match *value {
                SwitchValue::I32(value) => Literal::I32(value),
                SwitchValue::U32(value) => Literal::U32(value),
                SwitchValue::Default => unreachable!("the default is taken where no word is"),
            }));
            self.emitter.start(&self.made);
            let its = self.put(Expression::Binary { op: BinaryOperator::Equal, left: selector, right });
            self.flush(out);
            Some(match met {
                None => its,
                Some(met) => self.either(out, met, its),
            })
        })
    }

    fn either(&mut self, out: &mut Block, left: Handle<Expression>, right: Handle<Expression>) -> Handle<Expression> {
        self.emitter.start(&self.made);
        let either = self.put(Expression::Binary { op: BinaryOperator::LogicalOr, left, right });
        self.flush(out);
        either
    }
}

/// A way of a `switch`: the words it is taken by, and its statements but for
/// a `break` that ends them.
type Way<'b> = (Vec<SwitchValue>, &'b [Statement]);

/// The ways of a `switch`. A case that falls through is one word more of the
/// next's.
fn ways(cases: &[SwitchCase]) -> Vec<Way<'_>> {
    let mut ways = Vec::new();
    let mut values = Vec::new();
    for case in cases {
        values.push(case.value);
        if case.fall_through {
            assert!(case.body.is_empty(), "WGSL has no case that runs on into the next");
            continue;
        }
        let body = match &case.body[..] {
            [body @ .., Statement::Break] => body,
            body => body,
        };
        ways.push((std::mem::take(&mut values), body));
    }
    ways
}

/// Whether `body` has a `break` of its own: one in a loop or a `switch` in it
/// is theirs.
fn breaks(body: &[Statement]) -> bool {
    body.iter().any(|statement| match statement {
        Statement::Break => true,
        Statement::Block(inner) => breaks(inner),
        Statement::If { accept, reject, .. } => breaks(accept) || breaks(reject),
        _ => false,
    })
}

/// Whether `body` has a `continue` of the loop it stands in.
fn goes_on(body: &[Statement]) -> bool {
    body.iter().any(|statement| match statement {
        Statement::Continue => true,
        Statement::Block(inner) => goes_on(inner),
        Statement::If { accept, reject, .. } => goes_on(accept) || goes_on(reject),
        Statement::Switch { cases, .. } => cases.iter().any(|case| goes_on(&case.body)),
        _ => false,
    })
}

/// Whether every way through `body` returns.
fn returns(body: &[Statement]) -> bool {
    match body.last() {
        Some(Statement::Return { .. }) => true,
        Some(Statement::Block(inner)) => returns(inner),
        Some(Statement::If { accept, reject, .. }) => returns(accept) && returns(reject),
        Some(Statement::Switch { cases, .. }) => ways(cases).iter().all(|(_, body)| returns(body) && !breaks(body)),
        _ => false,
    }
}
