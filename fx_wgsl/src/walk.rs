//! What a block holds anywhere in it: under every `if`, every case of a
//! `switch` and every loop, its continuing too. A barrier the group waits
//! at (group.rs), a return out of a loop (uniform.rs) and a call for the
//! moment (lib.rs) are each found so.

use naga::{Block, Module, Statement};

/// Whether a statement `is` says yes to stands anywhere in `block`.
pub(crate) fn holds(block: &Block, is: &impl Fn(&Statement) -> bool) -> bool {
    block.iter().any(|statement| {
        is(statement)
            || match statement {
                Statement::Block(inner) => holds(inner, is),
                Statement::If { accept, reject, .. } => holds(accept, is) || holds(reject, is),
                Statement::Switch { cases, .. } => cases.iter().any(|case| holds(&case.body, is)),
                Statement::Loop { body, continuing, .. } => holds(body, is) || holds(continuing, is),
                _ => false,
            }
    })
}

/// Hands `to` every statement of `block`, wherever in it.
pub(crate) fn each(block: &Block, to: &mut impl FnMut(&Statement)) {
    let to = std::cell::RefCell::new(to);
    holds(block, &|statement| {
        (to.borrow_mut())(statement);
        false
    });
}

/// Which functions of a module come to a statement of some kind, in what
/// they call too.
pub(crate) struct Comes {
    is: fn(&Statement) -> bool,
    functions: Vec<bool>,
}

impl Comes {
    /// Asked of `module`'s functions for a statement `is` says yes to. A
    /// function stands after every one it calls (naga's validator refuses a
    /// call forward), so each is read once, however often it is called.
    pub(crate) fn to(module: &Module, is: fn(&Statement) -> bool) -> Self {
        let mut comes = Comes { is, functions: Vec::with_capacity(module.functions.len()) };
        for (_, function) in module.functions.iter() {
            let to_one = comes.in_block(&function.body);
            comes.functions.push(to_one);
        }
        comes
    }

    /// Whether `statement` is one, or a call of what comes to one.
    pub(crate) fn at(&self, statement: &Statement) -> bool {
        match statement {
            Statement::Call { function, .. } => self.functions[function.index()],
            other => (self.is)(other),
        }
    }

    /// Whether `block` comes to one.
    pub(crate) fn in_block(&self, block: &Block) -> bool {
        holds(block, &|statement| self.at(statement))
    }
}
