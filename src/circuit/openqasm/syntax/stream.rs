//! Cursor over a token slice, shared by the expression and statement parsers.

use super::lexer::{Kind, Token};
use crate::circuit::dynamic::ClassicalValue;
use crate::error::{PrismError, Result};

/// Nesting past which a parse fails rather than recursing further, so no source
/// can exhaust the stack. Bounds statements, conditions, sub-expressions, and
/// the depth of an expression tree.
pub(crate) const MAX_NESTING: usize = 256;

/// Free stack below which [`with_stack`] moves onto a fresh segment. Covers the
/// frames between two guarded calls, and dropping a tree [`MAX_NESTING`] deep
/// (under 100 KiB in a debug build).
const RED_ZONE: usize = 256 * 1024;

/// Size of each heap segment [`with_stack`] allocates.
const SEGMENT: usize = 4 * 1024 * 1024;

/// Run `walk` with at least [`RED_ZONE`] of stack, growing onto a heap segment when
/// the thread's own stack runs short. Every recursive walk of a syntax tree calls
/// through it, so depth is bounded by the nesting caps rather than the thread's
/// stack size.
#[inline(always)]
pub(crate) fn with_stack<T>(walk: impl FnOnce() -> T) -> T {
    stacker::maybe_grow(RED_ZONE, SEGMENT, walk)
}

/// `'t` is the token slice, `'a` the source it was read from. They are
/// separate so a tree outlives the slice it was parsed from.
pub(crate) struct Stream<'t, 'a> {
    tokens: &'t [Token<'a>],
    at: usize,
    /// Read the grammar `parse_dynamic` accepts: loops, and conditions and
    /// values over the full classical operator set.
    dynamic: bool,
    /// The program opened with an OpenQASM 2 header.
    legacy: bool,
    /// Read numbers as OpenQASM 2 does: every one is a real, and `^` is a power.
    reals: bool,
    depth: usize,
}

impl<'t, 'a> Stream<'t, 'a> {
    pub(crate) fn new(tokens: &'t [Token<'a>]) -> Self {
        Self {
            tokens,
            at: 0,
            dynamic: false,
            legacy: false,
            reals: false,
            depth: 0,
        }
    }

    pub(crate) fn dynamic(tokens: &'t [Token<'a>]) -> Self {
        Self {
            tokens,
            at: 0,
            dynamic: true,
            legacy: false,
            reals: false,
            depth: 0,
        }
    }

    pub(crate) fn is_dynamic(&self) -> bool {
        self.dynamic
    }

    pub(crate) fn set_legacy(&mut self, legacy: bool) {
        self.legacy = legacy;
    }

    /// Consume a number token and read it with `number`, as the version in force
    /// holds it.
    pub(crate) fn literal(
        &mut self,
        number: impl FnOnce(&str, usize) -> Result<ClassicalValue>,
    ) -> Result<ClassicalValue> {
        let token = self.advance();
        let value = number(token.text, token.line as usize)?;
        Ok(if self.reals {
            ClassicalValue::Float(value.to_float())
        } else {
            value
        })
    }

    /// Consume a power operator: `**`, or the `^` OpenQASM 2 spells it with.
    pub(crate) fn eat_power(&mut self) -> bool {
        self.eat(Kind::Pow) || (self.reals && self.eat(Kind::Caret))
    }

    /// Run `parse` over gate angles, the only expressions OpenQASM 2 has, by that
    /// version's rules when the program declared it.
    pub(crate) fn angles<T>(&mut self, parse: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.with_reals(self.legacy, parse)
    }

    /// Run `parse` over a subscript or a width, which counts in whole numbers
    /// even inside an angle.
    pub(crate) fn integers<T>(&mut self, parse: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        self.with_reals(false, parse)
    }

    fn with_reals<T>(
        &mut self,
        reals: bool,
        parse: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let outer = std::mem::replace(&mut self.reals, reals);
        let result = parse(self);
        self.reals = outer;
        result
    }

    /// The token the cursor sits on. Never past the end: a stream always ends
    /// with [`Kind::Eof`], which every caller may read repeatedly.
    pub(crate) fn peek(&self) -> Token<'a> {
        self.tokens[self.at.min(self.tokens.len() - 1)]
    }

    pub(crate) fn peek_at(&self, ahead: usize) -> Token<'a> {
        self.tokens[(self.at + ahead).min(self.tokens.len() - 1)]
    }

    pub(crate) fn kind(&self) -> Kind {
        self.peek().kind
    }

    pub(crate) fn line(&self) -> usize {
        self.peek().line as usize
    }

    pub(crate) fn at_end(&self) -> bool {
        self.kind() == Kind::Eof
    }

    pub(crate) fn advance(&mut self) -> Token<'a> {
        let token = self.peek();
        if token.kind != Kind::Eof {
            self.at += 1;
        }
        token
    }

    /// Consume the next token when it is `kind`, reporting whether it was.
    pub(crate) fn eat(&mut self, kind: Kind) -> bool {
        if self.kind() == kind {
            self.advance();
            true
        } else {
            false
        }
    }

    pub(crate) fn eat_keyword(&mut self, word: &str) -> bool {
        if self.is_keyword(word) {
            self.advance();
            true
        } else {
            false
        }
    }

    pub(crate) fn is_keyword(&self, word: &str) -> bool {
        let token = self.peek();
        token.kind == Kind::Ident && token.text == word
    }

    pub(crate) fn expect(&mut self, kind: Kind) -> Result<Token<'a>> {
        if self.kind() == kind {
            return Ok(self.advance());
        }
        Err(self.expected(kind.describe()))
    }

    pub(crate) fn expect_ident(&mut self) -> Result<&'a str> {
        Ok(self.expect(Kind::Ident)?.text)
    }

    /// Run `parse` one nesting level deeper, failing past [`MAX_NESTING`].
    pub(crate) fn nested<T>(&mut self, parse: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if self.depth == MAX_NESTING {
            return Err(self.too_deep());
        }
        self.depth += 1;
        let result = with_stack(|| parse(self));
        self.depth -= 1;
        result
    }

    pub(crate) fn too_deep(&self) -> PrismError {
        PrismError::Parse {
            line: self.line(),
            message: format!("the source nests deeper than {MAX_NESTING} levels"),
        }
    }

    /// Error naming what the grammar wanted and what stood there instead.
    pub(crate) fn expected(&self, wanted: &str) -> PrismError {
        let token = self.peek();
        PrismError::Parse {
            line: token.line as usize,
            message: format!(
                "expected {wanted}, found {} at column {}",
                token.describe(),
                token.column
            ),
        }
    }

    /// Position to restore with [`Stream::rewind`], for the one decision the
    /// grammar cannot make on a fixed lookahead.
    pub(crate) fn mark(&self) -> usize {
        self.at
    }

    pub(crate) fn rewind(&mut self, mark: usize) {
        self.at = mark;
    }

    /// The tokens read since `mark`, followed by an end of input, so a later
    /// [`Stream`] can read them again.
    pub(crate) fn since(&self, mark: usize) -> Box<[Token<'a>]> {
        let end = Token {
            kind: Kind::Eof,
            text: "",
            ..self.peek()
        };
        self.tokens[mark..self.at]
            .iter()
            .copied()
            .chain(std::iter::once(end))
            .collect()
    }
}
