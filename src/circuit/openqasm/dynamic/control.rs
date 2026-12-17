//! Runtime control-flow lowering (branches, loops, subroutines, and streaming).

use std::collections::HashSet;

use super::super::runtime_analysis::RuntimeAnalysis;
use super::super::*;
use crate::circuit::dynamic::{
    self as dynamic, BinaryOp, ClassicalExpr, ClassicalType as RuntimeType, ClassicalValue,
    UnaryOp, VarId,
};
use crate::circuit::openqasm::syntax::ast::{AssignOp, Block, Condition, Operand, Stmt};
use crate::circuit::openqasm::syntax::expr::Expr;

use super::*;

impl<'a> Parser<'a> {
    pub(in crate::circuit::openqasm) fn resolve_short_circuit(
        &mut self,
        op: BinaryOp,
        left: &Expr<'a>,
        right: &Expr<'a>,
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<Expr<'a>> {
        self.require_streaming("a subroutine call under short-circuit evaluation", line)?;
        self.flush(std::mem::take(out));
        let left = self.lower_expr(left, line)?;
        let var = self.state().builder.declare(
            "short-circuit result",
            RuntimeType::Bool,
            ClassicalValue::Bool(false),
        );
        self.state()
            .builder
            .assign(var, ClassicalExpr::cast(RuntimeType::Bool, left.clone()));
        let condition = if op == BinaryOp::And {
            left
        } else {
            ClassicalExpr::unary(UnaryOp::Not, left)
        };
        self.state().builder.begin_if(condition);
        let right = self.resolve_calls(right, line, out)?;
        self.flush(std::mem::take(out));
        let value = self.lower_expr(&right, line)?;
        self.state()
            .builder
            .assign(var, ClassicalExpr::cast(RuntimeType::Bool, value));
        self.state().builder.end()?;
        Ok(Expr::Runtime(var))
    }
    pub(in crate::circuit::openqasm) fn exec_runtime_return(
        &mut self,
        value: Option<&ast::ReturnValue<'a>>,
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        let frame = self.def_result.as_ref().expect("runtime call frame");
        let var = frame.result_var;
        let bits = frame.bits.clone();
        match (value, var) {
            (Some(ast::ReturnValue::Value(value)), Some(var)) => {
                let value = self.resolve_calls(value, line, out)?;
                let value = self.lower_expr(&value, line)?;
                self.flush(std::mem::take(out));
                self.state().builder.assign(var, value);
            }
            (Some(ast::ReturnValue::Measure(source)), None) => {
                out.extend(Self::build_measurements(
                    self.qubits_of(source)?,
                    bits,
                    line,
                )?);
            }
            (Some(ast::ReturnValue::Value(value)), None) if !bits.is_empty() => {
                let value = self.resolve_calls(value, line, out)?;
                let value = self.lower_expr(&value, line)?;
                if matches!(value, ClassicalExpr::Const(ClassicalValue::Float(_))) {
                    return Err(parse_error(line, "a bit result needs an integer or bool"));
                }
                self.flush(std::mem::take(out));
                self.write_classical_bits(&bits, value, line)?;
            }
            (Some(ast::ReturnValue::Measure(_)), Some(_)) => {
                return Err(unsupported(
                    line,
                    "a measurement returned as a classical scalar",
                ));
            }
            _ => {}
        }
        self.flush(std::mem::take(out));
        self.state().builder.return_from_call()?;
        self.def_result
            .as_mut()
            .expect("runtime call frame")
            .returned = true;
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn assign_bit_parameter(
        &mut self,
        assign: &ast::ElementAssign<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("a write to a copied bit parameter", line)?;
        let width = self.state().bit_values[assign.array];
        let [index] = assign.indices.as_slice() else {
            return Err(parse_error(line, "a bit parameter takes one index"));
        };
        let operand = Operand {
            name: ast::OperandName::Register(assign.array),
            index: Some(ast::Index::Single(index.clone())),
            line,
        };
        let picks = self.pick_indices(
            width,
            operand.index.as_ref().expect("bit index"),
            ast::RegisterKind::Classical,
            &operand,
        )?;
        let index = picks[0];
        let var = self
            .runtime_var(assign.array)
            .expect("copied bit parameter");
        let word = ClassicalExpr::Var(var);
        let bit = ClassicalExpr::binary(
            dynamic::BinaryOp::BitAnd,
            ClassicalExpr::binary(
                dynamic::BinaryOp::Shr,
                word.clone(),
                ClassicalExpr::Const(ClassicalValue::Int(index as i128)),
            ),
            ClassicalExpr::Const(ClassicalValue::Int(1)),
        );
        let mut value = self.lower_expr(&assign.value, line)?;
        if let Some(op) = assign.op {
            value = ClassicalExpr::binary(op.binary(), bit, value);
        }
        let value = ClassicalExpr::binary(
            dynamic::BinaryOp::BitAnd,
            value,
            ClassicalExpr::Const(ClassicalValue::Int(1)),
        );
        let value = ClassicalExpr::binary(
            dynamic::BinaryOp::Shl,
            value,
            ClassicalExpr::Const(ClassicalValue::Int(index as i128)),
        );
        let cleared = ClassicalExpr::binary(
            dynamic::BinaryOp::BitAnd,
            word,
            ClassicalExpr::Const(ClassicalValue::Int(!(1i128 << index))),
        );
        self.state().builder.assign(
            var,
            ClassicalExpr::binary(dynamic::BinaryOp::BitOr, cleared, value),
        );
        Ok(())
    }
    pub(in crate::circuit::openqasm) fn def_is_runtime(
        &self,
        name: &str,
        params: &[ast::DefParam],
        args: &[ast::Argument],
    ) -> bool {
        self.dynamic.as_ref().is_some_and(|state| {
            state.analysis.runtime_defs.contains(name)
                || params.iter().zip(args).any(|(param, arg)| {
                    matches!(param, ast::DefParam::Value { .. }) && self.argument_is_runtime(arg)
                })
                || args.iter().any(|arg| {
                    match arg {
                        ast::Argument::Operand(operand) => operand.register(),
                        ast::Argument::Value(Expr::Ident(name)) => Some(*name),
                        ast::Argument::Value(Expr::Element(element)) => Some(element.array),
                        _ => None,
                    }
                    .is_some_and(|name| state.bit_values.contains_key(name))
                })
        })
    }

    pub(in crate::circuit::openqasm) fn runtime_bit_argument(
        &self,
        argument: &ast::Argument,
        line: usize,
    ) -> Result<Option<(usize, ClassicalExpr)>> {
        let operand = match argument {
            ast::Argument::Operand(operand) => std::borrow::Cow::Borrowed(operand),
            ast::Argument::Value(Expr::Ident(name)) => std::borrow::Cow::Owned(Operand {
                name: ast::OperandName::Register(name),
                index: None,
                line,
            }),
            ast::Argument::Value(Expr::Element(element)) if element.indices.len() == 1 => {
                std::borrow::Cow::Owned(Operand {
                    name: ast::OperandName::Register(element.array),
                    index: Some(subscript(&element.indices[0])),
                    line,
                })
            }
            _ => return Ok(None),
        };
        let Some((name, width)) = operand.register().and_then(|name| {
            self.dynamic
                .as_ref()
                .and_then(|state| state.bit_values.get(name).map(|width| (name, *width)))
        }) else {
            return Ok(None);
        };
        let value = ClassicalExpr::Var(self.runtime_var(name).expect("bit parameter binding"));
        let Some(index) = &operand.index else {
            return Ok(Some((width, value)));
        };
        let picks = self.pick_indices(width, index, ast::RegisterKind::Classical, &operand)?;
        if picks.is_empty() || picks.len() > 64 {
            return Err(unsupported(
                line,
                "a subroutine bit value wider than 64 bits",
            ));
        }
        let bit = |index: usize| {
            ClassicalExpr::binary(
                dynamic::BinaryOp::BitAnd,
                ClassicalExpr::binary(
                    dynamic::BinaryOp::Shr,
                    value.clone(),
                    ClassicalExpr::Const(ClassicalValue::Int(index as i128)),
                ),
                ClassicalExpr::Const(ClassicalValue::Int(1)),
            )
        };
        let selected = pack_bit_exprs(&picks, bit);
        Ok(Some((picks.len(), selected)))
    }

    pub(in crate::circuit::openqasm) fn execute_runtime_def(
        &mut self,
        name: &str,
        def: &DefDefinition<'a>,
        mut sub: Parser<'a>,
        args: Vec<(&'a str, ClassicalType, ClassicalExpr)>,
        line: usize,
    ) -> Result<Option<Expr<'a>>> {
        self.require_streaming("a runtime subroutine call", line)?;
        self.charge(args.len() + 1, line)?;
        let runtime_params = args
            .iter()
            .filter_map(|(name, _, value)| {
                (!matches!(value, ClassicalExpr::Const(_))).then_some(*name)
            })
            .collect::<Vec<_>>();
        let state = self.dynamic.as_mut().expect("runtime call");
        let analysis = RuntimeAnalysis::for_def(
            &def.body,
            &def.args,
            def.result.as_ref().is_some_and(|result| result.ty != "bit"),
            Rc::clone(&state.analysis.runtime_defs),
            &runtime_params,
        );
        let mut state = self.dynamic.take().expect("runtime call");
        let caller_analysis = std::mem::replace(&mut state.analysis, analysis);
        let caller_vars = std::mem::take(&mut state.vars);
        let caller_bits = std::mem::take(&mut state.bit_values);
        let caller_repeat = state.repeat;
        state.repeat += 1;
        sub.dynamic = Some(state);
        let mut ended = false;
        let result = (|| {
            let result_var =
                if let Some(result) = def.result.as_ref().filter(|result| result.ty != "bit") {
                    let kind = sub.classical_type(result.ty, result.width.as_ref(), line)?;
                    let ty = scalar_runtime_type(kind, line)?;
                    Some(sub.state().builder.declare(
                        format!("result of {name}"),
                        ty,
                        ClassicalValue::Int(0),
                    ))
                } else {
                    None
                };
            let frame = sub.def_result.as_mut().expect("call frame");
            frame.runtime = true;
            frame.result_var = result_var;
            sub.state().builder.begin_call();
            let mutable = def
                .args
                .iter()
                .filter_map(|param| match param {
                    ast::DefParam::Value { name, .. }
                        if sub
                            .state()
                            .analysis
                            .runtime
                            .contains(&(param as *const ast::DefParam as usize)) =>
                    {
                        Some(*name)
                    }
                    _ => None,
                })
                .collect::<HashSet<_>>();
            let bit_params = def
                .args
                .iter()
                .filter_map(|param| match param {
                    ast::DefParam::Bit { name, .. } => Some(*name),
                    _ => None,
                })
                .collect::<HashSet<_>>();
            for (name, kind, value) in args {
                Rc::make_mut(&mut sub.cregs).remove(name);
                Rc::make_mut(&mut sub.aliases).remove(name);
                sub.params.remove(name);
                Rc::make_mut(&mut sub.classical).insert(
                    name,
                    ClassicalDecl {
                        ty: kind,
                        constant: false,
                        value: None,
                    },
                );
                match value {
                    ClassicalExpr::Const(value) if !mutable.contains(name) => {
                        sub.param_vars
                            .as_mut()
                            .expect("callee bindings")
                            .insert(name, kind.store(value));
                    }
                    value => {
                        let ty = scalar_runtime_type(kind, line)?;
                        let var = sub
                            .state()
                            .builder
                            .declare(name, ty, ClassicalValue::Int(0));
                        sub.state().builder.assign(var, value);
                        sub.state().vars.insert(name, var);
                        if bit_params.contains(name) {
                            let RuntimeType::Uint { width } = ty else {
                                unreachable!("bit argument type")
                            };
                            sub.state().bit_values.insert(name, width as usize);
                        }
                        sub.param_vars
                            .as_mut()
                            .expect("callee bindings")
                            .remove(name);
                    }
                }
            }
            let instructions = sub.execute(&def.body)?;
            sub.flush(instructions);
            ended = sub.exit == Some(Exit::End);
            let fallthrough = sub.state().builder.end_call()?;
            if def.result.is_some() && fallthrough {
                return Err(parse_error(
                    line,
                    format!("def `{name}` reaches its end without a result"),
                ));
            }
            Ok(result_var.map(Expr::Runtime))
        })();
        let mut state = sub.dynamic.take().expect("callee state");
        state.analysis = caller_analysis;
        state.vars = caller_vars;
        state.bit_values = caller_bits;
        state.repeat = caller_repeat;
        self.dynamic = Some(state);
        if ended {
            self.exit = Some(Exit::End);
        }
        result
    }
    pub(in crate::circuit::openqasm) fn streaming(&self) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.collecting == 0)
    }

    pub(in crate::circuit::openqasm) fn state(&mut self) -> &mut DynamicState<'a> {
        self.dynamic.as_mut().expect("dynamic lowering only")
    }

    /// Move instructions a statement produced into the block being built.
    pub(in crate::circuit::openqasm) fn flush(&mut self, instructions: Vec<Instruction>) {
        if instructions.is_empty() {
            return;
        }
        let builder = &mut self.state().builder;
        for instruction in instructions {
            builder.add_instruction(instruction);
        }
    }

    pub(in crate::circuit::openqasm) fn require_streaming(
        &self,
        what: &str,
        line: usize,
    ) -> Result<()> {
        if self.streaming() {
            return Ok(());
        }
        Err(unsupported(
            line,
            format!(
                "{what} inside a guarded region, which lowers to one instruction; \
                 give the region a condition over a runtime value to make it a branch"
            ),
        ))
    }

    /// `target = value` or `target op= value` where `target` names classical
    /// bits, which only a dynamic program can write.
    pub(in crate::circuit::openqasm) fn assign_bits(
        &mut self,
        target: &Operand<'a>,
        op: Option<AssignOp>,
        value: &Expr<'a>,
        line: usize,
    ) -> Result<()> {
        if self.dynamic.is_none() {
            return Err(unsupported(
                line,
                format!(
                    "a write to classical bits `{}`; the instruction list has no classical \
                     write, and `openqasm::parse_dynamic` carries one",
                    target.describe()
                ),
            ));
        }
        let bits = self.bits_of(target)?;
        let mut lowered = self.lower_expr(value, line)?;
        if let Some(op) = op {
            let current = self.lower_expr(&operand_expr(target)?, line)?;
            lowered = ClassicalExpr::binary(op.binary(), current, lowered);
        }
        match lowered {
            ClassicalExpr::Const(ClassicalValue::Float(_)) => Err(parse_error(
                line,
                format!(
                    "`{}` holds bits and takes an integer or a bool, not `{value}`",
                    target.describe()
                ),
            )),
            ClassicalExpr::Const(value) if bits.len() > 64 => {
                let word = value.to_int();
                let values: Vec<bool> = (0..bits.len())
                    .map(|at| {
                        if at < 128 {
                            (word >> at) & 1 == 1
                        } else {
                            word < 0
                        }
                    })
                    .collect();
                self.write_constant_bits(&bits, &values, line)
            }
            lowered => self.write_classical_bits(&bits, lowered, line),
        }
    }

    /// Write the low bits of `value` to `bits`, least significant first.
    pub(in crate::circuit::openqasm) fn write_classical_bits(
        &mut self,
        bits: &[usize],
        value: ClassicalExpr,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("a write to a classical bit", line)?;
        if bits.len() > 64 {
            return Err(unsupported(
                line,
                format!(
                    "a write of {} bits from a runtime value, past the 64 a value holds",
                    bits.len()
                ),
            ));
        }
        self.charge(1, line)?;
        self.state().builder.write_bits(bits, value);
        Ok(())
    }

    /// Write `values` to `bits`, one write per 64 bits.
    pub(in crate::circuit::openqasm) fn write_constant_bits(
        &mut self,
        bits: &[usize],
        values: &[bool],
        line: usize,
    ) -> Result<()> {
        for (bits, values) in bits.chunks(64).zip(values.chunks(64)) {
            let word = values
                .iter()
                .rev()
                .fold(0u64, |acc, &bit| (acc << 1) | u64::from(bit));
            let value = ClassicalExpr::Const(ClassicalValue::Int(word.into()));
            self.write_classical_bits(bits, value, line)?;
        }
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn is_runtime_decl(&self, stmt: &Stmt) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.analysis.runtime.contains(&key(stmt)))
    }

    pub(in crate::circuit::openqasm) fn runtime_var(&self, name: &str) -> Option<VarId> {
        self.dynamic.as_ref()?.vars.get(name).copied()
    }

    pub(in crate::circuit::openqasm) fn forget_runtime(&mut self, name: &str) {
        if let Some(state) = self.dynamic.as_mut() {
            state.vars.remove(name);
        }
    }

    pub(in crate::circuit::openqasm) fn enter_collecting(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.collecting += 1;
        }
    }

    pub(in crate::circuit::openqasm) fn leave_collecting(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.collecting -= 1;
        }
    }

    /// Enter a `for` body, which runs its declarations once per pass.
    pub(in crate::circuit::openqasm) fn enter_static_loop(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.repeat += 1;
        }
    }

    pub(in crate::circuit::openqasm) fn leave_static_loop(&mut self) {
        if let Some(state) = self.dynamic.as_mut() {
            state.repeat -= 1;
        }
    }

    pub(in crate::circuit::openqasm) fn in_while(&self) -> bool {
        self.loops.contains(&Loop::While)
    }

    /// Whether a `for` needs its passes as blocks of the graph, because a
    /// measurement decides whether one of them breaks or continues.
    pub(in crate::circuit::openqasm) fn unrolls_into_graph(&self, stmt: &Stmt) -> bool {
        self.streaming()
            && self
                .dynamic
                .as_ref()
                .is_some_and(|state| state.analysis.unrolled.contains(&key(stmt)))
    }

    pub(in crate::circuit::openqasm) fn graph_depth(&self) -> usize {
        self.dynamic
            .as_ref()
            .map_or(0, |state| state.builder.depth())
    }

    pub(in crate::circuit::openqasm) fn begin_unrolled(&mut self) {
        self.state().builder.begin_unrolled();
    }

    pub(in crate::circuit::openqasm) fn next_pass(&mut self) -> Result<()> {
        self.state().builder.next_pass()
    }

    pub(in crate::circuit::openqasm) fn end_unrolled(&mut self) -> Result<()> {
        self.state().builder.end()
    }

    /// Whether a runtime `continue` has jumped from the pass being built to the
    /// next one, so a parse-time exit cannot stop the unrolling.
    pub(in crate::circuit::openqasm) fn pass_continued(&self) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.builder.pass_continued())
    }

    /// Whether a runtime `break` has jumped out of the innermost unrolled loop,
    /// so its exit is reached even where a parse-time `return` ended a pass.
    pub(in crate::circuit::openqasm) fn loop_broke(&self) -> bool {
        self.dynamic
            .as_ref()
            .is_some_and(|state| state.builder.loop_broke())
    }

    pub(in crate::circuit::openqasm) fn break_unrolled(&mut self) -> Result<()> {
        self.state().builder.break_loop()
    }

    /// The block count and the blocks charged so far, read at the start of a pass.
    pub(in crate::circuit::openqasm) fn pass_mark(&self) -> (usize, usize) {
        self.dynamic.as_ref().map_or((0, 0), |state| {
            (state.builder.block_count(), state.charged_blocks)
        })
    }

    /// Charge the blocks created since `mark` that an inner pass has not charged.
    pub(in crate::circuit::openqasm) fn charge_pass_blocks(
        &mut self,
        mark: (usize, usize),
        line: usize,
    ) -> Result<()> {
        let state = self.state();
        let created = state.builder.block_count() - mark.0;
        let own = created - (state.charged_blocks - mark.1);
        state.charged_blocks += own;
        self.charge(own * BLOCK_UNITS, line)
    }

    pub(in crate::circuit::openqasm) fn is_bit_name(&self, name: &str) -> bool {
        self.cregs.contains_key(name)
            || self
                .alias(name)
                .is_some_and(|alias| alias.kind == ast::RegisterKind::Classical)
    }

    // ---------------------------------------------------------- control flow

    /// Run a block whose execution the program decides at runtime, straight
    /// into the graph, in a scope of its own.
    pub(in crate::circuit::openqasm) fn branch_body(&mut self, block: &Block<'a>) -> Result<()> {
        let scope = self.open_scope();
        let was_nested = std::mem::replace(&mut self.nested, true);
        self.state().repeat += 1;
        let returned = self.def_result.as_ref().is_some_and(|frame| frame.returned);
        let result = self.execute(block);
        if let Some(frame) = self.def_result.as_mut().filter(|frame| frame.runtime) {
            frame.returned = returned;
        }
        self.state().repeat -= 1;
        self.nested = was_nested;
        self.close_scope(scope);
        let leftover = result?;
        self.flush(leftover);
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn exec_while(
        &mut self,
        condition: &Condition<'a>,
        body: &Block<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("`while`", line)?;
        if let Ok(expr) = condition_expr(condition)
            && expr
                .finds_call(&|name| self.def_defs.contains_key(name))
                .is_some()
        {
            self.state()
                .builder
                .begin_while_test(format!("while at line {line}"));
            let mut instructions = Vec::new();
            let value = self.resolve_calls(&expr, line, &mut instructions)?;
            self.flush(instructions);
            let value = self.lower_expr(&value, line)?;
            self.state().builder.finish_while_test(value)?;
        } else {
            let condition = self.lower_condition(condition, line)?;
            self.state()
                .builder
                .begin_while(format!("while at line {line}"), condition);
        }
        self.loops.push(Loop::While);
        let result = self.branch_body(body);
        self.loops.pop();
        result?;
        self.state().builder.end()
    }

    /// A `break` or `continue`. One every path through the innermost `for`
    /// reaches stops the unrolling there; one under a measured branch jumps in
    /// the graph.
    pub(in crate::circuit::openqasm) fn exec_loop_exit(
        &mut self,
        exit: Exit,
        line: usize,
    ) -> Result<()> {
        let word = if exit == Exit::Break {
            "break"
        } else {
            "continue"
        };
        let Some(&innermost) = self.loops.last() else {
            return Err(parse_error(line, format!("`{word}` outside a loop")));
        };
        if let Loop::For {
            region_depth,
            frames,
            graph,
        } = innermost
        {
            if region_depth == self.region_depth && frames == self.graph_depth() {
                self.exit = Some(exit);
                return Ok(());
            }
            if !graph {
                return Err(self.decided_by_measurement(word, line));
            }
        }
        self.require_streaming(&format!("`{word}`"), line)?;
        let builder = &mut self.state().builder;
        if exit == Exit::Break {
            builder.break_loop()
        } else {
            builder.continue_loop()
        }
    }

    /// `end`: the program stops at parse time when every path reaches it, and
    /// at a halting block of the graph when a measurement decides that.
    pub(in crate::circuit::openqasm) fn exec_end(&mut self, line: usize) -> Result<()> {
        if self.dynamic.is_none() {
            if self.region_depth > 0 {
                return Err(self.decided_by_measurement("end", line));
            }
            self.exit = Some(Exit::End);
            return Ok(());
        }
        self.require_streaming("`end`", line)?;
        if self.graph_depth() > 0 {
            // An `end` every path reaches, inside calls and unrolled passes no
            // path has left, stops the parse there as it does at the top level.
            if self.state().builder.on_every_path() {
                self.exit = Some(Exit::End);
            }
            self.state().builder.halt();
        } else if self.region_depth > 0 {
            return Err(self.decided_by_measurement("end", line));
        } else {
            self.exit = Some(Exit::End);
        }
        Ok(())
    }

    pub(in crate::circuit::openqasm) fn decided_by_measurement(
        &self,
        word: &str,
        line: usize,
    ) -> PrismError {
        let remedy = if self.dynamic.is_none() {
            "parse the program with `openqasm::parse_dynamic` to lower it into the graph"
        } else {
            "give the branch a condition over a runtime value to make it a branch"
        };
        unsupported(
            line,
            format!("`{word}` under a measurement-dependent branch; {remedy}"),
        )
    }

    /// An `if` under dynamic lowering: folded when it reads nothing measured, a
    /// guarded region when the instruction list can say its condition and its
    /// bodies open no block, and a branch in the graph otherwise.
    pub(in crate::circuit::openqasm) fn exec_if_dynamic(
        &mut self,
        stmt: &Stmt<'a>,
        conditional: &ast::Conditional<'a>,
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if let Ok(expr) = condition_expr(&conditional.condition)
            && expr
                .finds_call(&|name| self.def_defs.contains_key(name))
                .is_some()
        {
            let value = self.resolve_calls(&expr, line, out)?;
            let value = self.lower_expr(&value, line)?;
            if let ClassicalExpr::Const(value) = value {
                let body = if value.truthy() {
                    Some(&conditional.then_body)
                } else {
                    conditional.else_body.as_ref()
                };
                if let Some(body) = body {
                    out.extend(self.exec_box(body)?);
                }
                return Ok(());
            }
            return self.branch_on(value, conditional, line);
        }
        let decided = self.decided(&conditional.condition);
        let needs_graph = self
            .dynamic
            .as_ref()
            .is_some_and(|state| state.analysis.branches.contains(&key(stmt)));
        if decided == Decided::Static {
            let value = self.resolve_calls(&condition_expr(&conditional.condition)?, line, out)?;
            let taken = self.value_of(&value, line)? != 0.0;
            let body = if taken {
                Some(&conditional.then_body)
            } else {
                conditional.else_body.as_ref()
            };
            if let Some(body) = body {
                out.extend(self.exec_box(body)?);
            }
            return Ok(());
        }
        let guard = if decided == Decided::Bits && !needs_graph {
            self.condition_of(&conditional.condition, line).ok()
        } else {
            None
        };
        let Some(guard) = guard else {
            return self.branch_if(conditional, line);
        };
        let then_instrs = self.region(&conditional.then_body)?;
        let Some(else_body) = &conditional.else_body else {
            out.extend(guarded(guard, then_instrs));
            return Ok(());
        };
        if !crate::circuit::body_writes_condition_bits(&then_instrs, &guard) {
            let else_instrs = self.region(else_body)?;
            out.extend(guarded(guard.clone(), then_instrs));
            out.extend(guarded(guard.negate(), else_instrs));
            return Ok(());
        }
        // The guard pair would re-read bits the `then` body overwrites, and a
        // branch reads them once.
        self.require_streaming("an `else` whose `if` body measures its own condition", line)?;
        let condition = self.lower_condition(&conditional.condition, line)?;
        self.flush(std::mem::take(out));
        self.state().builder.begin_if(condition);
        self.flush(then_instrs);
        self.state().builder.begin_else()?;
        self.branch_body(else_body)?;
        self.state().builder.end()
    }

    pub(in crate::circuit::openqasm) fn branch_if(
        &mut self,
        conditional: &ast::Conditional<'a>,
        line: usize,
    ) -> Result<()> {
        let condition = self.lower_condition(&conditional.condition, line)?;
        self.branch_on(condition, conditional, line)
    }

    pub(in crate::circuit::openqasm) fn branch_on(
        &mut self,
        condition: ClassicalExpr,
        conditional: &ast::Conditional<'a>,
        line: usize,
    ) -> Result<()> {
        self.require_streaming("an `if` over a runtime value", line)?;
        self.state().builder.begin_if(condition);
        self.branch_body(&conditional.then_body)?;
        if let Some(else_body) = &conditional.else_body {
            self.state().builder.begin_else()?;
            self.branch_body(else_body)?;
        }
        self.state().builder.end()
    }

    /// Whether a `switch` lowers to branches in the graph rather than guards.
    pub(in crate::circuit::openqasm) fn switch_needs_graph(
        &self,
        stmt: &Stmt,
        target: &Expr,
    ) -> bool {
        let Some(state) = self.dynamic.as_ref() else {
            return false;
        };
        let runtime_var = |leaf: &Expr| {
            Ok(match leaf {
                Expr::Ident(name) => self.runtime_var(name),
                Expr::Element(element) => self.runtime_var(element.array),
                Expr::Runtime(var) => Some(*var),
                _ => None,
            }
            .map(ClassicalExpr::Var))
        };
        let lowered = self.lower_expr(target, 0);
        // A target known at parse time selects its arm the way a folded `if`
        // takes its body, whatever runtime work that arm holds.
        if matches!(lowered, Ok(ClassicalExpr::Const(_)))
            && target
                .finds_call(&|name| self.def_defs.contains_key(name))
                .is_none()
        {
            return false;
        }
        state.analysis.branches.contains(&key(stmt))
            || reads_leaf(target, &runtime_var).unwrap_or(true)
            || lowered.is_ok_and(|lowered| {
                !matches!(lowered, ClassicalExpr::Const(_))
                    && super::eval::register_value(&lowered).is_none()
            })
    }

    /// A `switch` as a chain of branches, one per arm, the `default` in the
    /// last `else`.
    pub(in crate::circuit::openqasm) fn exec_switch_branches(
        &mut self,
        target: &Expr<'a>,
        arms: &[ast::SwitchArm<'a>],
        line: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        self.require_streaming("a `switch` over a runtime value", line)?;
        self.flush(std::mem::take(out));
        let lowered = self.lower_expr(target, line)?;
        let value = match lowered {
            ClassicalExpr::Const(_) | ClassicalExpr::Var(_) => lowered,
            expr => {
                let builder = &mut self.state().builder;
                let var = builder.declare(
                    format!("switch target at line {line}"),
                    RuntimeType::Int { width: 64 },
                    ClassicalValue::Int(0),
                );
                builder.assign(var, expr);
                ClassicalExpr::Var(var)
            }
        };
        let mut seen: Vec<i64> = Vec::new();
        let mut default = None;
        let mut cases = Vec::new();
        for arm in arms {
            let Some(labels) = &arm.labels else {
                if default.replace(&arm.body).is_some() {
                    return Err(parse_error(
                        arm.line,
                        "`switch` has more than one `default` arm",
                    ));
                }
                continue;
            };
            let mut test: Option<ClassicalExpr> = None;
            for label in labels {
                let label = self.integer_of(label, arm.line)?;
                if seen.contains(&label) {
                    return Err(parse_error(
                        arm.line,
                        format!("`switch` case label {label} appears twice"),
                    ));
                }
                seen.push(label);
                let equal = ClassicalExpr::binary(
                    dynamic::BinaryOp::Eq,
                    value.clone(),
                    ClassicalExpr::from(label),
                );
                test = Some(match test {
                    None => equal,
                    Some(test) => ClassicalExpr::binary(dynamic::BinaryOp::Or, test, equal),
                });
            }
            cases.push((test.expect("a case names a label"), &arm.body));
        }
        for (test, body) in &cases {
            self.state().builder.begin_if(test.clone());
            self.branch_body(body)?;
            self.state().builder.begin_else()?;
        }
        if let Some(body) = default {
            self.branch_body(body)?;
        }
        for _ in &cases {
            self.state().builder.end()?;
        }
        Ok(())
    }
}
