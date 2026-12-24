//! Gate expansion, modifier lowering, and statement resolution for [`Parser`].

use num_complex::Complex64;

use crate::circuit::dynamic::ClassicalValue;
use crate::circuit::gate_library::{self, ig};
use crate::circuit::noise::{NoiseEvent, NoiseModel};
use crate::circuit::parameter::angle_mut;
use crate::circuit::synthesis;
use crate::circuit::{Circuit, Instruction, Parameters, SmallVec, pauli_rotation_gate};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, spectral};
use crate::pauli::{PauliAxis, PauliTerm};
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;

use super::*;

impl<'a> Parser<'a> {
    pub(super) fn new_with(input: &'a str, dialect: Dialect) -> Self {
        Self {
            dialect,
            input,
            qregs: Rc::default(),
            cregs: Rc::default(),
            gate_defs: Rc::default(),
            def_defs: Rc::default(),
            externs: Rc::default(),
            registry: None,
            total_qubits: 0,
            total_cbits: 0,
            gate_expansion_depth: 0,
            region_depth: 0,
            exec_depth: 0,
            param_vars: None,
            inputs: HashMap::new(),
            input_names: Vec::new(),
            tags: Rc::default(),
            symbolic: Vec::new(),
            supplied: Vec::new(),
            nested: false,
            results: Vec::new(),
            noise_specs: Vec::new(),
            pending_noise: None,
            verbatim_pending: false,
            physical: false,
            aliases: Rc::default(),
            params: HashMap::new(),
            classical: Rc::default(),
            durations: HashMap::new(),
            complex: HashMap::new(),
            arrays: HashMap::new(),
            declared: Vec::new(),
            def_result: None,
            loops: Vec::new(),
            exit: None,
            guard: None,
            dynamic: None,
            expansion_left: Rc::new(Cell::new(MAX_EXPANSION)),
            private_bits: None,
            in_outer_while: false,
            phase_qubit: 0,
            stretch_ids: Rc::default(),
        }
    }

    pub(super) fn parse(mut self) -> Result<(Circuit, Parameters)> {
        let (circuit, params, _, _) = self.parse_program()?;
        Ok((circuit, params))
    }

    pub(super) fn build_noise_model(&mut self, circuit: &Circuit) -> Result<Option<NoiseModel>> {
        if self.noise_specs.is_empty() {
            return Ok(None);
        }
        let mut model = NoiseModel::noiseless_for(circuit);
        for (index, spec) in std::mem::take(&mut self.noise_specs) {
            model.after_gate[index].push(NoiseEvent {
                channel: spec.channel,
                qubits: spec.qubits.into_iter().collect(),
            });
        }
        model.validate_for(circuit)?;
        Ok(Some(model))
    }

    pub(super) fn alias(&self, name: &str) -> Option<&Alias> {
        self.params.get(name).or_else(|| self.aliases.get(name))
    }

    /// Bind `name` to `value` as `ty` holds it.
    pub(super) fn bind_classical(
        &mut self,
        name: &'a str,
        ty: ClassicalType,
        value: ClassicalValue,
        constant: bool,
    ) {
        let value = ty.store(value);
        let decl = ClassicalDecl {
            ty,
            constant,
            value: constant.then_some(ConstValue::Number(value)),
        };
        if Rc::make_mut(&mut self.classical)
            .insert(name, decl)
            .is_none()
        {
            self.declared.push(name);
        }
        self.param_vars
            .get_or_insert_with(HashMap::new)
            .insert(name, value);
    }

    pub(super) fn reject_redeclaration(&self, name: &str, line_num: usize) -> Result<()> {
        let builtin = match name {
            "true" | "false" => true,
            "pi" | "\u{3c0}" | "tau" | "\u{3c4}" | "euler" | "\u{2107}" => !self.nested,
            _ => false,
        };
        if builtin {
            return Err(parse_error(
                line_num,
                format!("`{name}` is a built-in name and cannot be declared in the global scope"),
            ));
        }
        let clash = if self.classical.contains_key(name) {
            "a classical variable"
        } else if self.arrays.contains_key(name) {
            "an array"
        } else if self.alias(name).is_some() {
            "an alias"
        } else if self.qregs.contains_key(name) || self.cregs.contains_key(name) {
            "a register"
        } else if self.inputs.contains_key(name) {
            "an input"
        } else {
            return Ok(());
        };
        Err(parse_error(
            line_num,
            format!("`{name}` is already {clash}"),
        ))
    }

    /// A physical qubit is an absolute index and a declared one is an offset
    /// into a register, so a program using both has two meanings for `0`.
    pub(super) fn reject_mixed_addressing(&self, line_num: usize) -> Result<()> {
        if self.physical {
            return Err(unsupported(
                line_num,
                "a qubit register beside physical qubits (`$0`), which address the same hardware two ways",
            ));
        }
        Ok(())
    }

    pub(super) fn build_measurements(
        qubits: SmallVec<[usize; 4]>,
        cbits: SmallVec<[usize; 4]>,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        if qubits.len() != cbits.len() {
            return Err(parse_error(
                line_num,
                format!(
                    "register size mismatch in measure: {} qubits vs {} classical bits",
                    qubits.len(),
                    cbits.len()
                ),
            ));
        }
        Ok(qubits
            .into_iter()
            .zip(cbits)
            .map(|(qubit, classical_bit)| Instruction::Measure {
                qubit,
                classical_bit,
            })
            .collect())
    }

    pub(super) fn angle_is_valid(&self, angle: f64) -> bool {
        match tag_id(angle) {
            Some(id) => {
                let tags = self.tags.borrow();
                let form = &tags[id];
                form.offset.is_finite() && form.terms.iter().all(|&(_, scale)| scale.is_finite())
            }
            None => angle.is_finite(),
        }
    }

    /// `gphase(theta)` multiplies the state by `e^(i theta)`.
    ///
    /// A global phase is observable through a `state_vector` result and under a
    /// control, where `ctrl(e^(i theta) I)` is a phase gate on the control, so
    /// it is carried rather than dropped. With controls it becomes exactly that
    /// phase; without, an identity scaled by the phase on `phase_qubit`, which
    /// is the same operator wherever it is placed.
    pub(super) fn resolve_global_phase(
        &self,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &[usize],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        gate_library::expect_param_count("gphase", params, 1, line_num)?;
        let controls: Vec<bool> = modifiers.iter().filter_map(Modifier::control).collect();
        if qubits.len() != controls.len() {
            return Err(PrismError::GateArity {
                gate: "gphase".to_string(),
                expected: controls.len(),
                got: qubits.len(),
            });
        }
        let mut angle = params[0];
        if !self.angle_is_valid(angle) {
            return Err(parse_error(line_num, "global phase angle is not finite"));
        }
        for modifier in modifiers.iter().rev() {
            match modifier {
                Modifier::Inv if tag_id(angle).is_some() => angle = self.mix(&[(-1.0, angle)], 0.0),
                Modifier::Pow(k) if tag_id(angle).is_some() => {
                    if !k.is_finite() {
                        return Err(parse_error(
                            line_num,
                            format!("pow({k}) exponent is not finite"),
                        ));
                    }
                    angle = self.mix(&[(*k, angle)], 0.0);
                }
                Modifier::Inv => angle = -angle,
                Modifier::Pow(k) => {
                    if !k.is_finite() {
                        return Err(parse_error(
                            line_num,
                            format!("pow({k}) exponent is not finite"),
                        ));
                    }
                    if k.fract() != 0.0 {
                        angle = crate::gates::principal_angle(angle) * k;
                    } else {
                        angle *= k;
                    }
                }
                Modifier::Ctrl { .. } => {}
            }
            if !self.angle_is_valid(angle) {
                return Err(parse_error(
                    line_num,
                    "global phase angle overflowed or became non-finite",
                ));
            }
        }
        if tag_id(angle).is_some() {
            return self.tagged_global_phase(angle, qubits, &controls, line_num);
        }

        if controls.is_empty() {
            if self.total_qubits == 0 {
                return Err(parse_error(
                    line_num,
                    "`gphase` needs a qubit to carry the phase, and none is declared",
                ));
            }
            return Ok(vec![global_phase_gate(angle, self.phase_qubit)]);
        }

        let negated: Vec<usize> = qubits
            .iter()
            .zip(&controls)
            .filter(|&(_, &negated)| negated)
            .map(|(&qubit, _)| qubit)
            .collect();
        let mut out: Vec<Instruction> = negated.iter().map(|&q| ig(Gate::X, &[q])).collect();
        let phase = Gate::P(angle);
        out.push(match qubits.split_last() {
            Some((&last, [])) => ig(phase, &[last]),
            Some((_, rest)) => ig(Gate::mcu(phase.matrix_2x2(), rest.len() as u8), qubits),
            None => unreachable!("the control-free case returned above"),
        });
        out.extend(negated.iter().map(|&q| ig(Gate::X, &[q])));
        Ok(out)
    }

    /// Build the instruction an `r<letters>` application names, checking the
    /// arity and distinctness `pauli_rotation_gate` would otherwise panic on.
    pub(super) fn resolve_pauli_rotation(
        gate_name: &str,
        axes: &[PauliAxis],
        params: &[f64],
        qubits: &SmallVec<[usize; 4]>,
        line_num: usize,
    ) -> Result<Instruction> {
        gate_library::expect_param_count(gate_name, params, 1, line_num)?;
        if qubits.len() != axes.len() {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected: axes.len(),
                got: qubits.len(),
            });
        }
        let mut seen: SmallVec<[usize; 4]> = qubits.clone();
        seen.sort_unstable();
        if let Some(pair) = seen.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(parse_error(
                line_num,
                format!("Pauli rotation `{gate_name}` names qubit {} twice", pair[0]),
            ));
        }
        let factors: Vec<PauliTerm> = qubits
            .iter()
            .zip(axes)
            .map(|(&qubit, &axis)| PauliTerm::new(qubit, axis))
            .collect();
        let (gate, targets) = pauli_rotation_gate(params[0], &factors);
        Ok(Instruction::Gate { gate, targets })
    }

    /// `gphase` over an `input`, as phase gates that carry the angle:
    /// `X P(theta) X P(theta)` is `e^(i theta) I`, and under one control the
    /// phase is `P(theta)` on that control.
    pub(super) fn tagged_global_phase(
        &self,
        angle: f64,
        qubits: &[usize],
        controls: &[bool],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let mut out = Vec::new();
        match (qubits, controls) {
            ([], []) => {
                if self.total_qubits == 0 {
                    return Err(parse_error(
                        line_num,
                        "`gphase` needs a qubit to carry the phase, and none is declared",
                    ));
                }
                let qubit = [self.phase_qubit];
                for _ in 0..2 {
                    self.rotation(Gate::P, angle, &qubit, &mut out);
                    out.push(ig(Gate::X, &qubit));
                }
            }
            (&[qubit], &[negated]) => {
                self.rotation(Gate::P, angle, &[qubit], &mut out);
                out = Self::conjugate_negations(out, &[qubit], &[negated]);
            }
            _ => {
                return Err(unsupported(
                    line_num,
                    "`gphase` reading an `input` under more than one control",
                ));
            }
        }
        Ok(out)
    }

    /// Push `gate(angle)`, once per slot a tagged angle reads. A constant
    /// angle of zero pushes nothing.
    pub(super) fn rotation(
        &self,
        gate: fn(f64) -> Gate,
        angle: f64,
        targets: &[usize],
        out: &mut Vec<Instruction>,
    ) {
        if angle == 0.0 {
            return;
        }
        out.extend(
            self.slot_angles(angle)
                .into_iter()
                .map(|part| ig(gate(part), targets)),
        );
    }

    /// Lower a call reading an `input` to gates that each carry one angle, or
    /// `Ok(None)` for a name with no such lowering. Each sequence equals the
    /// gate it stands for exactly, global phase included.
    pub(super) fn lower_tagged(
        &self,
        gate_name: &str,
        params: &[f64],
        qubits: &[usize],
        line_num: usize,
    ) -> Result<Option<Vec<Instruction>>> {
        let (expected_params, expected_qubits) = match gate_name {
            "u1" => (1, 1),
            "u2" | "r" | "prx" => (2, 1),
            "u3" | "u" | "U" => (3, 1),
            "cp" | "cphase" | "cphaseshift" | "cu1" | "crz" | "crx" | "cry" => (1, 2),
            "cu3" => (3, 2),
            "cu" => (4, 2),
            _ => return Ok(None),
        };
        gate_library::expect_param_count(gate_name, params, expected_params, line_num)?;
        gate_library::check_arity(gate_name, qubits, expected_qubits)?;
        let mut out = Vec::new();
        let mut emitter = TaggedEmitter {
            eval: self,
            out: &mut out,
        };
        let handled = emitter.emit_decomposed(gate_name, params, qubits);
        debug_assert!(handled);
        Ok(Some(out))
    }

    /// One control on a rotation reading an `input` is the controlled gate of
    /// that rotation, which lowers to gates carrying the angle. Any other
    /// modifier would act on the stand-in for the angle and is declined.
    pub(super) fn resolve_controlled_tagged(
        &self,
        gate_name: &str,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &[usize],
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        let library_name = self.dialect.library_name(gate_name);
        let controlled = match library_name {
            "rx" => Some("crx"),
            "ry" => Some("cry"),
            "rz" => Some("crz"),
            "p" | "phase" | "phaseshift" | "u1" => Some("cp"),
            "u3" | "u" | "U" => Some("cu"),
            _ => None,
        };
        let (Some(controlled), &[Modifier::Ctrl { negated }], false) = (
            controlled,
            modifiers,
            self.gate_defs.contains_key(gate_name),
        ) else {
            return Err(unsupported(
                line_num,
                format!("modifier on `{gate_name}` reading an `input`"),
            ));
        };
        let mut angles: SmallVec<[f64; 4]> = SmallVec::from_slice(params);
        if controlled == "cu" {
            gate_library::expect_param_count(gate_name, params, 3, line_num)?;
            // `U` is `u3` times `e^(i theta/2)`.
            angles.push(match library_name {
                "U" => self.mix(&[(0.5, params[0])], 0.0),
                _ => 0.0,
            });
        } else {
            gate_library::expect_param_count(gate_name, params, 1, line_num)?;
        }
        if qubits.len() != 2 {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected: 2,
                got: qubits.len(),
            });
        }
        if qubits[0] == qubits[1] {
            return Err(parse_error(
                line_num,
                format!("qubit {} is both a control and a target", qubits[0]),
            ));
        }
        let body = self
            .lower_tagged(controlled, &angles, qubits, line_num)?
            .expect("a controlled rotation has a lowering");
        out.extend(Self::conjugate_negations(body, &qubits[..1], &[negated]));
        Ok(())
    }

    /// Resolve a call whose one tagged angle has to land unchanged on a single
    /// bindable gate, then put the tag on that gate, once per slot it reads.
    ///
    /// The call resolves with [`PROBE`] in place of the tag, so a gate that
    /// derives its stored angle from the argument reads back something else.
    pub(super) fn resolve_tagged(
        &self,
        gate_name: &str,
        params: &[f64],
        qubits: &SmallVec<[usize; 4]>,
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        let mut tagged = (0..params.len()).filter(|&at| tag_id(params[at]).is_some());
        let at = tagged.next().expect("the caller saw a tag");
        if tagged.next().is_some() {
            return Err(unsupported(
                line_num,
                format!("two `input` parameters on `{gate_name}`, which has no gate to carry each"),
            ));
        }
        let mut probed = params.to_vec();
        probed[at] = PROBE;
        let start = out.len();
        self.resolve_gate_body(gate_name, &probed, &[], qubits, false, line_num, out)?;
        let bindable = out.len() == start + 1
            && gate_angle(&out[start]).is_some_and(|angle| angle.to_bits() == PROBE.to_bits());
        if !bindable {
            return Err(unsupported(
                line_num,
                format!("`input` on `{gate_name}`, which carries no rotation angle to bind"),
            ));
        }
        let gate = out.pop().expect("one instruction was resolved");
        for angle in self.slot_angles(params[at]) {
            let mut part = gate.clone();
            *angle_mut(&mut part) = angle;
            out.push(part);
        }
        Ok(())
    }

    /// Build what one gate call names, splitting off the control qubits a
    /// `ctrl` or `negctrl` chain consumes.
    ///
    /// The arity a controlled call spells includes those qubits, so the body is
    /// resolved on what is left and the controls are added to whatever it
    /// expanded to. `inv` and `pow` commute with a control, so they apply to
    /// the body first and the result is the same either way.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_gate_application_once(
        &self,
        gate_name: &str,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &SmallVec<[usize; 4]>,
        has_input: bool,
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if has_input && !modifiers.is_empty() {
            return self
                .resolve_controlled_tagged(gate_name, params, modifiers, qubits, line_num, out);
        }
        let polarity: Vec<bool> = modifiers.iter().filter_map(Modifier::control).collect();
        if polarity.is_empty() {
            return self.resolve_gate_body(
                gate_name, params, modifiers, qubits, has_input, line_num, out,
            );
        }
        if qubits.len() <= polarity.len() {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected: polarity.len() + 1,
                got: qubits.len(),
            });
        }
        let (controls, rest) = qubits.split_at(polarity.len());
        let unitary: Vec<Modifier> = modifiers
            .iter()
            .filter(|m| m.control().is_none())
            .copied()
            .collect();
        let mut body = Vec::new();
        self.resolve_gate_body(
            gate_name,
            params,
            &unitary,
            &rest.iter().copied().collect(),
            has_input,
            line_num,
            &mut body,
        )?;
        let controlled = Self::control_expansion(body, controls, line_num)?;
        out.extend(Self::conjugate_negations(controlled, controls, &polarity));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn resolve_gate_body(
        &self,
        gate_name: &str,
        params: &[f64],
        modifiers: &[Modifier],
        qubits: &SmallVec<[usize; 4]>,
        has_input: bool,
        line_num: usize,
        out: &mut Vec<Instruction>,
    ) -> Result<()> {
        if let Some(instrs) = self.expand_user_gate(gate_name, params, qubits, line_num)? {
            out.extend(Self::modify_expansion(
                instrs, modifiers, gate_name, line_num,
            )?);
            return Ok(());
        }
        let gate_name = self.dialect.library_name(gate_name);

        if let Some(instrs) =
            gate_library::resolve_decomposed_gate(gate_name, params, qubits, line_num)?
        {
            // A library lowering folds the angle into its own arithmetic, so
            // binding a slot afterwards would write the raw value over a derived
            // one. Only a lowering that keeps each angle on a gate binds.
            if has_input {
                let lowered = self
                    .lower_tagged(gate_name, params, qubits, line_num)?
                    .ok_or_else(|| {
                        unsupported(
                            line_num,
                            format!("`input` on `{gate_name}`, which lowers to a gate sequence"),
                        )
                    })?;
                out.extend(lowered);
                return Ok(());
            }
            out.extend(Self::modify_expansion(
                instrs, modifiers, gate_name, line_num,
            )?);
            return Ok(());
        }
        if has_input {
            if let Some(lowered) = self.lower_tagged(gate_name, params, qubits, line_num)? {
                out.extend(lowered);
                return Ok(());
            }
            return self.resolve_tagged(gate_name, params, qubits, line_num, out);
        }

        if let Some(axes) = pauli_rotation_axes(bare_pauli_rotation(gate_name).unwrap_or(gate_name))
        {
            let instr = Self::resolve_pauli_rotation(gate_name, &axes, params, qubits, line_num)?;
            out.extend(Self::modify_expansion(
                vec![instr],
                modifiers,
                gate_name,
                line_num,
            )?);
            return Ok(());
        }

        let mut gate = gate_library::resolve_gate(gate_name, params, self.dialect, line_num)?;
        let expected = gate.num_qubits();
        if qubits.len() != expected {
            return Err(PrismError::GateArity {
                gate: gate_name.to_string(),
                expected,
                got: qubits.len(),
            });
        }
        // A matrix power needs a matrix, which only the single-qubit gates
        // carry. Wider gates take a whole-number power as repetition.
        let foldable = expected == 1 || modifiers.iter().all(|m| !matches!(m, Modifier::Pow(_)));
        if !foldable {
            let single = vec![Instruction::Gate {
                gate,
                targets: qubits.clone(),
            }];
            out.extend(Self::modify_expansion(
                single, modifiers, gate_name, line_num,
            )?);
            return Ok(());
        }
        for modifier in modifiers.iter().rev() {
            gate = Self::apply_modifier(gate, modifier);
        }
        out.push(Instruction::Gate {
            gate,
            targets: qubits.clone(),
        });
        Ok(())
    }

    /// Broadcast length of the resolved qubit arguments. Multi-element arguments
    /// must agree in length; single-element ones broadcast.
    pub(super) fn broadcast_length(
        &self,
        resolved: &[SmallVec<[usize; 4]>],
        gate_name: &str,
        line_num: usize,
    ) -> Result<usize> {
        let mut broadcast_len = 1usize;
        for arg in resolved {
            if arg.len() > 1 {
                if broadcast_len == 1 {
                    broadcast_len = arg.len();
                } else if arg.len() != broadcast_len {
                    return Err(parse_error(
                        line_num,
                        format!(
                            "register size mismatch in `{gate_name}`: \
                             expected {broadcast_len} qubits but got {}",
                            arg.len()
                        ),
                    ));
                }
            }
        }
        Ok(broadcast_len)
    }

    /// Refuse one gate application that names a qubit twice, which no kernel
    /// can apply. The first `controls` qubits are those a modifier consumes.
    pub(super) fn check_distinct_qubits(
        gate_name: &str,
        qubits: &[usize],
        controls: usize,
        line_num: usize,
    ) -> Result<()> {
        for (at, &qubit) in qubits.iter().enumerate() {
            let Some(offset) = qubits[at + 1..].iter().position(|&other| other == qubit) else {
                continue;
            };
            let message = if at < controls && at + 1 + offset >= controls {
                format!("qubit {qubit} is both a control and a target of `{gate_name}`")
            } else {
                format!("`{gate_name}` names qubit {qubit} more than once")
            };
            return Err(parse_error(line_num, message));
        }
        Ok(())
    }

    /// Accept the OpenQASM versions this parser implements, and name the one it
    /// was handed otherwise.
    ///
    /// A 2.0 program is read as the compatible subset. Anything past 3 is
    /// rejected rather than read as 3 and silently misparsed where the
    /// languages differ.
    pub(super) fn check_version_number(version: &str, line_num: usize) -> Result<()> {
        let major = version
            .split_once('.')
            .map_or(version, |(major, _)| major)
            .trim();
        match major.parse::<u32>() {
            Ok(2) | Ok(3) => Ok(()),
            Ok(_) => Err(unsupported(
                line_num,
                format!("OPENQASM {version}, where this parser reads 2 and 3"),
            )),
            Err(_) => Err(parse_error(
                line_num,
                format!("`{version}` is not an OpenQASM version"),
            )),
        }
    }

    pub(super) fn ctrl_on_expansion_error(name: &str, line_num: usize) -> PrismError {
        unsupported(
            line_num,
            format!(
                "ctrl @ `{name}`, a subroutine rather than a gate, so it has no controlled form"
            ),
        )
    }

    /// Repeat an expansion `k` times, inverting it first for a negative `k`.
    ///
    /// A whole-number exponent is repetition whatever the gate's width, which
    /// is why a multi-qubit `pow` needs no matrix power.
    pub(super) fn repeat_expansion(
        instrs: Vec<Instruction>,
        k: f64,
        name: &str,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        if instrs.is_empty() {
            return Ok(Vec::new());
        }
        if k.fract() != 0.0 {
            if let [Instruction::Gate { gate, targets }] = instrs.as_slice()
                && let Some((powered, gphase)) = gate.power_real_direct(k)
            {
                let mut out: Vec<Instruction> =
                    powered.into_iter().map(|g| ig(g, targets)).collect();
                if (Complex64::from_polar(1.0, gphase) - Complex64::new(1.0, 0.0)).norm() > 1e-12 {
                    out.push(global_phase_gate(gphase, targets[0]));
                }
                return Ok(out);
            }
            // A fraction is a matrix power rather than a repetition, so the
            // whole expansion is composed into one matrix first, whether it
            // is a single gate or a lowering of several.
            let Some((span, matrix)) = synthesis::expansion_matrix(&instrs) else {
                return Err(unsupported(
                    line_num,
                    format!(
                        "pow({k}) @ `{name}`, whose lowering spans more than {} qubits or \
                         carries an instruction with no matrix",
                        synthesis::MAX_COMPOSED_QUBITS
                    ),
                ));
            };
            let dim = 1usize << span.len();
            let powered = spectral::unitary_power(&synthesis::transpose(&matrix, dim), dim, k);
            return Ok(synthesis::dense_unitary(
                &synthesis::transpose(&powered, dim),
                &span,
            ));
        }
        let base = if k < 0.0 {
            Self::invert_expansion(instrs, name, line_num)?
        } else {
            instrs
        };
        let repeats = k.abs() as usize;
        if base.len().saturating_mul(repeats) > MAX_EXPANSION {
            return Err(Self::expansion_exhausted(line_num));
        }
        let mut powered = Vec::with_capacity(base.len() * repeats);
        for _ in 0..repeats {
            powered.extend(base.iter().cloned());
        }
        Ok(powered)
    }

    /// Add `controls` to every instruction of an expansion.
    ///
    /// `ctrl(U1 U2 ... Un) = ctrl(U1) ctrl(U2) ... ctrl(Un)`, so a gate with no
    /// controlled form of its own still has one wherever its lowering does.
    pub(super) fn control_expansion(
        instrs: Vec<Instruction>,
        controls: &[usize],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let mut out = Vec::with_capacity(instrs.len());
        for instr in instrs {
            let shared = match &instr {
                Instruction::Gate { targets, .. } => targets
                    .iter()
                    .find(|target| controls.contains(target))
                    .copied(),
                _ => None,
            };
            if let Some(shared) = shared {
                return Err(parse_error(
                    line_num,
                    format!("qubit {shared} is both a control and a target"),
                ));
            }
            out.extend(Self::control_instruction(instr, controls, line_num)?);
        }
        Ok(out)
    }

    /// One instruction under `controls`, as one or more instructions.
    pub(super) fn control_instruction(
        instr: Instruction,
        controls: &[usize],
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let Instruction::Gate { gate, targets } = instr else {
            return Err(unsupported(
                line_num,
                "ctrl @ a body that measures, resets, or branches",
            ));
        };
        let extra = controls.len();
        let prefixed = |rest: &[usize]| -> SmallVec<[usize; 4]> {
            controls
                .iter()
                .copied()
                .chain(rest.iter().copied())
                .collect()
        };
        let widen = |num_controls: usize| -> Result<u8> {
            num_controls
                .checked_add(extra)
                .and_then(|total| u8::try_from(total).ok())
                .ok_or_else(|| {
                    unsupported(line_num, format!("ctrl @ chain past {} controls", u8::MAX))
                })
        };
        let controlled = match &gate {
            g if g.num_qubits() == 1 => {
                let mat = gate.matrix_2x2();
                // `ctrl(e^(i theta) I)` acts on the controls alone, as a phase
                // on the last of them under the rest; a bare `gphase` in a gate
                // body lowers to exactly that identity.
                if mat[0][1] == Complex64::ZERO
                    && mat[1][0] == Complex64::ZERO
                    && mat[0][0] == mat[1][1]
                {
                    let (&last, rest) = controls.split_last().expect("a control is present");
                    let phase = Gate::P(mat[0][0].arg());
                    return Ok(vec![match rest {
                        [] => ig(phase, &[last]),
                        _ => ig(Gate::mcu(phase.matrix_2x2(), rest.len() as u8), controls),
                    }]);
                }
                vec![ig(
                    Self::controlled_unitary(mat, widen(0)?),
                    &prefixed(&targets),
                )]
            }
            Gate::Cx => vec![ig(
                Self::controlled_unitary(Gate::X.matrix_2x2(), widen(1)?),
                &prefixed(&targets),
            )],
            Gate::Cz => vec![ig(
                Self::controlled_unitary(Gate::Z.matrix_2x2(), widen(1)?),
                &prefixed(&targets),
            )],
            Gate::Cu(mat) => vec![ig(
                Self::controlled_unitary(**mat, widen(1)?),
                &prefixed(&targets),
            )],
            Gate::Mcu(data) => vec![ig(
                Self::controlled_unitary(data.mat, widen(data.num_controls as usize)?),
                &prefixed(&targets),
            )],
            // Fredkin: conjugating by a CNOT turns the swap into one extra
            // control on a Toffoli rather than three controlled CNOTs.
            Gate::Swap => {
                let (a, b) = (targets[0], targets[1]);
                vec![
                    ig(Gate::Cx, &[b, a]),
                    ig(
                        Self::controlled_unitary(Gate::X.matrix_2x2(), widen(1)?),
                        &prefixed(&[a, b]),
                    ),
                    ig(Gate::Cx, &[b, a]),
                ]
            }
            // `Rzz` is `Rz` conjugated by a CNOT pair, and the conjugation
            // needs no control of its own: with the control low the pair
            // cancels.
            Gate::Rzz(theta) => {
                let (a, b) = (targets[0], targets[1]);
                vec![
                    ig(Gate::Cx, &[a, b]),
                    ig(
                        Self::controlled_unitary(Gate::Rz(*theta).matrix_2x2(), widen(0)?),
                        &prefixed(&[b]),
                    ),
                    ig(Gate::Cx, &[a, b]),
                ]
            }
            // Everything else two-qubit is carried as a matrix, and a
            // controlled one has no gate variant wide enough to hold it.
            // `ctrl(V D V*) = V ctrl(D) V*` reaches it through the variants
            // that do exist, at a cost independent of the control count.
            other if other.num_qubits() == 2 => {
                let mat = other.matrix_4x4();
                let flat: Vec<Complex64> = mat.iter().flat_map(|row| row.iter().copied()).collect();
                synthesis::controlled_dense(&flat, controls, &targets)
            }
            // A wider Pauli rotation has no matrix accessor, but its CNOT
            // ladder is an expansion like any other, so the same rule applies
            // one level down.
            Gate::PauliRot(data) => {
                let mut ladder = Vec::new();
                crate::circuit::pauli_rotation_lowering(
                    data.theta(),
                    &targets,
                    data.axes(),
                    |gate, wires| ladder.push(ig(gate, wires)),
                );
                Self::control_expansion(ladder, controls, line_num)?
            }
            other => {
                return Err(unsupported(
                    line_num,
                    format!(
                        "ctrl @ {}, which has no controlled form and no lowering to control",
                        other.name()
                    ),
                ));
            }
        };
        Ok(controlled)
    }

    /// A unitary under `num_controls` controls, taking the named two-qubit
    /// variant where one exists.
    pub(super) fn controlled_unitary(
        mat: [[num_complex::Complex64; 2]; 2],
        num_controls: u8,
    ) -> Gate {
        if num_controls == 1 {
            Self::resolve_controlled(mat)
        } else {
            Gate::mcu(mat, num_controls)
        }
    }

    /// Wrap `instrs` in `X` on each negated control, which is what turns a
    /// `ctrl` into a `negctrl`: the gate fires on `|0>` instead of `|1>`.
    pub(super) fn conjugate_negations(
        instrs: Vec<Instruction>,
        controls: &[usize],
        polarity: &[bool],
    ) -> Vec<Instruction> {
        let negated: Vec<usize> = polarity
            .iter()
            .zip(controls)
            .filter(|(negated, _)| **negated)
            .map(|(_, &qubit)| qubit)
            .collect();
        if negated.is_empty() {
            return instrs;
        }
        let flips = || negated.iter().map(|&qubit| ig(Gate::X, &[qubit]));
        flips().chain(instrs).chain(flips()).collect()
    }

    /// Apply modifiers to the instruction sequence a `gate` or `def` body
    /// expanded to, innermost modifier first.
    pub(super) fn modify_expansion(
        instrs: Vec<Instruction>,
        modifiers: &[Modifier],
        name: &str,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        let mut instrs = instrs;
        for modifier in modifiers.iter().rev() {
            instrs = match modifier {
                Modifier::Inv => Self::invert_expansion(instrs, name, line_num)?,
                Modifier::Pow(k) => Self::repeat_expansion(instrs, *k, name, line_num)?,
                Modifier::Ctrl { .. } => return Err(Self::ctrl_on_expansion_error(name, line_num)),
            };
        }
        Ok(instrs)
    }

    pub(super) fn invert_expansion(
        instrs: Vec<Instruction>,
        name: &str,
        line_num: usize,
    ) -> Result<Vec<Instruction>> {
        instrs
            .into_iter()
            .rev()
            .map(|instr| match instr {
                Instruction::Gate { gate, targets } => Ok(Instruction::Gate {
                    gate: gate.inverse(),
                    targets,
                }),
                _ => Err(unsupported(
                    line_num,
                    format!("inv @ `{name}`, whose body is not a gate sequence"),
                )),
            })
            .collect()
    }

    pub(super) fn apply_modifier(gate: Gate, modifier: &Modifier) -> Gate {
        match modifier {
            Modifier::Inv => gate.inverse(),
            Modifier::Pow(k) => gate.matrix_power_real(*k),
            Modifier::Ctrl { .. } => unreachable!("controls are applied to the expansion"),
        }
    }

    pub(super) fn resolve_controlled(mat: [[num_complex::Complex64; 2]; 2]) -> Gate {
        use num_complex::Complex64;
        let zero = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        let eps = 1e-12;

        // CX: mat = X = [[0,1],[1,0]]
        if (mat[0][0] - zero).norm() < eps
            && (mat[0][1] - one).norm() < eps
            && (mat[1][0] - one).norm() < eps
            && (mat[1][1] - zero).norm() < eps
        {
            return Gate::Cx;
        }
        // CZ: mat = Z = [[1,0],[0,-1]]
        if (mat[0][0] - one).norm() < eps
            && (mat[0][1] - zero).norm() < eps
            && (mat[1][0] - zero).norm() < eps
            && (mat[1][1] + one).norm() < eps
        {
            return Gate::Cz;
        }
        Gate::cu(mat)
    }
}
