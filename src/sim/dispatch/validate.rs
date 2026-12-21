//! Explicit backend parameter and circuit compatibility validation.

use super::*;

/// Validate parameter fields carried directly by `kind`.
pub(in crate::sim) fn validate_kind_parameters(kind: &BackendKind) -> Result<()> {
    match kind {
        BackendKind::TensorNetworkBounded { tolerance }
            if !(tolerance.is_finite() && *tolerance > 0.0) =>
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "tensor-network tolerance must be a finite fraction above zero, got {tolerance}; \
                     TensorNetwork is the exact contraction"
                ),
            });
        }
        BackendKind::TensorNetworkTci {
            max_bond_dim: 0, ..
        } => {
            return Err(PrismError::InvalidParameter {
                message: "TN-TCI max_bond_dim must be at least 1, got 0".into(),
            });
        }
        BackendKind::TensorNetworkTci { tolerance, .. }
            if !(tolerance.is_finite() && *tolerance > 0.0 && *tolerance < 1.0) =>
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "TN-TCI tolerance must be a finite fraction in (0, 1), got {tolerance}"
                ),
            });
        }
        BackendKind::Mps { max_bond_dim: 0 } => {
            return Err(PrismError::InvalidParameter {
                message: "MPS max_bond_dim must be at least 1, got 0".into(),
            });
        }
        BackendKind::Mpo { max_bond_dim: 0 } => {
            return Err(PrismError::InvalidParameter {
                message: "MPO max_bond_dim must be at least 1, got 0".into(),
            });
        }
        BackendKind::TensorNetworkBp { max_bond_dim: 0 } => {
            return Err(PrismError::InvalidParameter {
                message: "TN-BP max_bond_dim must be at least 1, got 0".into(),
            });
        }
        BackendKind::Camps { max_bond_dim: 0 } => {
            return Err(PrismError::InvalidParameter {
                message: "CAMPS max_bond_dim must be at least 1, got 0".into(),
            });
        }
        BackendKind::FermionicGaussian { max_rank: 0 } => {
            return Err(PrismError::InvalidParameter {
                message: "FermionicGaussian max_rank must be at least 1, got 0".into(),
            });
        }
        BackendKind::DeterministicPauli { truncation } => {
            truncation.validate()?;
        }
        _ => {}
    }
    Ok(())
}

fn check_local_gate_arity(gate: &Gate, targets: &[usize], backend: &str) -> Result<()> {
    if let Gate::Unitary(data) = gate
        && data.num_qubits() > 2
    {
        return Err(PrismError::BackendUnsupported {
            backend: backend.into(),
            operation: format!("{}-qubit dense unitary gate", data.num_qubits()),
        });
    }
    if matches!(gate, Gate::Mcu(_)) && targets.len() > 3 {
        return Err(PrismError::BackendUnsupported {
            backend: backend.into(),
            operation: format!("{}-qubit multi-controlled gate", targets.len()),
        });
    }
    Ok(())
}

/// Reject instructions that `MpoBackend` cannot execute so `plan()` and
/// execution agree before contracting any site tensors.
pub(in crate::sim) fn validate_mpo_circuit(circuit: &Circuit) -> Result<()> {
    for inst in &circuit.instructions {
        match inst {
            Instruction::Conditional {
                gate: Gate::PauliRot(_) | Gate::MultiPauliRot(_) | Gate::QftBlock { .. },
                ..
            }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "Mpo".into(),
                    reason: "guarded dynamic regions are not supported on the MPO mixture".into(),
                });
            }
            Instruction::Gate { gate, targets }
            | Instruction::Conditional { gate, targets, .. } => {
                check_local_gate_arity(gate, targets, "mpo")?;
            }
            _ => {}
        }
    }
    Ok(())
}

/// Reject instructions that `TensorNetworkBpBackend` cannot execute so `plan()` and
/// execution agree before evolving tensors.
pub(in crate::sim) fn validate_tn_bp_circuit(circuit: &Circuit) -> Result<()> {
    for inst in &circuit.instructions {
        if let Instruction::Gate { gate, targets }
        | Instruction::Conditional { gate, targets, .. } = inst
        {
            check_local_gate_arity(gate, targets, "tn_bp")?;
        }
    }
    Ok(())
}

/// Reject instructions unsupported by mixed-state `TensorNetworkBp` evolution.
pub(in crate::sim) fn validate_tn_bp_noisy_circuit(circuit: &Circuit) -> Result<()> {
    for inst in &circuit.instructions {
        match inst {
            Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "TensorNetworkBp".into(),
                    reason: "guarded dynamic regions are not supported on mixed-state \
                             TensorNetworkBp"
                        .into(),
                });
            }
            Instruction::Gate { gate, targets }
            | Instruction::Conditional { gate, targets, .. } => {
                check_local_gate_arity(gate, targets, "tn_bp")?;
            }
            _ => {}
        }
    }
    Ok(())
}

fn validate_instructions_parameters(instructions: &[Instruction]) -> Result<()> {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
                gate.validate_parameters()?;
            }
            Instruction::Region(region) => {
                validate_instructions_parameters(region.body())?;
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. }
            | Instruction::Save { .. } => {}
        }
    }
    Ok(())
}

pub(in crate::sim) fn validate_circuit_gates(circuit: &Circuit) -> Result<()> {
    validate_instructions_parameters(&circuit.instructions)
}

/// Reject a circuit the explicitly selected `kind` cannot run; an `Auto` kind passes.
pub(in crate::sim) fn validate_explicit_backend(
    kind: &BackendKind,
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Result<()> {
    validate_circuit_gates(circuit)?;
    if kind.is_auto() {
        return Ok(());
    }
    validate_kind_parameters(kind)?;
    if kind.is_stabilizer_family() && !circuit.is_clifford_only() {
        return Err(PrismError::IncompatibleBackend {
            backend: "stabilizer".into(),
            reason: "circuit contains non-Clifford gates".into(),
        });
    }
    match kind {
        BackendKind::ProductState if circuit.has_entangling_gates() => {
            return Err(PrismError::IncompatibleBackend {
                backend: "productstate".into(),
                reason: "circuit contains entangling gates".into(),
            });
        }
        BackendKind::StabilizerRank if !circuit.has_t_gates() => {
            return Err(PrismError::IncompatibleBackend {
                backend: "stabilizer_rank".into(),
                reason: "circuit has no T gates; use Stabilizer instead".into(),
            });
        }
        BackendKind::DensityMatrix => {
            check_state_allocation(
                "density_matrix",
                circuit.num_qubits,
                limits.density_matrix_qubits,
                LimitKnob::DensityMatrixQubits,
            )?;
        }
        BackendKind::Mpo { .. } => {
            validate_mpo_circuit(circuit)?;
        }
        BackendKind::TensorNetworkBp { .. } => {
            validate_tn_bp_circuit(circuit)?;
        }
        BackendKind::FermionicGaussian { .. } => {
            crate::sim::fermionic::validate_circuit(circuit)?;
        }
        _ => {}
    }
    Ok(())
}
