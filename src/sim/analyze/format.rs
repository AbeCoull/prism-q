//! Human-readable concise and detailed text formatters for [`AnalysisReport`].

use std::fmt;

use crate::metadata::Placement;
use crate::sim::PlannedExactness;

use super::AnalysisReport;
use super::resources::format_exact_bytes;

fn placement_label(placement: Placement) -> &'static str {
    match placement {
        Placement::Host => "CPU",
        Placement::Device => "CUDA GPU",
    }
}

fn exactness_label(exactness: PlannedExactness) -> String {
    match exactness {
        PlannedExactness::Exact => "Exact".into(),
        PlannedExactness::Approximate { bound_reported } => {
            if bound_reported {
                "Approximate (fidelity bound reported)".into()
            } else {
                "Approximate".into()
            }
        }
        PlannedExactness::Estimated { samples } => format!("Estimated ({samples} samples)"),
    }
}

fn bool_yes_no(v: bool) -> &'static str {
    if v { "Yes" } else { "No" }
}

/// Wrapper implementing [`fmt::Display`] with the full detailed report layout.
pub struct DetailedAnalysisDisplay<'a> {
    pub(super) report: &'a AnalysisReport,
}

impl fmt::Display for AnalysisReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "PRISM-Q Circuit Analysis")?;
        writeln!(f)?;
        writeln!(f, "Circuit")?;
        writeln!(f, "  Qubits                 {}", self.structure.num_qubits)?;
        writeln!(f, "  Gates                  {}", self.structure.gate_count)?;
        writeln!(f, "  Depth                  {}", self.structure.depth)?;
        writeln!(
            f,
            "  Clifford               {}",
            bool_yes_no(self.structure.is_clifford_only)
        )?;
        if self.structure.has_noise {
            writeln!(f, "  Noise                  Yes")?;
        }
        if self.structure.has_dynamic_ops {
            writeln!(f, "  Dynamic operations     Yes")?;
        }

        writeln!(f)?;
        writeln!(f, "Execution")?;
        writeln!(f, "  Query                  {}", self.query)?;
        writeln!(f, "  Feasibility            {}", self.feasibility.status)?;
        writeln!(f, "  Selected backend       {:?}", self.plan.backend)?;
        writeln!(f, "  Route rule             {:?}", self.plan.rule)?;
        writeln!(
            f,
            "  Accuracy               {}",
            exactness_label(self.plan.exactness)
        )?;
        writeln!(
            f,
            "  Placement              {}",
            placement_label(self.plan.placement)
        )?;

        writeln!(f)?;
        writeln!(f, "Resources")?;
        writeln!(
            f,
            "  Dense state storage    {}",
            self.resources.reference.complex_statevector.size
        )?;
        writeln!(
            f,
            "  Selected route         {}",
            self.resources.selected_route.state_storage
        )?;
        if let Some(bytes) = self.plan.peak_memory.bytes {
            writeln!(
                f,
                "  Planner buffer bound   {} ({:?})",
                format_exact_bytes(bytes),
                self.plan.peak_memory.kind
            )?;
        }

        writeln!(f)?;
        writeln!(f, "Explanation")?;
        for reason in &self.feasibility.reasons {
            writeln!(f, "  - {}", reason.message)?;
        }
        if !self.recommendations.is_empty() {
            writeln!(f)?;
            writeln!(f, "Recommendations")?;
            for rec in &self.recommendations {
                writeln!(f, "  - [{}] {}", rec.code.as_str(), rec.summary)?;
            }
        }
        Ok(())
    }
}

impl fmt::Display for DetailedAnalysisDisplay<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = self.report;
        writeln!(f, "{r}")?;
        writeln!(f, "Structure Details")?;
        writeln!(
            f,
            "  Classical bits         {}",
            r.structure.num_classical_bits
        )?;
        writeln!(
            f,
            "  Instructions           {}",
            r.structure.instruction_count
        )?;
        writeln!(
            f,
            "  1q / 2q / multi-q      {} / {} / {}",
            r.structure.single_qubit_gates,
            r.structure.two_qubit_gates,
            r.structure.multi_qubit_gates
        )?;
        writeln!(f, "  Max gate width         {}", r.structure.max_gate_width)?;
        writeln!(
            f,
            "  Measurements / Resets  {} / {}",
            r.structure.measurement_count, r.structure.reset_count
        )?;
        writeln!(
            f,
            "  Conditionals / Regions {} / {}",
            r.structure.conditional_count, r.structure.guarded_region_count
        )?;
        writeln!(
            f,
            "  Parameterized gates    {}",
            r.structure.parameterized_gate_count
        )?;
        writeln!(
            f,
            "  Clifford fraction      {:.1}% ({}/{})",
            r.structure.clifford_gate_fraction * 100.0,
            r.structure.clifford_gate_count,
            r.structure.gate_count
        )?;
        writeln!(
            f,
            "  T / Tdg gates          {} / {}",
            r.structure.t_gate_count, r.structure.tdg_gate_count
        )?;
        writeln!(
            f,
            "  Real-valued eligible   {}",
            bool_yes_no(r.structure.is_real_eligible)
        )?;
        writeln!(
            f,
            "  Diagonal fraction      {:.1}%",
            r.structure.diagonal_gate_fraction * 100.0
        )?;
        writeln!(
            f,
            "  Product-state eligible {}",
            bool_yes_no(r.structure.is_product_state_eligible)
        )?;
        writeln!(
            f,
            "  Max interaction dist   {} (nearest-neighbor: {}, 1D-reorderable: {})",
            r.structure.max_interaction_distance,
            bool_yes_no(r.structure.is_nearest_neighbor),
            bool_yes_no(r.structure.is_1d_reorderable)
        )?;
        writeln!(
            f,
            "  Interaction components {} (largest {}, sizes {:?})",
            r.structure.interaction_component_count,
            r.structure.interaction_largest_component,
            r.structure.interaction_component_sizes
        )?;
        writeln!(
            f,
            "  Independent components {} (largest {}, sizes {:?})",
            r.structure.independent_component_count,
            r.structure.independent_largest_component,
            r.structure.independent_component_sizes
        )?;
        match r.structure.log2_support_bound {
            Some(b) => writeln!(f, "  Support bound (log2)   <= 2^{b}")?,
            None => writeln!(
                f,
                "  Support bound (log2)   Unavailable (non-|0...0> start)"
            )?,
        }
        match r.structure.exact_1d_mps_bond {
            Some(chi) => writeln!(f, "  Exact 1D MPS bond      <= {chi}")?,
            None => writeln!(f, "  Exact 1D MPS bond      Unavailable")?,
        }
        if !r.structure.gate_histogram.is_empty() {
            let entries: Vec<String> = r
                .structure
                .gate_histogram
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect();
            writeln!(f, "  Gate histogram         {}", entries.join(", "))?;
        }

        writeln!(f)?;
        writeln!(f, "Resource Breakdown")?;
        let sel = &r.resources.selected_route;
        writeln!(f, "  State storage          {}", sel.state_storage)?;
        writeln!(f, "  Workspace              {}", sel.workspace)?;
        writeln!(f, "  Output allocation      {}", sel.output_allocation)?;
        writeln!(f, "  Sampling buffers       {}", sel.sampling_buffers)?;
        writeln!(f, "  Host memory            {}", sel.host_memory)?;
        writeln!(f, "  Device memory          {}", sel.device_memory)?;
        if !matches!(
            sel.per_rank_memory.size,
            super::resources::ByteSize::Unknown
        ) {
            writeln!(f, "  Per-rank memory        {}", sel.per_rank_memory)?;
            writeln!(f, "  Communication buffers  {}", sel.communication_buffers)?;
        }
        writeln!(f, "  Reference estimates:")?;
        writeln!(
            f,
            "    Complex statevector  {}",
            r.resources.reference.complex_statevector.size
        )?;
        writeln!(
            f,
            "    Real statevector     {}",
            r.resources.reference.real_statevector.size
        )?;
        writeln!(
            f,
            "    Density matrix       {}",
            r.resources.reference.density_matrix.size
        )?;
        writeln!(
            f,
            "    Stabilizer tableau   {}",
            r.resources.reference.stabilizer_tableau.size
        )?;
        writeln!(
            f,
            "    Product state        {}",
            r.resources.reference.product_state.size
        )?;
        writeln!(f, "  Exclusions:")?;
        for ex in &r.resources.exclusions {
            writeln!(f, "    - {ex}")?;
        }

        if !r.candidates.is_empty() {
            writeln!(f)?;
            writeln!(f, "Candidate Backends")?;
            for c in &r.candidates {
                let status = if c.selected {
                    "selected"
                } else if c.eligible {
                    "eligible"
                } else {
                    "rejected"
                };
                write!(
                    f,
                    "  - {:<20} {:<10} {:<12} state={}",
                    format!("{:?}", c.backend),
                    status,
                    exactness_label(c.exactness),
                    c.resources.state_storage
                )?;
                if let Some(rej) = &c.rejection_reason {
                    write!(f, " | reason: {}", rej.error)?;
                }
                writeln!(f)?;
            }
        }

        if !r.recommendations.is_empty() {
            writeln!(f)?;
            writeln!(f, "Detailed Recommendations")?;
            for rec in &r.recommendations {
                writeln!(f, "  [{}] {}", rec.code.as_str(), rec.summary)?;
                writeln!(f, "    Evidence: {}", rec.evidence)?;
                writeln!(f, "    Action:   {}", rec.action)?;
                if let Some(tradeoff) = &rec.tradeoff {
                    writeln!(f, "    Tradeoff: {tradeoff}")?;
                }
            }
        }
        Ok(())
    }
}
