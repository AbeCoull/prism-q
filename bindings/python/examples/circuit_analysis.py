import prism_q as pq


def main() -> None:
    ghz = pq.circuits.ghz(1000)
    report = pq.analyze(ghz)
    print(report)

    ansatz = pq.circuits.hardware_efficient_ansatz(24, 3, 42)
    constrained = (
        pq.simulate(ansatz)
        .limits(pq.Limits(max_statevector_qubits=16))
        .require_exact()
        .analyze(pq.Query.marginals())
    )
    print(constrained.format_detailed())

    bell = pq.CircuitBuilder(2).h(0).cx(0, 1).build()
    detailed = pq.analyze(bell, detailed=True)
    as_dict = detailed.to_dict()
    print(f"Candidates evaluated: {len(detailed.candidates)}")
    print(f"JSON keys: {sorted(as_dict.keys())}")


if __name__ == "__main__":
    main()
