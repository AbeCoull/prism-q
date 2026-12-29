# Changelog

All notable changes to PRISM-Q will be documented in this file.

## [0.41.0] - 2026-12-28

### Benchmarks

- **maxcut:** Add solver benchmarks and experiment tools (#1019)([328ecd8](https://github.com/AbeCoull/prism-q/commit/328ecd8fd5cb4973d2f3f6215dc05edce11767d1))
- **comparison:** Refresh v0.40.0 matrix and performance docs (#951)([31837e9](https://github.com/AbeCoull/prism-q/commit/31837e9952f7d4ff2f8d43e6dd2fc32c61368917))

### Bug Fixes

- **sim:** Weigh the MPS where fermionic compression loses the state (#1002)([1d20257](https://github.com/AbeCoull/prism-q/commit/1d202573a5fb1af66b961c3dc41d1284d4d5ed0b))
- **openqasm:** Check the expansion limit while a pow repetition expands (#1001)([00a234d](https://github.com/AbeCoull/prism-q/commit/00a234dabc6e9457fa03c7df8a3adbc489202d28))
- **sim:** Run chains Auto can prove exact on the MPS (#1000)([f87dd85](https://github.com/AbeCoull/prism-q/commit/f87dd8535ff36d37cef0c76b6721ee68ff6c9d48))
- **openqasm:** Reject out-of-range classical bits without panic (#996)([cfaae56](https://github.com/AbeCoull/prism-q/commit/cfaae5627752843d19519d334cc299aebd971461))
- **qec:** Keep queued Tesseract solutions at the node limit (#991)([dc0f5c0](https://github.com/AbeCoull/prism-q/commit/dc0f5c039d1496d67d81e56b184761765684b622))
- **sim:** Answer wide prepared expectations as simulate does (#973)([d65a658](https://github.com/AbeCoull/prism-q/commit/d65a6589e1f056b6f41c78c6b97197b379ed8255))
- **python:** Draw fresh shots on each Braket run (#972)([403f90b](https://github.com/AbeCoull/prism-q/commit/403f90b799da56f34e0e7e705e8bc2527007df85))
- **sim:** Route Clifford circuits written as matrices or angles (#970) (**BREAKING**)([ae026f6](https://github.com/AbeCoull/prism-q/commit/ae026f660199fd9a25f6a157edaab7b643d33214))
- **openqasm:** Read version 2 gate angles as real arithmetic (#968)([2981866](https://github.com/AbeCoull/prism-q/commit/2981866856569bf3c254c563f3193736044936a4))
- **openqasm:** Give the built-in U the phase the specification defines (#967)([203ff42](https://github.com/AbeCoull/prism-q/commit/203ff42d36b7fe51afdb8347cc00e9aa5dc195aa))
- **openqasm:** Reject angles on gates that take none (#966)([2f72a81](https://github.com/AbeCoull/prism-q/commit/2f72a8144211ad276c97e105bcd790ea964528b2))
- **sim:** Give Auto a backend where the fermionic engine cannot run (#964)([2a06c97](https://github.com/AbeCoull/prism-q/commit/2a06c97da806cc07fa9e2b98786406fa44feab37))
- **engines:** Keep the super-site gauge center on the acted patches (#961)([643f3bc](https://github.com/AbeCoull/prism-q/commit/643f3bc957362e88978db9b1d39f5f2e6bca5691))
- **sim:** Keep automatic MPS runs exact or repeat them densely (#957)([ee1332c](https://github.com/AbeCoull/prism-q/commit/ee1332c2594dcc2dc9f6c9bf9741477dd39c82a5))
- **gpu:** Cover all live CUDA tests in test-gpu.ps1 and sync pre_pr.sh (#935)([c060fa4](https://github.com/AbeCoull/prism-q/commit/c060fa4e06b47e341c800383dc88641d56200482))
- **primal-dual:** Keep Pauli sum contractions bitwise deterministic (#942)([fd022fb](https://github.com/AbeCoull/prism-q/commit/fd022fba9c93e02d5d0045dacb29ff2bdc630ccf))
- Harden input boundaries, arithmetic shifts, and GPU session init (#939)([15c5ae1](https://github.com/AbeCoull/prism-q/commit/15c5ae1d3bfab31d3524b57241973591d03d8341))
- **sim:** Preserve AutoGpu real statevector routing across prepass (#905)([aa7aa4f](https://github.com/AbeCoull/prism-q/commit/aa7aa4f6909176980fca40fc85bee9e4296116de))
- Harden SIMD, CUDA, pulse, distributed, and sparse run paths (#897)([36d0932](https://github.com/AbeCoull/prism-q/commit/36d0932a19e02761aeada6cfd1f604a7da4e5d47))

### Build

- **test:** Run the local test gate in shared processes (#999)([719375f](https://github.com/AbeCoull/prism-q/commit/719375f1176d4c1f7b68b8a3b63ee79ff170360c))
- **bench:** Cap interleaved comparisons at 8 rounds (#993)([1a7ae82](https://github.com/AbeCoull/prism-q/commit/1a7ae82b4c30939bf1886a7ef20a74bd29dd4952))

### CI

- **release:** Build every platform wheel in the release run (#1022)([71a5959](https://github.com/AbeCoull/prism-q/commit/71a59597a109bf44f5da0ea131146823e7573c90))
- Stop building the macOS wheel on pull requests (#1021)([8cc896c](https://github.com/AbeCoull/prism-q/commit/8cc896cebc2bb4a7f09ea8eb513e00108c284ba0))
- Require every platform wheel before a release publishes (#992)([448e188](https://github.com/AbeCoull/prism-q/commit/448e188bfc3b9114088774f3d315b49f587f517d))
- Run macOS tests after merge and fail when a job never ran (#965)([2b1f959](https://github.com/AbeCoull/prism-q/commit/2b1f959f45b98dfb3f85f3aaa4b8e090f0e5df44))
- **fuzz:** Run fuzzing only on manual dispatch (#963)([4465daa](https://github.com/AbeCoull/prism-q/commit/4465daa92ba8b1f41b819c82a8a923c0c5e3dd63))
- Trim workflow triggers and add PowerShell dev launcher (#943)([4b371b6](https://github.com/AbeCoull/prism-q/commit/4b371b62f4fc8afa82c0c0c5ca257c003b7c8320))
- **release:** Harden release workflow and filter release tags (#936)([83d0aec](https://github.com/AbeCoull/prism-q/commit/83d0aec8e261c9e07486914cf1da1f31b40c9593))

### Documentation

- Explain Pauli quotient propagation and where it helps (#1010)([281f214](https://github.com/AbeCoull/prism-q/commit/281f21462a9b8a3dedbc8efbbbe781d07b05c8a3))
- Expand contributing guidelines and community notes (#998)([df5e06c](https://github.com/AbeCoull/prism-q/commit/df5e06c8a19294aee56fb1f3b2a949bf4ac634f9))
- Add shadows guide, engine updates, Lichen deploy, and citation (#945)([bd611ba](https://github.com/AbeCoull/prism-q/commit/bd611ba60d1436b64327c92aae53bc67a6f7653a))
- **readme:** Expand install, dispatch, and feature coverage (#911)([1a94bec](https://github.com/AbeCoull/prism-q/commit/1a94bec1de0c9636e706713104c8ca88340eb473))

### Features

- **optimization:** Add MaxCut search and a certified cubic bound (#1016)([89bf5a2](https://github.com/AbeCoull/prism-q/commit/89bf5a2404679bfde2671f78bea7de89a0f873d2))
- **chronos:** Contract wide cones through GF(2) parities (#1015)([62760c8](https://github.com/AbeCoull/prism-q/commit/62760c849e2ee0af6932acde9bed3721d9118594))
- **chronos:** Compute QAOA edge correlations from causal cones (#1014)([e724cbf](https://github.com/AbeCoull/prism-q/commit/e724cbf5e8aea3d3aba7828bdaac9be87c3e7d63))
- **graphs:** Add a graph type and a MaxCut QAOA circuit builder (#1013)([52ef9b7](https://github.com/AbeCoull/prism-q/commit/52ef9b7fa2e26f2e7b744e6ea07f24637936aeff))
- **python:** Expose compiled Pauli quotient graphs (#1009)([bcaa83c](https://github.com/AbeCoull/prism-q/commit/bcaa83ccc5c8dfb3d35fca491719b821bad91b68))
- **prepared:** Compile quotient graphs from a prepared circuit (#1008)([3cd738d](https://github.com/AbeCoull/prism-q/commit/3cd738df6669ce0a685f6ffe6f57c7104dd49cb6))
- **pauli:** Compile quotient propagation to a reusable graph (#1006)([df4ab5f](https://github.com/AbeCoull/prism-q/commit/df4ab5fdfd0cb408f227eeab7824c19a7b25b880))
- **pauli:** Reorder commuting rotations to merge strings sooner (#1005)([0d20a6e](https://github.com/AbeCoull/prism-q/commit/0d20a6e09f34bc7156d3474f94bf2fc0c15cafca))
- **pauli:** Merge strings the remaining rotations cannot tell apart (#1004)([60a828f](https://github.com/AbeCoull/prism-q/commit/60a828f8ba5a54eb7f07f9e97dad032e644f9ce2))
- **gpu:** Run super-site bond compression on the device (#959)([723b4b4](https://github.com/AbeCoull/prism-q/commit/723b4b4010e5391796e8318d303f3b2ba4934e02))
- **engines:** Add an exact amplitude evaluator for wide circuits (#958)([8282d67](https://github.com/AbeCoull/prism-q/commit/8282d67d3083b7ed9d1bcfd95bd0c39fdfd1d0f8))
- **engines:** Add fermionic Gaussian superposition engine (#953)([8af973f](https://github.com/AbeCoull/prism-q/commit/8af973f8c156b4bc645d7ec696b21e92afc69d53))
- **qec:** Add certified k=1 polymer-Kraus coherent MCMC engine (#952)([b3c2c29](https://github.com/AbeCoull/prism-q/commit/b3c2c2992437d3be6baf56920b0c542730022a72))
- **engines:** Add primal-dual defect and causal comb engines (#933)([c1ceffd](https://github.com/AbeCoull/prism-q/commit/c1ceffd48f5d49b7a03eb3be133312bb93b31bc6))
- **sim:** Add circuit feasibility analyzer for Rust and Python (#928)([d335edc](https://github.com/AbeCoull/prism-q/commit/d335edc3a7a4ef9eecc7c7506b56a3fd04626114))
- Add wide unitaries, Kraus channels, sessions and checkpoints (#921)([b1a2e08](https://github.com/AbeCoull/prism-q/commit/b1a2e0856c5a0bc47b9c1f0876895a97e65aebb8))
- **python:** Add optional Amazon Braket LocalSimulator backend (#920)([efc07c6](https://github.com/AbeCoull/prism-q/commit/efc07c687108c0676839c4a24244d6646b213f40))
- **render:** Show classical feedback and add a circuit viewer (#904)([a820aac](https://github.com/AbeCoull/prism-q/commit/a820aac3912b608a793d8c67d11a9f86a3584faf))
- **shadow:** Add classical shadow tomography across backends (#903)([b667513](https://github.com/AbeCoull/prism-q/commit/b6675132499432f7fa76f47b50376e26fa1f0909))

### Miscellaneous

- **bench:** Cap interleaved A/B runs at 12 rounds by default (#962)([b8b8fd8](https://github.com/AbeCoull/prism-q/commit/b8b8fd87a752c8a57dae63e9dd0d90af14f6c0c6))
- **deps-dev:** Bump vite from 8.4.2 to 8.4.3 in /docs/atlas in the atlas-minor-and-patch group (#955)([fe2df6d](https://github.com/AbeCoull/prism-q/commit/fe2df6d15ca66a4a588d3b5598388b9632f14788))
- **deps:** Bump the actions group across 2 directories with 1 update (#954)([79bbba7](https://github.com/AbeCoull/prism-q/commit/79bbba78fb89e78c0168333db44e4bcce3c8f5a1))
- **scripts:** Remove internal benchmark queue and batch scripts (#941)([f68f9fa](https://github.com/AbeCoull/prism-q/commit/f68f9fa0ae99134440ce92f20cc3511f8fa044e4))
- **bench:** Add bench-triage profile and expand bench_smoke coverage (#937)([fc570d7](https://github.com/AbeCoull/prism-q/commit/fc570d79e47b46a46b78061942ccf4863e28633a))
- **deps:** Bump the actions group across 2 directories with 1 update (#924)([4613936](https://github.com/AbeCoull/prism-q/commit/46139364f156c76f4bb845a553df481be1d509a2))
- **deps-dev:** Bump the atlas-minor-and-patch group in /docs/atlas with 2 updates (#923)([2d598cb](https://github.com/AbeCoull/prism-q/commit/2d598cb39cff8c96215e3cf78a6e214d10a8a1dd))
- **ci:** Modernize Python, Node, and Rust workspace tooling (#922)([0a35821](https://github.com/AbeCoull/prism-q/commit/0a3582151551315e85abc787292247faf323198b))
- **ci:** Enforce module DAG, layout ratchets, and graduation policy (#913)([832b7cd](https://github.com/AbeCoull/prism-q/commit/832b7cd51b9595f1efc092b7c88c76b6bc4ec955))
- **deps:** Bump the actions group across 2 directories with 1 update (#895)([9df6eee](https://github.com/AbeCoull/prism-q/commit/9df6eee9650d587861498cdb79707160de4e9994))
- **deps:** Bump the atlas-minor-and-patch group in /docs/atlas with 6 updates (#896)([196cbba](https://github.com/AbeCoull/prism-q/commit/196cbba95e94311b1c3204e4a4aeccf945299b17))

### Performance

- **python:** Return Braket measurements as integer lists (#1020)([305ba5b](https://github.com/AbeCoull/prism-q/commit/305ba5b094df7f565492b4889de1082b171f2fbc))
- **gradient:** Compile Auto shift gradients to quotient graphs (#1007)([f77f1bc](https://github.com/AbeCoull/prism-q/commit/f77f1bc6ee20747f181e0edf74730ba304576f81))
- **gradient:** Compile Auto shift gradients to Pauli DAGs (#995)([5bb58ab](https://github.com/AbeCoull/prism-q/commit/5bb58ab40f0736fb83e23c5b918f46bfedc5a595))
- **dispatch:** Run wide bounded support on the sparse map (#994)([0403f63](https://github.com/AbeCoull/prism-q/commit/0403f630528aa0e17b6b0cd18e048e7386e14e4d))
- **tn:** Speed up HyperCut partitioning, exact DP and fused competition (#990)([c308ad4](https://github.com/AbeCoull/prism-q/commit/c308ad4d5a107baa434dc6aeb6228110c2242b0c))
- **tn:** Generalize rank-2 gate splitting to branching 2q topologies (#989)([9e0d106](https://github.com/AbeCoull/prism-q/commit/9e0d10603a18a9dc3f251e698566a4f6dd482907))
- **tn:** Add weighted Min-Fill and adaptive parallel TreeSA (#987)([adda686](https://github.com/AbeCoull/prism-q/commit/adda68601799008728e6c744bac148be92859218))
- **tn-bp:** Parallelize pure 2q layers and route chi-16 GEMM/QR to faer (#988)([2e6044a](https://github.com/AbeCoull/prism-q/commit/2e6044a347cc2dd09114dc4eb895abbba1379972))
- **gpu:** Batch shared-suffix noisy trajectories along gridDim.y (#986)([94468b0](https://github.com/AbeCoull/prism-q/commit/94468b08c3e54f310c23aa76af57030e0035aea1))
- **statevector:** Specialize 4x4 kernels, SIMD diagonals, and 3q fusion (#985)([1ca3cab](https://github.com/AbeCoull/prism-q/commit/1ca3cab201ae28d7a7b5db7ea3e18b51c409afba))
- **statevector:** Skip pinned zero subcubes on CPU and GPU (#984)([6232aa7](https://github.com/AbeCoull/prism-q/commit/6232aa744b6af07d983713d1117b45e304cac87f))
- **gpu:** Add 96-bit Barrett CRT and 6-qubit cooperative Ozaki-II (#983)([a212f8a](https://github.com/AbeCoull/prism-q/commit/a212f8a7683c5730d74a120000277b5eda3affe4))
- **real-sv:** Promote S-gauge real circuits under Auto (#982)([797c853](https://github.com/AbeCoull/prism-q/commit/797c85395d5de4e4299f58441b41f9c60e012c9e))
- **tn:** Interleave subtree reconfiguration with index slicing (#981)([6ccc36c](https://github.com/AbeCoull/prism-q/commit/6ccc36c01bdd1403cce74b31914812841f073771))
- **tn:** Compact local gates in TensorNetworkBackend queries (#980)([e2693f3](https://github.com/AbeCoull/prism-q/commit/e2693f36d9dec3fc595dfe7056ac1c3c1ff5579f))
- **tn:** Add net size change greedy pass and host memory slice cap (#979)([99aced3](https://github.com/AbeCoull/prism-q/commit/99aced33b1295430bd2773f203922c899cd44025))
- **tn:** Split diagonal rank-4 tensors before HyperCut refinement (#978)([64b08b4](https://github.com/AbeCoull/prism-q/commit/64b08b42fb6af1c19463dc63418a6f3cdc2d00c2))
- **tn:** Parallelize conditional sampling and borrow clean frontiers (#977)([72e0efa](https://github.com/AbeCoull/prism-q/commit/72e0efa6656c05faaea0ea8b2ac83f4eea851a3b))
- **tn:** Parallelize fused planning and speed up hypercut refinement (#976)([bc46be7](https://github.com/AbeCoull/prism-q/commit/bc46be72447225a3da718517c0ca5f5b8ccfe825))
- **tn:** Route medium GEMMs to sequential faer and tile transposes (#975)([25a21e8](https://github.com/AbeCoull/prism-q/commit/25a21e85b94df184d713b08255f89a4f9063c529))
- **sim:** Skip terms a parameter shift cannot move (#974)([8602759](https://github.com/AbeCoull/prism-q/commit/86027598a39c90776fe386e9377f195b0041f4fc))
- **tn:** Drop commuting gates from scalar expectation cones (#969)([65b79bb](https://github.com/AbeCoull/prism-q/commit/65b79bb76a55b28cb679443ebce086a94a17df14))
- **sim:** Split merged noisy cones when separate cones cost less (#960)([7417275](https://github.com/AbeCoull/prism-q/commit/74172758ad12620db09e5a683854cb1a00916ea7))
- **sim:** Route low-bond noisy shots to MPS earlier (#956)([0b8d5d9](https://github.com/AbeCoull/prism-q/commit/0b8d5d99389e5d81d5d846cb3444474d520ce494))
- **qec:** Add GPU SMEM fp16 Relay-BP decoder (#950)([f1f9237](https://github.com/AbeCoull/prism-q/commit/f1f92378ce1cc9666ee3ab745218c09b67cd491c))
- **gpu:** Add real symmetric 8 B/amp spectral density matrix path (#949)([3736e53](https://github.com/AbeCoull/prism-q/commit/3736e536f0a7d57aed8027cf72731f0e1445486c))
- **tensornetwork:** Add explicit TensorNetworkTci high-shot sampler (#948)([f97a78a](https://github.com/AbeCoull/prism-q/commit/f97a78a6f5740686ff5a886361b8252c8281c069))
- **python:** Add contiguous NumPy FFI, CUDA wheel extras, and parity (#944)([64c8c47](https://github.com/AbeCoull/prism-q/commit/64c8c47f4a23744521e32ccb78e6d6859d249847))
- **tn:** Route tensor network contractions to performance core pool (#940)([de1a62d](https://github.com/AbeCoull/prism-q/commit/de1a62d1cb9afeb25609a91b12459fb103a2f438))
- **mpo:** Add analytic 2q PTMs, center sweeps, and sparse contraction (#932)([7652a7f](https://github.com/AbeCoull/prism-q/commit/7652a7f3245bafbb3f10538856bd425104e0c3fb))
- **mps:** Add Gram EVD, conditioned Lambda inverse, and BLAS-3 RDM (#930)([3c14f94](https://github.com/AbeCoull/prism-q/commit/3c14f94305f9d4c75a934c8c43c14fd0ae035631))
- **mps:** Batch MPS and MPO shot sampling through BLAS-3 GEMM (#931)([67953a4](https://github.com/AbeCoull/prism-q/commit/67953a4a198b799555e914575e0e393ca325f23e))
- **adjoint:** Cache GPU tiled CSR slabs and subspace adjoint workspaces (#927)([ecbbc21](https://github.com/AbeCoull/prism-q/commit/ecbbc2184b9d13272d9aef2f9c06a08116252da9))
- **real-sv:** Add native operator variance and tiled WHT sweeps (#926)([53f8922](https://github.com/AbeCoull/prism-q/commit/53f89226fa08b46fb07a6eb1bec9e3135c808a45))
- **sim:** Cluster exact 1D MPS cones and route AutoGpu subspace adjoint (#925)([650aff6](https://github.com/AbeCoull/prism-q/commit/650aff69cac6bdb8441dcc9f98aac1e27eb7620e))
- Upgrade gauge-move CholeskyQR2 to adaptive sCholQR3 (#848)([950fdb9](https://github.com/AbeCoull/prism-q/commit/950fdb97456f64145182c3d512b35040c75acc9d))
- **density-matrix:** Add real Pauli transfer matrix engine (#909)([792b0d5](https://github.com/AbeCoull/prism-q/commit/792b0d50d80bba77b9dc92412415305be0e50645))
- **adjoint:** Optimize variational host runs and add VJP/Jacobian (#908)([2e75606](https://github.com/AbeCoull/prism-q/commit/2e756067315d3d937bdc1854e2e99aa9da27fdf8))
- **dm:** Add GPU sparse CSR Kraus kernels and CPU noisy tiling (#907)([49a92f4](https://github.com/AbeCoull/prism-q/commit/49a92f410f81e34f849f64ab0d30d6c81a7f77ef))
- **gpu:** Prescale Ozaki CRT and weight 5q clusters (#906)([ac2c0d5](https://github.com/AbeCoull/prism-q/commit/ac2c0d52982d07aa21a0cf4ccc7a30a4821c5c61))
- **sim:** Add causal cone compaction and trailing Clifford peeling (#901)([745af11](https://github.com/AbeCoull/prism-q/commit/745af11ed6d041b52661846df7cdfd576230c326))
- **mps:** Recover 1D qubit order for permuted MPS and MPO chains (#902)([e745408](https://github.com/AbeCoull/prism-q/commit/e74540821ed0bfaaa3710e548d830c123780a5b6))
- **backend:** Add tiled Walsh-Hadamard Hamiltonian engine (#899)([c9c09b4](https://github.com/AbeCoull/prism-q/commit/c9c09b4fd1931f5dca665f9937507e9bf343203a))
- **circuit:** Add automatic GF(2) Z2 Pauli symmetry qubit tapering (#898)([566814b](https://github.com/AbeCoull/prism-q/commit/566814bf9f2e6d8ec7ea3e4e5d04236a3d66bcaa))
- **pulse:** Add sparse Chebyshev propagator and parallel Lindblad (#900)([055194f](https://github.com/AbeCoull/prism-q/commit/055194f75b6d5b42aef1bc91b957f084390a408c))

### Refactor

- **pauli:** Move the gradient sweep into its own file (#1003)([a9dad9a](https://github.com/AbeCoull/prism-q/commit/a9dad9a3a899be9032f42e0a52dd7131f690b0f0))
- **sim:** Unify RouteDecision IR and close bench-internal leaks (#947)([25e418c](https://github.com/AbeCoull/prism-q/commit/25e418cba6518ef1569c080c3d5e85ad61f22b9d))
- Tighten public API surface and parity cutline (#919) (**BREAKING**)([9c034b9](https://github.com/AbeCoull/prism-q/commit/9c034b94dcb7d999194108d9992a6ffcc39d4300))
- **backend:** Decompose backend and spectral_dm mod.rs monoliths (#918)([f440186](https://github.com/AbeCoull/prism-q/commit/f440186b3ddd35322a4ee93d2c9744da8cc30e95))
- **circuit:** Decompose openqasm, fusion, svg, and replay monoliths (#917)([ec3100b](https://github.com/AbeCoull/prism-q/commit/ec3100bdc5480eb0e85c97fa6a4fa8a86aa49cf0))
- **python:** Split binding monoliths and expose ZX and DEM analysis (#916)([896cdba](https://github.com/AbeCoull/prism-q/commit/896cdbac4436d296957215e3bbcc2c0e64d20ea1))
- **sim:** Unify RouteDecision IR and decompose sim monoliths (#915)([2377793](https://github.com/AbeCoull/prism-q/commit/2377793d470d8ae6dd02af6c63721c58e32f9cbb))
- **sim:** Centralize routing thresholds and backend registry (#914)([68ac7cf](https://github.com/AbeCoull/prism-q/commit/68ac7cf55dbe186fd19097e45d6aade1d51e898c))
- **backend:** Make ptm_density_matrix internal (#912)([4c7bb95](https://github.com/AbeCoull/prism-q/commit/4c7bb95bf0bbf69cbf8f74ed2d1d7a12be5e01ac))

### Testing

- Expand conformance and degenerate matrices for newer engines (#946)([9da3a93](https://github.com/AbeCoull/prism-q/commit/9da3a938b57200538efb39eeb13945df3c6f9914))
- **fuzz:** Enable lowered thresholds and expand QEC decoder fuzzing (#938)([005f57b](https://github.com/AbeCoull/prism-q/commit/005f57bc05efa34816f547edae1f1c962a51fbdd))
- Add Kani proof suite and empirical validation framework (#929)([7e4e6ee](https://github.com/AbeCoull/prism-q/commit/7e4e6eebfefa721db07e52608ea6de5b005c4d28))
- **batch:** Use ulp tolerance on measured 16q batch probabilities (#910)([b2e27e7](https://github.com/AbeCoull/prism-q/commit/b2e27e71e0d2d2b5a270b8800db0db9fac96eeb1))
## [py-v0.40.0] - 2026-12-14

### Miscellaneous

- **python:** Release 0.40.0([41cb711](https://github.com/AbeCoull/prism-q/commit/41cb711a67dc5ebb5e0a3325ea6c6f4062a8484a))
## [0.40.0] - 2026-12-14

### Benchmarks

- **comparison:** Refresh comparison results and performance page (#871)([a4dfba6](https://github.com/AbeCoull/prism-q/commit/a4dfba673af91e74eeb40982761af0a49087c60d))
- **comparison:** Expand public benchmarks and refresh v0.39 results (#760)([9a2d744](https://github.com/AbeCoull/prism-q/commit/9a2d7447cf840c47a89f59f92053d270d0888074))

### Bug Fixes

- **engines:** Bound parallel wave chunks to active waves (#892)([e52f410](https://github.com/AbeCoull/prism-q/commit/e52f410ecfaa50061add12f8efe737e3a5069699))
- **tn-bp:** Propagate conditional Born collapses through measured sites (#873)([3fe9ccc](https://github.com/AbeCoull/prism-q/commit/3fe9ccc180e208cc71b160f783f726567c024ddb))
- Resolve audit defects and consolidate shared backend and QEC paths (#872)([011e479](https://github.com/AbeCoull/prism-q/commit/011e47930d63e6550a84b50bf1637c96ed5e8189))
- **ci:** Close Kani, verification, and flag knob blind spots (#851)([47eeeb4](https://github.com/AbeCoull/prism-q/commit/47eeeb47caa3a3caa57c6cd605af572b86bdb254))
- **openqasm:** Fix fractional power modifiers and dynamic pow errors (#844)([8a7a432](https://github.com/AbeCoull/prism-q/commit/8a7a43259e0cb6e589a2cf1def6fa2da7c328770))
- **sim:** Align plan inspection with execution routing (#812)([786b1e3](https://github.com/AbeCoull/prism-q/commit/786b1e33ddcf505c4a9a0f88ad9e09f33edaa85d))
- **validation:** Prove tile join on stack buffer off SmallVec (#793)([d468f7d](https://github.com/AbeCoull/prism-q/commit/d468f7dafe478289453d459c2e767b01eb5fe28d))
- **validation:** Bound Kani index proofs and narrow Kani CI triggers (#792)([55c1c17](https://github.com/AbeCoull/prism-q/commit/55c1c1755aa89d1ed650dd5baa409bbf8be51d7e))
- **noise:** Use fixed 512-shot units in NoisyCompiledSampler (#791)([1d7834f](https://github.com/AbeCoull/prism-q/commit/1d7834f4b79202a4dbac421c6a3d6cfeba5323b3))
- **tn:** Skip host tile batching in tensor network fusion (#789)([f1ecf08](https://github.com/AbeCoull/prism-q/commit/f1ecf08650ca7d8774e0245214e728593c0b0610))
- **gpu:** Add CUDA 13 cuSOLVER, Blackwell PTX fallback, and VRAM reclaim (#767)([647eedd](https://github.com/AbeCoull/prism-q/commit/647eedd821dd8b805298c9c38c94b92e0cecb139))
- **distributed:** Harden rank agreement, expectations, and shot reuse (#766)([1c1d214](https://github.com/AbeCoull/prism-q/commit/1c1d214585f791723dce85b1bf267c98a9c7fd7a))
- **sim,gpu:** Resolve UB, cuSOLVER safety, MPO gradients, and CI gaps (#763)([993a172](https://github.com/AbeCoull/prism-q/commit/993a1727bdfe975b4e7aee6e2479f33d1b0eeac8))
- **sim:** Tighten diagnostic, TN preflight, and CI RERUN checks (#754)([c5fc852](https://github.com/AbeCoull/prism-q/commit/c5fc85241bf27250694283be221029702b0fde5a))
- **sim:** Align plan predictions, width caps, and fuzz edge cases (#741)([377fc12](https://github.com/AbeCoull/prism-q/commit/377fc1270ec2dcee27e396210203b3bbba8df098))
- **sim:** Enforce export width cap on device statevector saves (#735)([ccddf99](https://github.com/AbeCoull/prism-q/commit/ccddf99438260f290aea98fe70d52875085b78cb))
- **distributed:** Preserve Multi2q order and fold global diagonals (#730)([0ddd4d5](https://github.com/AbeCoull/prism-q/commit/0ddd4d5c4c701ee1c53bb4ef44accf628bca1f70))
- **frontend:** Fix QASM gates, 64-bit shifts, and Python caps (#732)([72f53f8](https://github.com/AbeCoull/prism-q/commit/72f53f80a667b961e80a2a55e25c7efeaca629b2))
- **sim:** Preserve mid-circuit saves across execution routes (#720)([2d68870](https://github.com/AbeCoull/prism-q/commit/2d68870d4e7ff5c3f3f28415b70449d128c434ef))
- **circuit:** Validate gate operands before insertion (#719)([d3d2d44](https://github.com/AbeCoull/prism-q/commit/d3d2d446a0d7b1bd0b533b9a95ca2170e1278155))
- **sim:** Keep wide gates away from backends with no kernel for them (#715)([de738cb](https://github.com/AbeCoull/prism-q/commit/de738cb4af6f68dbb475b36a816e07d2ebcd90cc))
- **mps:** Judge a collapse by the outcome's share of the weight (#717)([619edf6](https://github.com/AbeCoull/prism-q/commit/619edf6915433cee8754e6d41001342ab64de44a))
- **qasm:** Refuse repeated gate qubits and operands on def calls (#716)([6e2e58c](https://github.com/AbeCoull/prism-q/commit/6e2e58c25b063d66eb7f0d7678a2d7d1f5bed93b))
- **tn:** Report the bounded fidelity of the worst single query (#718)([b9ae48c](https://github.com/AbeCoull/prism-q/commit/b9ae48ca8f00182ac1b6198fa76d2f610ea788f6))
- **circuit:** Keep each classical bit inside one independent block (#714)([2b65f52](https://github.com/AbeCoull/prism-q/commit/2b65f52f61e26dd4410dab91295a9b7df0933fd1))
- **qec:** Validate program text and bound the EXP_VAL fallback (#713)([164a2a2](https://github.com/AbeCoull/prism-q/commit/164a2a2e303094dd691a7e0ad2a71489f18cb86f))
- **scripts:** Make the gate scripts run what they claim to check (#711)([6f42c22](https://github.com/AbeCoull/prism-q/commit/6f42c2270eeb24187097c917ad86276e1aa78123))

### CI

- **tsan:** Suppress hyphenated crossbeam crate source paths (#885)([13b8ecf](https://github.com/AbeCoull/prism-q/commit/13b8ecfea819d2bb35dec2499bddef4f4ccd5d9e))
- Cut workflow wall time, fix caches, and split straggler tests (#868)([16039e6](https://github.com/AbeCoull/prism-q/commit/16039e686e2229e40ede334408631e1b3d59c32e))
- Cache workflow baselines and trim local bench and pre_pr overhead (#861)([194315a](https://github.com/AbeCoull/prism-q/commit/194315a09df1617752a85201adc3f93badc23a9c))
- Harden workflows, release publishing, and dependency pins (#816)([f20ecfd](https://github.com/AbeCoull/prism-q/commit/f20ecfd6589b9534297af04ea8f1e04ec91daaa6))
- Gate specialized jobs, cache tools, and consolidate test lanes (#773)([56493d3](https://github.com/AbeCoull/prism-q/commit/56493d387e7bcf6dcf764275c1a123db40d02ac8))
- **bench:** Judge wall-clock regressions against callgrind twins (#733)([234d7e1](https://github.com/AbeCoull/prism-q/commit/234d7e1f964a35830948ba1c9283e612afba3bc7))

### Documentation

- Sync shipped engines, Python APIs, and decision guide (#859)([5541486](https://github.com/AbeCoull/prism-q/commit/554148608367bdc353f598db307768857dccef37))
- Align roadmap, architecture pages and docstrings with the code (#710)([503459b](https://github.com/AbeCoull/prism-q/commit/503459b5a1f1129b59a8f876fcdda888ac593849))

### Features

- **bposd:** Add disordered memory Relay-BP legs to AVX2 and scalar BP (#894)([930b541](https://github.com/AbeCoull/prism-q/commit/930b541c902e308d031c949348f90f7966bdddf1))
- **tn-bp:** Add mixed-state Pauli transfer PEPO BP evolution (#893)([93220da](https://github.com/AbeCoull/prism-q/commit/93220dadeef549b7cb6652c038afa677bd17a4a5))
- **distributed:** Add GPU shards with overlapped exchanges (#891)([91f4277](https://github.com/AbeCoull/prism-q/commit/91f42777d5bacfa667495014640b52868fe443d9))
- **distributed:** Add distributed adjoint gradient backpropagation (#890)([77fe363](https://github.com/AbeCoull/prism-q/commit/77fe3633f189ea39a823069e991bd96e45afe667))
- **bench:** Improve comparison fairness, peer tuning, and engine coverage (#870)([3a8a542](https://github.com/AbeCoull/prism-q/commit/3a8a542c396dc151ec8b16343eec411a7f718c34))
- **gradient:** Add CPU real adjoint and CUDA GPU adjoint gradients (#864)([01b81d4](https://github.com/AbeCoull/prism-q/commit/01b81d455476f255cdd48b4ef1e34926253b8a1d))
- **gpu:** Add CUDA PauliPath and budgeted SPD engines (#863)([8b4f7df](https://github.com/AbeCoull/prism-q/commit/8b4f7dffaeb260a24e9bba981f1c4b0ce011bd76))
- **gpu:** Add cyclotomic F_p Clifford+T equivalence oracle (#862)([a8d09fa](https://github.com/AbeCoull/prism-q/commit/a8d09fa3d7d3f5a80fc63306d2eaa8da82c21ce8))
- **qec:** Add tropical effective distance and leading error asymptote (#845)([be87e99](https://github.com/AbeCoull/prism-q/commit/be87e995081e80a0c7ab08708defd8f3b4c3fa7b))
- **engines:** Add super-site statevector tensor network (#847)([fdd70a7](https://github.com/AbeCoull/prism-q/commit/fdd70a7715483f4fa5f89b64cca97d23bc22aac8))
- **qec:** Add Majorana logical Kraus oracle and coherent splitting (#846)([54bc2f5](https://github.com/AbeCoull/prism-q/commit/54bc2f509055c94d36e4e3d219b2f5419523ad34))
- **gpu:** Add GPU spectral density matrix and noisy adjoint gradients (#827)([f759164](https://github.com/AbeCoull/prism-q/commit/f759164679525ae4b35e0f091313d566310b8b41))
- **gpu:** Route AutoGpu real circuits to GPU RealStatevector (#825)([f5d5ae8](https://github.com/AbeCoull/prism-q/commit/f5d5ae8271b6c820f505ddd7c34777b7f08ed251))
- **sim:** Route Auto to specialized exact engines (#822)([4c26374](https://github.com/AbeCoull/prism-q/commit/4c263741b56cc9b02bbd3bf2d8f96929d13f81b3))
- **gpu:** Add CUDA real statevector backend (#820)([317363e](https://github.com/AbeCoull/prism-q/commit/317363ec9044a9ee8ccb5f39fd9faf808f974dfa))
- **circuit:** Add budgeted ZX phase teleportation pass (#805)([522e568](https://github.com/AbeCoull/prism-q/commit/522e5688b3b01729e7ef0cc8bd5bdf3365e8fb17))
- **sim:** Add automatic orbit space quotienting simulator (#806)([f7a4b37](https://github.com/AbeCoull/prism-q/commit/f7a4b37a20452d7c6ed643d712145432f53a05c5))
- **sim:** Add trigonometric TCI surrogate on PreparedCircuit (#804)([019f1d7](https://github.com/AbeCoull/prism-q/commit/019f1d7423d97dd555325801d4a33b8177bccc4d))
- **sim:** Add bidirectional MPS x SPD expectation engine (#802)([bff6bdb](https://github.com/AbeCoull/prism-q/commit/bff6bdb3f75cc102919aa4e6d3cef01d0a65a0b3))
- **sim:** Add low-rank spectral density matrix and noisy adjoint (#801)([df4fb8c](https://github.com/AbeCoull/prism-q/commit/df4fb8cb05cb392ab796c618ef7ade9f7064ceaa))
- **backend:** Add exact f64 real statevector backend (#800)([4ccea23](https://github.com/AbeCoull/prism-q/commit/4ccea23d9304e07ace574fbf185eb346d3312336))
- **mpo:** Add opt-in DAOE infinite-temperature autocorrelators (#797)([f380355](https://github.com/AbeCoull/prism-q/commit/f380355c6fb8608a7165fcbfb5c72e724ef0556d))
- **qec:** Add logical-sector boundary-MPS coherent surface simulator (#796)([c32aa38](https://github.com/AbeCoull/prism-q/commit/c32aa38906e49bd57d5fe11b142d6456fb737bdc))
- **sim:** Add C_3 cubic-phase state and hypergraph Arf-Gauss engine (#795)([def87e8](https://github.com/AbeCoull/prism-q/commit/def87e862046ab065264cf4e705c395b630ab24b))
- **qec:** Add heralded dynamic erasure DEM decoding (#788)([3908674](https://github.com/AbeCoull/prism-q/commit/3908674629460a0c38173b380183fe052699c563))
- **qec:** Add Tesseract A* hypergraph MLE decoder (#787)([294096c](https://github.com/AbeCoull/prism-q/commit/294096c94d9509b5c34ddc40d612ef4074eb3053))
- **backend:** Add explicit 20-coset CAMPS backend (#783)([4795ea1](https://github.com/AbeCoull/prism-q/commit/4795ea1be87551cc423daebe2d4862f93760bc28))
- **sim:** Add Auto fingerprinting and MPS Fubini-Study bound (#780)([70609f7](https://github.com/AbeCoull/prism-q/commit/70609f74494bff8c01ba5a2c658c1a38042f7711))
- **backend:** Add explicit TensorNetworkBp backend for sparse graphs (#782)([eda83c6](https://github.com/AbeCoull/prism-q/commit/eda83c6021590bd74aa8886dcef9f1b6c6be0b83))
- **sim:** Add Chained-Cat FastNorm fallback past SplitSampler cap (#784)([314c4ed](https://github.com/AbeCoull/prism-q/commit/314c4ed3cccd51d1fd0b586de31f4b5f698c5156))
- **qec:** Add Bravyi-Vargo multilevel splitting estimator (#776)([d320cfa](https://github.com/AbeCoull/prism-q/commit/d320cfac28288d64d2dfe19df7c341e1123b310e))
- **gradient:** Add compiled Pauli DAG reverse-mode AD (#777)([58a6e55](https://github.com/AbeCoull/prism-q/commit/58a6e554dda756ea3a489571c0cdbc0f7a5fd8cd))
- **pulse:** Add experimental prism_q.pulse Python submodule (#772)([8934a0c](https://github.com/AbeCoull/prism-q/commit/8934a0cce6627b8cc0623c8f5790808770e262d5))
- **qec:** Add to_stim, HERALDED_PAULI_CHANNEL_1, and Python T strategy (#771)([598ad67](https://github.com/AbeCoull/prism-q/commit/598ad671380ec6f24467dbdcae2f1a2f36ddb8e2))
- **circuit:** Add compose, inverse, noisy PreparedCircuit, and hygiene (#770)([8435e7c](https://github.com/AbeCoull/prism-q/commit/8435e7c5ea6e92ff59189b6868ce5691ae80180a))
- **sim:** Add run_qasm_dynamic, program limits, and gphase export (#769)([9f26fe2](https://github.com/AbeCoull/prism-q/commit/9f26fe261bfaa3af302b18102580365d9a8b758d))
- **pulse:** Add T1/T2 Lindblad channels and Pauli twirl rates (#757)([c8cfe2b](https://github.com/AbeCoull/prism-q/commit/c8cfe2bad7399bbe49963aba03300e51c78a18ac))
- **openqasm:** Expand for loops, runtime angles, and math builtins (#755)([cf5a2ce](https://github.com/AbeCoull/prism-q/commit/cf5a2ce0d9b6320a58560fe2664348470a44bc33))
- **mpo:** Add Matrix Product Operator mixed state backend (#753)([f12b299](https://github.com/AbeCoull/prism-q/commit/f12b2997657a4e4fca8f28382430708efd96bc54))
- **sparse:** Widen index to 128 qubits and support Gate::Unitary (#752)([8627082](https://github.com/AbeCoull/prism-q/commit/86270821d2800c05193e997a6f674536ea87da64))
- **pauli-path:** Support custom 1q and 2q Kraus channels via PTM (#750)([0dfdf3b](https://github.com/AbeCoull/prism-q/commit/0dfdf3bbfa70007052c39bcb6557d3c9ac56245c))
- **sim:** Add sampled noisy Pauli expectations across pure backends (#744)([2c1c041](https://github.com/AbeCoull/prism-q/commit/2c1c0412d31864a1cc2982b1d1f38d938ecc60d7))
- **backend:** Add native overlap and entropy across pure backends (#743)([d1c8faf](https://github.com/AbeCoull/prism-q/commit/d1c8faf2eeb441853f2cacbb94a91847e35c2f75))
- **gpu:** Add dense 3q-4q unitaries, device 2q RDM, and OOM mapping (#742)([cc77b32](https://github.com/AbeCoull/prism-q/commit/cc77b32235112af732df200b5f46f4965b0f8262))
- **limits:** Add opt-in Limits::min_fidelity_estimate (#740) (**BREAKING**)([9ce6aea](https://github.com/AbeCoull/prism-q/commit/9ce6aeab0d5b3dc0b8e4b0e0fe6c94d9565dd540))

### Miscellaneous

- Release([3d05664](https://github.com/AbeCoull/prism-q/commit/3d05664d3b00b2ef9e227e7f1b01e55aead84284))
- Unify env knobs, group bench hooks, and tighten CI builds (#858)([607d952](https://github.com/AbeCoull/prism-q/commit/607d952b2b0ba6eeb00d957fcb629e71a9ef4ce7))
- **scripts:** Retire legacy bench scripts and group internal hooks (#843)([e55cb69](https://github.com/AbeCoull/prism-q/commit/e55cb6931c89baa69d50b65280ec39f4fd5a34e3))
- **deps:** Update yanked serde 1.0.229 to 1.0.230 (#837)([44a5e86](https://github.com/AbeCoull/prism-q/commit/44a5e86aca4f5e62b9584c1eecb2e057a7f6c702))
- **deps:** Migrate to gungraun 0.20, pyo3 0.30, and update TOMLs (#833)([622fc2d](https://github.com/AbeCoull/prism-q/commit/622fc2db1293cc72b6775a646c3594df968bc973))
- **scripts:** Invoke optional local hook in pre_pr.sh (#824)([602986b](https://github.com/AbeCoull/prism-q/commit/602986b847c5eed3ee95fe091073e98d917924d7))
- **deps:** Bump serde_json to 1.0.157 (#823)([c7d0a1c](https://github.com/AbeCoull/prism-q/commit/c7d0a1c1bebb3f5f1739d0bf73eff2f586d841f4))
- **deps:** Update dtolnay/rust-toolchain requirement to df2a88e9fe4098bad09cb42c3dec7187f15861fc in the actions group across 1 directory (#819)([7772d9a](https://github.com/AbeCoull/prism-q/commit/7772d9aca60c9ed0c71af9a3d8c516601fec49ea))
- **deps:** Bump the atlas-minor-and-patch group in /docs/atlas with 12 updates (#818)([1b092df](https://github.com/AbeCoull/prism-q/commit/1b092df3213a0906d3a46077c34d6aa8bd1ec10a))
- **deps:** Bump the cargo-minor-and-patch group across 1 directory with 3 updates (#817)([68743cd](https://github.com/AbeCoull/prism-q/commit/68743cd1ed81e425b372726d781d5244098e9b5f))
- Trim crate packaging, drop backend counts, prune dead code (#807)([2af1091](https://github.com/AbeCoull/prism-q/commit/2af109148a9f2022cb325e8f76eb9063b3590358))
- **bench:** Tune disturbed cutoff and early stop in bench_interleave (#765)([83f9bf8](https://github.com/AbeCoull/prism-q/commit/83f9bf82be891ed04a754d1a823f643e1df5c90c))

### Performance

- **gpu:** Optimize density matrix 2q channels and device RDM (#889)([90f0757](https://github.com/AbeCoull/prism-q/commit/90f0757a17897ca1c20c4e17c280fc65cc239c39))
- **gpu:** Add stabilizer column waves, batch ops, and Rayon strips (#888)([1e8bcc2](https://github.com/AbeCoull/prism-q/commit/1e8bcc2ce7efaf5ecc298d2d1a96a2aafbd1ed6c))
- **gpu:** Add native Pauli rotation and device partial trace kernels (#887)([09cd902](https://github.com/AbeCoull/prism-q/commit/09cd9020ea8e7dda32d414f11a40871c13bbeff1))
- **distributed:** Batch Pauli expectations and operator variance (#886)([4bae913](https://github.com/AbeCoull/prism-q/commit/4bae91347ec8fd3609ab72916eeab87b11d56ec9))
- **camps:** Keep diagonal Kraus in Clifford frame and speed sampling (#881)([cda4efb](https://github.com/AbeCoull/prism-q/commit/cda4efb90e34a31176e45c6f271f9a335a0f8b4c))
- **tn-bp:** Batch colored BP sweeps, reuse buffers, and add diagnostics (#884)([a27a736](https://github.com/AbeCoull/prism-q/commit/a27a736e06939d5dbbb0136f6dde297ab7332639))
- **stabilizer-rank:** Parallelize register kernels and online sampling (#883)([2b086d8](https://github.com/AbeCoull/prism-q/commit/2b086d81ea49a38762fd546e824822ba79368cd2))
- **mpo:** Fold noise PTMs and reuse trace environments (#880)([e47b563](https://github.com/AbeCoull/prism-q/commit/e47b563ef9421aabd42070d1a76cae385dac0e6e))
- **pauli-prop:** Hoist and parallelize CPU/GPU propagation on f64 basis (#882)([20f1ed1](https://github.com/AbeCoull/prism-q/commit/20f1ed1c5adb1d434af17b1d969f1c9a236ecb01))
- **tn:** Parallelize slicing with hoisting and native queries past cap (#879)([71daee3](https://github.com/AbeCoull/prism-q/commit/71daee35e57b4aa549fb735195c7c410cb241992))
- **mps:** Add parallel TEBD, MPO PauliRot, and guided SWAP routing (#878)([080188d](https://github.com/AbeCoull/prism-q/commit/080188de553eae69bd751b4937da513897908887))
- **factored:** Add batched kernel routing, swap ownership, and splits (#877)([550c31a](https://github.com/AbeCoull/prism-q/commit/550c31a51d2c8fafdb09cd44bb3df58119997965))
- **sparse:** Add native PauliRot kernel, fast paths, and wide keys (#876)([e84c749](https://github.com/AbeCoull/prism-q/commit/e84c749f6833eb52aa7edffbd2ad83b942aa426f))
- **sim:** Close Auto and AutoGpu routing leaks below the cap (#874)([7bfd8b2](https://github.com/AbeCoull/prism-q/commit/7bfd8b2a25fc40f7fd839d82986a3815dc5a031d))
- **gpu:** Reuse matching GpuState buffers across statevector reinit (#875)([b361c09](https://github.com/AbeCoull/prism-q/commit/b361c099bc57d0ef56d79e8f01cb22e83d6de8a4))
- Optimize auto routing, GPU RCS, MPS, DM, MWPM, and Python FFI (#869)([bda9041](https://github.com/AbeCoull/prism-q/commit/bda904172c8c46c09daf19ef9fa95f29fbbc017c))
- **tn:** Add HyperCut and subtree reconfiguration contraction planner (#865)([5754dff](https://github.com/AbeCoull/prism-q/commit/5754dffa663de28ff8858a17ee5fe2d30053be08))
- **mps:** Extend block-sparse TEBD to U(1)^k, Z_2, and native PauliRot (#866)([a0a2a2c](https://github.com/AbeCoull/prism-q/commit/a0a2a2cf1a4740bf989f6d90ee32ea586d535422))
- **subspace:** Add bipartite multi-sector U(1) subspace statevector (#867)([825cfa7](https://github.com/AbeCoull/prism-q/commit/825cfa75907764e580520b1d8f5293bb7a597396))
- **backends:** Trim sweeps in real, MPS, mixed, and GPU kernels (#856)([c6fec6f](https://github.com/AbeCoull/prism-q/commit/c6fec6f59ae2540655a11156fbc1ebf3369dc06d))
- **sim:** Reuse Sparse and Orbit probes on Auto routes (#852)([adfcaa1](https://github.com/AbeCoull/prism-q/commit/adfcaa19866cb4255e76e14e7e0a36b4197ddaf0))
- **tn:** Parallelize batch expectations and reuse cone plans (#855)([bda5732](https://github.com/AbeCoull/prism-q/commit/bda5732e324c5dbc32df1605cc54cbee0eff0ed7))
- **dm:** Add native conjugation and borrow diagonal batches (#854)([054be49](https://github.com/AbeCoull/prism-q/commit/054be4994d7f43de447547fc989e7a5eaf6e8178))
- **parallel:** Keep outer shot parallelism for serial backends (#853)([77b5ba4](https://github.com/AbeCoull/prism-q/commit/77b5ba4840d4a838cbba6f29e20bc26f51c1dbfe))
- **sim:** Promote real CPU Auto circuits from 20 qubits (#834)([68c7089](https://github.com/AbeCoull/prism-q/commit/68c7089eba77f6400acf1a1e261701af21649af5))
- **stabilizer:** Batch dynamic Clifford shots in 64-shot tableaux (#836)([9a2303e](https://github.com/AbeCoull/prism-q/commit/9a2303efc4a6a316c74ecfdb5241271bd369c4da))
- **mps:** Add U(1) block-sparse parallel TEBD accelerator (#835)([1234b89](https://github.com/AbeCoull/prism-q/commit/1234b8905f47bd7897d9b3cd3cbd73f07e37b3dc))
- **real-sv:** Hoist AVX2 tile kernels and add mixed stream scheduling (#826)([609d837](https://github.com/AbeCoull/prism-q/commit/609d8377e5a8db2c04589a03ec7385d89ce5549b))
- **engines:** Preserve host trajectory fusion and polish spectral_dm (#821)([e6e1e41](https://github.com/AbeCoull/prism-q/commit/e6e1e41a4bc66762ee66ac8d6ba3125612d73316))
- **pauli:** Prune dead branches via reachability in SPD and PauliPath (#803)([cb842b6](https://github.com/AbeCoull/prism-q/commit/cb842b6de6cc7045a9e0a8b53d9ac0c290441ebd))
- **gpu:** Cut FP64 work in mixed tiles via real and diagonal forms (#799)([bb52602](https://github.com/AbeCoull/prism-q/commit/bb5260266e3faea982c4f9097a03f19f573916b3))
- **sim:** Reuse stabilizer tableaus and parallelize outer shots (#798)([e834efe](https://github.com/AbeCoull/prism-q/commit/e834efedcedadb2a8791d9ffefafc1bdad4928bc))
- **gpu:** Fuse 5-qubit dense clusters with guarded 3M Ozaki-II (#794)([39ff934](https://github.com/AbeCoull/prism-q/commit/39ff934073102f0c262d11f583b8332ae0103a46))
- **sim:** Project packed shots directly to counts on deferred paths (#786)([c70e2bb](https://github.com/AbeCoull/prism-q/commit/c70e2bb9a1460eb10c5ef0612286dbebbb1059bf))
- **qec:** Add layered f32 AVX2 BP and localized statistics decoding (#785)([3ef1dcd](https://github.com/AbeCoull/prism-q/commit/3ef1dcdd9e1db8432388474ad584f0315dbee6fd))
- **sim:** Fold commuting Pauli gadgets in Clifford frame (#781)([a2c3533](https://github.com/AbeCoull/prism-q/commit/a2c353347714a6b08f52e58298000363adc28e58))
- **mps:** Add projective depolarizing unraveling at center (#778)([2c26bd7](https://github.com/AbeCoull/prism-q/commit/2c26bd7a86f0dce7a352d47671bb519e83e3f430))
- **simd:** Enable AVX-512 by default with runtime detection (#775)([fa4ab2a](https://github.com/AbeCoull/prism-q/commit/fa4ab2ae9ab5d03c8f8210608d18985337760812))
- **gpu:** Tile noisy trajectories and density matrix unitary spans (#768)([59194cc](https://github.com/AbeCoull/prism-q/commit/59194cceade2c54f3102695f9ce71cefb5701510))
- **sim,noise:** Speed up Auto routing, 8q DM, and noisy trajectories (#764)([eb4944a](https://github.com/AbeCoull/prism-q/commit/eb4944a61cd96c90379fb1efb53174dab97c9f78))
- **mpo:** Accelerate MPO QR/EVD, guard MPS pool, scale QEC, and clean up benches (#762)([ff8c688](https://github.com/AbeCoull/prism-q/commit/ff8c68845ebc224e6198eb7effe575bcf7e61f8d))
- **mps:** Accelerate SVD, gauge QR, and add cuSOLVER offload (#758)([d34ad23](https://github.com/AbeCoull/prism-q/commit/d34ad23aa2fa3bfb16d60019d661afeef483a80f))
- **spp:** Flatten Clifford runs and add 64-qubit register fast path (#751)([ae760ec](https://github.com/AbeCoull/prism-q/commit/ae760ecb6f988d6435b7a20255ae2928106d7ebd))
- **circuit:** Retry fusion plan capture at generic probe angles (#749)([f3bb508](https://github.com/AbeCoull/prism-q/commit/f3bb508c6daed4dcd7bf9137a3cfc53d023c8d69))
- **gpu:** Lower device tiling floor to 14q for non-diagonal streams (#748)([9bd9022](https://github.com/AbeCoull/prism-q/commit/9bd9022e728d67b9745716f784a34dcfb1cf59a4))
- **sim:** Stop a budgeted SPD run once it cannot fit (#747)([f8bd576](https://github.com/AbeCoull/prism-q/commit/f8bd576c0da567846e3d34e0ea7c0802a67da63f))
- **tn:** Cache clean frontier tensors across native sampling shots (#746)([ee5a4c0](https://github.com/AbeCoull/prism-q/commit/ee5a4c01749d3ad76c1ab94d09b779ea4a6c3903))
- **distributed:** Plan lookahead relabel windows across noisy shots (#745)([e0d4a0d](https://github.com/AbeCoull/prism-q/commit/e0d4a0d3f9e49c4276f029c72f459a4407e36e3f))
- **gpu:** Tile dense 2q gates and fold diagonal runs in mixed tiles (#737)([f7ff117](https://github.com/AbeCoull/prism-q/commit/f7ff117d9789b5d0850a54939741c0fe2fcc1d61))
- **noise:** Optimize thermal and unitary trajectories, fix QuasiStatic (#734)([a1f9f69](https://github.com/AbeCoull/prism-q/commit/a1f9f6992a6f717b661521394f7c23e0bd68ebdd))
- **simd:** Vectorize adjacent 2q, diagonal 1q, BMI2, and PauliRot (#722)([0d792a5](https://github.com/AbeCoull/prism-q/commit/0d792a57e81a84bbe07c5f593043ab9a8b468056))
- **gpu:** Halve Pauli loads, split noisy BTS, and fix readback caps (#731)([ce11aed](https://github.com/AbeCoull/prism-q/commit/ce11aed51b5c7fb16991e60a3d62ccbed867d744))
- **tn:** Prune doubled backward light cones and skip unitary norms (#726)([13109e3](https://github.com/AbeCoull/prism-q/commit/13109e3e45446bd380cc4f1dc4caa5cdaa2b022b))
- **clifford-t:** Snap angles, prune Walsh, and cut rank and QEC work (#728)([85d3b53](https://github.com/AbeCoull/prism-q/commit/85d3b53bf7fab1672b53b892b34878233dbd1fc1))
- **sim:** Refit Trotter routing, cache shift plans, and reuse probes (#729)([cf300db](https://github.com/AbeCoull/prism-q/commit/cf300db55e58cc7b9cd983a68bc515151c815859))
- **stabilizer:** Invert and parallelize PCC gather and scatter loops (#727)([9940091](https://github.com/AbeCoull/prism-q/commit/994009139914b4ffedb7d2d28170d01e9d6c401b))
- **qft:** Hoist AVX2 radix-4 loops and vectorize radix-2 stages (#723)([27d0977](https://github.com/AbeCoull/prism-q/commit/27d09776825e56f293567aa2d4d3af86b73d8b3a))
- **fusion:** Skip constant replay sites and deduplicate plan guards (#724)([39c6f8c](https://github.com/AbeCoull/prism-q/commit/39c6f8cf983244b2f200225d433af43cbc1c2f17))
- **mps:** Use BLAS-3 GEMM contractions and reusable SVD scratch (#725)([d3b0692](https://github.com/AbeCoull/prism-q/commit/d3b0692583bb6bb8a977253ea51cf13735db4f16))
- **mps:** Read damping probabilities at the canonical center (#721)([e38b038](https://github.com/AbeCoull/prism-q/commit/e38b038ed59fdda6c44081b4137d55ec3b444fd3))

### Refactor

- **backend:** Deduplicate tensor linalg, GPU kernels, and real ops (#860)([546194a](https://github.com/AbeCoull/prism-q/commit/546194a1becbca57a14dfd052b1920f1b02c6791))
- **sim:** Unify Auto routing waterfall and sync documentation (#857)([36b79a3](https://github.com/AbeCoull/prism-q/commit/36b79a3cb2b9269b1c23bc627bbba931dcab02f3))
- **circuit:** Group openqasm, fusion, render, and replay submodules (#839)([49b2ce8](https://github.com/AbeCoull/prism-q/commit/49b2ce8092cbbee97cd2aeb288d7149b3412d903))
- **engines:** Split large engine and QEC mod.rs files and bundle high arity args (#840)([192584b](https://github.com/AbeCoull/prism-q/commit/192584b2b1a485b6a7b7e7f42341ff1c00fbd539))
- **backend:** Split large backend and gate mod.rs files and bundle high arity args (#841)([5e9eddb](https://github.com/AbeCoull/prism-q/commit/5e9eddb6dd3b072c6fa6903d59dcdc2317713a4f))
- **backend:** Decompose mod.rs and replace probes with BackendCapabilities (#838)([5963c73](https://github.com/AbeCoull/prism-q/commit/5963c73d476e7e5bae443c38aedcb78fcf42fd74))
- **tests:** Split large unit test monoliths into topic modules (#842)([dfaaac1](https://github.com/AbeCoull/prism-q/commit/dfaaac144424727fd787c4619d6b139c9d1aa51c))
- **sim:** Unify terminal routing between plan and execution (#815)([e271de1](https://github.com/AbeCoull/prism-q/commit/e271de1246d8a38073131aa13efcc681bcb1e72d))
- **sim:** Move remaining simulation engines into src/engines (#814)([411da6f](https://github.com/AbeCoull/prism-q/commit/411da6f74ad832fa38ebd9d61b3c761b32e9345a))
- **sim:** Extract standalone simulation engines into src/engines (#813)([267dfce](https://github.com/AbeCoull/prism-q/commit/267dfce87aa24d7425c6c3b9197c0dbb5f57d093))
- Enforce src layer DAG and extract tools workspace crate (#811)([903564b](https://github.com/AbeCoull/prism-q/commit/903564baeb3482e647dc8fc5f7c99b2de1fb47bf))
- Decouple circuit, gpu, and limits modules into a layered DAG (#810)([fdbf46f](https://github.com/AbeCoull/prism-q/commit/fdbf46f506f0232f3a055edfe180c6ac09d92adb))
- Decouple backend modules from sim internals (#809)([0f82305](https://github.com/AbeCoull/prism-q/commit/0f8230534e9bbf0595666e3ab3f7a8dbd14c28aa))
- Extract leaf modules to break core src dependency cycles (#808)([463c300](https://github.com/AbeCoull/prism-q/commit/463c3007790a982b1c4823c493b57eb092258907))
- Split QFT, trajectory, and MPS monoliths with Kani/Miri proofs (#779)([3f12ff2](https://github.com/AbeCoull/prism-q/commit/3f12ff2b243a6cd7adb7abca29f68027cc5daa02))

### Testing

- **validation:** Expand fuzzing, Kani proofs, and contract fixes (#790)([fbd270e](https://github.com/AbeCoull/prism-q/commit/fbd270eab6a158bae05a479d089e17097a0134bb))
- Consolidate cap binaries, stats helpers, and GPU skip guards (#774)([a0e2e4b](https://github.com/AbeCoull/prism-q/commit/a0e2e4beaad54632c38999422af7bb7391f64a12))
- **validation:** Add QASM roundtrip fuzzer and index proofs (#759)([b7a9126](https://github.com/AbeCoull/prism-q/commit/b7a9126cb1133ad29273ab890ac8d24046dac870))
- **validation:** Add QEC, wide, and gradient fuzzing plus Kani proofs (#756)([87d53a7](https://github.com/AbeCoull/prism-q/commit/87d53a7f49ed256c8badc71123067858f2dab210))
- **fuzz:** Expand simulate stage 2 across backends, noise, and oracles (#739)([6bc2f60](https://github.com/AbeCoull/prism-q/commit/6bc2f60bd0ebd2e52bf5a35bc5959f958ac89585))
- **sim:** Add plan contract matrix across backends and queries (#738)([059dc54](https://github.com/AbeCoull/prism-q/commit/059dc542647d0e87609b7b1e167717c6ac554e0b))
- **kani:** Pin shift widths for factored probabilities and QFT (#736)([c2c78ad](https://github.com/AbeCoull/prism-q/commit/c2c78ad9a2bf1b8484fe992583acf60d6e011cd3))
- **clifford:** Enumerate Pauli sign rules on every SIMD tier (#712)([1d6f3ee](https://github.com/AbeCoull/prism-q/commit/1d6f3ee7c7341687298c834f5d1921d198ced87c))
- **fuzz:** Drive simulate through a seeded differential harness (#709)([1f4b337](https://github.com/AbeCoull/prism-q/commit/1f4b3374f81a20fe7645637ad8b1dd26b5dae467))
## [py-v0.39.0] - 2026-11-23

### Miscellaneous

- **python:** Release 0.39.0([1b2c688](https://github.com/AbeCoull/prism-q/commit/1b2c6886bbc8190d0bc9ac0f80240b08cf9009e7))
## [0.39.0] - 2026-11-23

### Benchmarks

- **comparison:** Add a circuit zoo, scaling ladders and a new host run (#707)([9bf424d](https://github.com/AbeCoull/prism-q/commit/9bf424dee487cf5f38a369e8da7a59984b661e53))
- **gpu:** Route the device sampler rows to the device (#676)([5aa8fb5](https://github.com/AbeCoull/prism-q/commit/5aa8fb5f6adc682e0fd9dd287b489f9b49dd338c))
- **stabilizer:** Census the canonical merge and a cut in two (#661)([fecee4e](https://github.com/AbeCoull/prism-q/commit/fecee4ee59d797b066049cf90015497a225ceb5b))
- **qec:** Time parse, compile and first shot of a surface memory (#650)([1309219](https://github.com/AbeCoull/prism-q/commit/130921909d34b16b729387630dacf1bac7a83d78))
- Let the interleaved runner compare two binaries (#649)([1ae970f](https://github.com/AbeCoull/prism-q/commit/1ae970fe2d5982aff9a5cd8485f6dcce89fd9a0a))
- **clifford-t:** Price the register against the statevector (#647)([72a9b0a](https://github.com/AbeCoull/prism-q/commit/72a9b0aa614d25f8721f7fd66b6e6668a0dd70e3))
- Fix bench tooling and comparison peers, restyle the docs (#644)([3e7a245](https://github.com/AbeCoull/prism-q/commit/3e7a24575aa06e75a9a12d306cee4a0b0d73745c))
- **stabilizer-rank:** Add scrambled Clifford+T rows (#640)([085b570](https://github.com/AbeCoull/prism-q/commit/085b5707691bd56afb729fa6c1e086f7c42fa8d6))
- **stab:** Add depth-50 and depth-100 random pair rows (#638)([634303a](https://github.com/AbeCoull/prism-q/commit/634303a140ff613022f251721b3204157672ec36))

### Bug Fixes

- **gpu:** Load NVRTC from a CUDA 13 toolkit as well as CUDA 12 (#679)([9b02976](https://github.com/AbeCoull/prism-q/commit/9b029764f6eba4c6913bce2ff8f9d9220f68c329))
- **gpu:** Read device count table slot states with acquire (#671)([9046ee2](https://github.com/AbeCoull/prism-q/commit/9046ee27bbc29d2307626feb1c0d307ef8b39a0a))
- Make documented panics match circuit and gate behaviour (#668)([2896099](https://github.com/AbeCoull/prism-q/commit/2896099df33ad1e6beba64e7d06c4ab58e97c635))
- Break count ties in circuit summaries, shot display and SVG legend (#657)([fb8fe51](https://github.com/AbeCoull/prism-q/commit/fb8fe51b897f8d91ba4112973f17d339f055633d))
- **fusion:** Split BatchPhase before refusing a fused stream (#653)([b7d32f2](https://github.com/AbeCoull/prism-q/commit/b7d32f26a48a418f18501aae5a4d7b3af3bc121d))
- **sim:** Route wide Clifford+T shots off a register that cannot fit (#641)([7ac00ea](https://github.com/AbeCoull/prism-q/commit/7ac00ea85abe5c7bf223f553f5226b1f0ad83843))

### CI

- **bench:** Gate the SPP engine at 10 qubits (#684)([9d4ac82](https://github.com/AbeCoull/prism-q/commit/9d4ac82cc231f861e830610fa85e4e124c2a9f26))
- Require a breaking title for compatibility entries (#683)([1bd6af4](https://github.com/AbeCoull/prism-q/commit/1bd6af4665479b8f86426d9a89bda05c3ad6dfab))
- Drop scheduled runs of fuzz, mutation and bench smoke jobs (#666)([df8e864](https://github.com/AbeCoull/prism-q/commit/df8e864c6090ab70f03d7ef700d290afb3fd3bbb))
- **bench:** Gate every simulation path in the CI row set (#637)([2627e6a](https://github.com/AbeCoull/prism-q/commit/2627e6abc8f395da903bd0c1489941b83c262aa0))

### Documentation

- **architecture:** Describe kernel traversals on threading page (#701)([f4e4dac](https://github.com/AbeCoull/prism-q/commit/f4e4daccd17b9b7d7148844ea12729a9e155c83d))
- Merge the benchmark pages into one Performance page (#643)([47dc93f](https://github.com/AbeCoull/prism-q/commit/47dc93f4677c3ce27baaf0223d36671cb70a60ca))

### Features

- Fill OpenQASM gaps and extend pulse compilation (#708)([5cdd368](https://github.com/AbeCoull/prism-q/commit/5cdd36862d22502090089813b95f7e38398656f1))
- **sim:** Return Clifford+T probabilities up to a 24 qubit register (#681) (**BREAKING**)([fdeb283](https://github.com/AbeCoull/prism-q/commit/fdeb2838a0f54cb11204015dad979eafc2db308c))
- **tn:** Reduced density matrices over several qubits (#667)([b127ebb](https://github.com/AbeCoull/prism-q/commit/b127ebbe3980bd65875cd8c2a81fca2eb5c35a03))
- **mps:** Report a run that cut no weight as exact (#665)([d1009de](https://github.com/AbeCoull/prism-q/commit/d1009de60af27b6ba1758bddae04703cc5fd1221))
- **sim:** Draw Clifford register shots from a split register (#664) (**BREAKING**)([3fbc933](https://github.com/AbeCoull/prism-q/commit/3fbc933a120104892ec3e6b4b3da4caebf9524e5))
- **pulse:** Compile pulse schedules on transmons to gate unitaries (#646)([880647b](https://github.com/AbeCoull/prism-q/commit/880647b1d4ace92e7cd954ddca07c7bc8513a056))
- **qasm:** Fold durationof and resolve stretches in a fixed box (#636) (**BREAKING**)([3e9703b](https://github.com/AbeCoull/prism-q/commit/3e9703bf16cccdb3b383978a364f18192f05e650))

### Miscellaneous

- Release([d14f166](https://github.com/AbeCoull/prism-q/commit/d14f166aa150348f7d789a4bde1c7c5438947ff2))
- **release:** Stamp unreleased compatibility entries with the version (#686)([18aa407](https://github.com/AbeCoull/prism-q/commit/18aa40757d3c9fb32fc97d83dde74094ae2d1ccf))
- **deps:** Bump softprops/action-gh-release (#635)([2364858](https://github.com/AbeCoull/prism-q/commit/23648586af9401fe006deb117ba4b485fbe6a59f))

### Performance

- **gpu:** Keep the host sampler when shots outnumber the readback (#705)([b7928c7](https://github.com/AbeCoull/prism-q/commit/b7928c77f391bdd9eba1b2f01764ec881e6d738f))
- **gpu:** Square large probability readbacks into the pinned slots (#706)([075f0ae](https://github.com/AbeCoull/prism-q/commit/075f0aea0194ccc326965a62b5de4b29abb5254a))
- **mps:** Close observable windows from the sweeps' own products (#704)([ba12330](https://github.com/AbeCoull/prism-q/commit/ba12330458c54e38ef8c6e7759c19bc6f692f8fa))
- **compiled:** Fold route checks and keep one thread collapses serial (#703)([0ff2a0e](https://github.com/AbeCoull/prism-q/commit/0ff2a0e307336e6a7a41e193522f50455c3980f5))
- **spp:** Branch on PauliRot strings natively (#702)([96f39e2](https://github.com/AbeCoull/prism-q/commit/96f39e2a5100b8272f3d4d2a3062d3754f353c5b))
- **gpu:** Draw terminal shots and counts on the device (#700) (**BREAKING**)([2036e60](https://github.com/AbeCoull/prism-q/commit/2036e608f480e56b1244ebb154065c7bc4181bd6))
- **tn:** Price planner pairs from counts and cache slice choices (#697)([d560fb5](https://github.com/AbeCoull/prism-q/commit/d560fb5e77b36ebc661b1ffb6a2cfc6e12edcb6a))
- **compiled:** Scan only overlapping rows in weight minimization (#696)([abe9db7](https://github.com/AbeCoull/prism-q/commit/abe9db738a09d696b6a6ac2b115df5756b287ad9))
- **spd:** Branch on PauliRot strings natively (#698)([dd8be71](https://github.com/AbeCoull/prism-q/commit/dd8be713de9253e1a7402ee5154cc4d3f52f26b9))
- **gpu:** Stage large readbacks through pinned slots (#699)([b9c3fce](https://github.com/AbeCoull/prism-q/commit/b9c3fce7d32460857be4e8ccbf4a0f1876b2b569))
- **sim:** Hold Clifford register parts of up to 26 qubits whole (#690) (**BREAKING**)([4b26dc1](https://github.com/AbeCoull/prism-q/commit/4b26dc133764a189c4161412e73ab2a5dbe1fa27))
- **sim:** Read whole register parts out by a Walsh transform (#689) (**BREAKING**)([ad46811](https://github.com/AbeCoull/prism-q/commit/ad468115990f61272815c41b25984096b34faf6d))
- **gpu:** Cut launches and readbacks in noisy device trajectories (#688)([6ccb52b](https://github.com/AbeCoull/prism-q/commit/6ccb52b0860ce084821d724523ea3ad5103f0941))
- **sim:** Split statevector trajectories per shot up to 18 qubits (#687)([3f1f151](https://github.com/AbeCoull/prism-q/commit/3f1f151a7d642490e69c5216db8c36c14c14fe43))
- **backend:** Give MPS and small parallel statevectors the P cores (#682)([53241f9](https://github.com/AbeCoull/prism-q/commit/53241f9c105f3bb1221e1a0eaa70c00849bdfc79))
- **gpu:** Decide trajectory noise branches on the device (#680)([a4ba662](https://github.com/AbeCoull/prism-q/commit/a4ba6621a12dcc178434a1c8c7dd8f12b6fd4320))
- **sim:** Compute observable variance in one pass on the statevector (#678)([764cf02](https://github.com/AbeCoull/prism-q/commit/764cf023a7273512dfffc9fc96e3983c32ea9633))
- **gpu:** Run stabilizer circuits from 1000 qubits on the device (#677)([1568a14](https://github.com/AbeCoull/prism-q/commit/1568a145fbed9a895d18e5cda717bfe19b84cf2a))
- **gpu:** Draw device sampler random bits on the device (#675) (**BREAKING**)([5e450cb](https://github.com/AbeCoull/prism-q/commit/5e450cb37b4ab73730c9fe46145f71ed4551f153))
- **gpu:** Keep stabilizer measurement runs on the device (#674)([52931a1](https://github.com/AbeCoull/prism-q/commit/52931a15836120a274021fb859c727567cfe08fb))
- **gpu:** Decide statevector measurements on the device (#673)([dd6675e](https://github.com/AbeCoull/prism-q/commit/dd6675e672199c44b242c332d2af41102f54ea02))
- **stabilizer:** Keep the batch measurement index across collapses (#672)([a770e6f](https://github.com/AbeCoull/prism-q/commit/a770e6f951a2016426d1432e77e9c2e20b337216))
- **qec:** Cut the record route's compile walk and noise allocations (#670)([236b8db](https://github.com/AbeCoull/prism-q/commit/236b8dbce39ee53c92ff62616408b9266458a431))
- **qec:** Run the forced-zero reference on an inverse tableau (#662)([188a5e6](https://github.com/AbeCoull/prism-q/commit/188a5e67d6f53b81d8f98e11679732cc080d228d))
- **sim:** Fold the Clifford register table in contiguous runs (#660)([9874e7d](https://github.com/AbeCoull/prism-q/commit/9874e7d93c34998397a4bd94c5d5ec2edd5feafe))
- **sim:** Answer Clifford+T expectations from the register parts (#659)([4157908](https://github.com/AbeCoull/prism-q/commit/4157908a0a51685970f3865e81be5614ae9feabb))
- **sim:** Send shallow wide expectations above the cap to tensors (#656)([22859a9](https://github.com/AbeCoull/prism-q/commit/22859a9133301b5cbfd07f58650d8b35a53f11db))
- **qec:** Cut time to first shot on surface memory programs (#655)([f012c63](https://github.com/AbeCoull/prism-q/commit/f012c63ecbb78d8b414ac05e828f145ed7eeb322))
- **stabilizer:** Apply long Clifford runs on qubit columns (#654)([660b5e1](https://github.com/AbeCoull/prism-q/commit/660b5e1744924ea0e26dc013989bfb6fea232db9))
- **sim:** Route Clifford+T and dynamic shots by cost (#652) (**BREAKING**)([ffb4afb](https://github.com/AbeCoull/prism-q/commit/ffb4afbd7335ae520857d9f0b736c6b25a2bf2c5))
- Cut compiled sampler fixed costs and refit the tensor route (#651)([b229212](https://github.com/AbeCoull/prism-q/commit/b229212edc1a315c21ab51e42bf5ccc023213bea))
- **sim:** Reuse block states for wide terminal shots (#648)([e49743d](https://github.com/AbeCoull/prism-q/commit/e49743de2812c9208042b780d059eb0d96681133))
- **spd:** Branch on Rx and Ry natively, square the threshold test (#645)([1ee32ee](https://github.com/AbeCoull/prism-q/commit/1ee32ee850942d0316f96818b0c250ebd1b6dc61))
- **sim:** Read exact Clifford+T probabilities off the register (#642) (**BREAKING**)([6516a68](https://github.com/AbeCoull/prism-q/commit/6516a6869c0cd5b8eeb9b12669e5f026361aa598))

### Refactor

- Share noise, rowmul, factored and subcube kernels (#695)([7694f83](https://github.com/AbeCoull/prism-q/commit/7694f83de6e565be46687bb4c42d665c34d358cb))
- Share sim primitives and split statevector and SIMD kernels (#694)([165b498](https://github.com/AbeCoull/prism-q/commit/165b4988b72a2ecfbafc1336dc246f9611cf3e4b))
- Narrow backend, GPU and sampler internals to the crate (#693) (**BREAKING**)([c1e0889](https://github.com/AbeCoull/prism-q/commit/c1e0889eeff092e8c6d2a74e293a53d8860cd43e))
- Split sim, qec and backend modules and share kernels (#692)([9a00972](https://github.com/AbeCoull/prism-q/commit/9a00972e7ea7b93cbbcb809f7989437d803afdf3))
- Split oversized modules and share duplicated helpers (#691)([c6aa6f2](https://github.com/AbeCoull/prism-q/commit/c6aa6f270eb01be0f74298f37261423078cb439f))
- **python:** Drop the deprecated QEC class names (#685) (**BREAKING**)([3b7a401](https://github.com/AbeCoull/prism-q/commit/3b7a401391fca0b227c63e815a7bccf6475dfb77))

### Testing

- Make skips loud, share test helpers and fill coverage gaps (#663)([52df0ee](https://github.com/AbeCoull/prism-q/commit/52df0ee990eff860f97b555d5625338a34bbd9c5))
- **stabilizer:** Count Clifford register parts in the product gauge (#658)([a7dd8ff](https://github.com/AbeCoull/prism-q/commit/a7dd8ffdaa563ef5608cfb327723984a0ba386ca))
## [py-v0.38.0] - 2026-11-09

### Miscellaneous

- **python:** Release 0.38.0([f25dd45](https://github.com/AbeCoull/prism-q/commit/f25dd45b132d55ae7f2a6a15fc023c31c6224036))
## [0.38.0] - 2026-11-09

### Benchmarks

- **noise:** Add readout rows where a guard reads the measured bit (#629)([82c1298](https://github.com/AbeCoull/prism-q/commit/82c1298eabe572445abf39852eacfefd2aebb920))

### Bug Fixes

- **noise:** Flip readout error when the measurement writes the bit (#627) (**BREAKING**)([13f2c7f](https://github.com/AbeCoull/prism-q/commit/13f2c7f9388ce689f62046350c2d0aff6d8cdf1b))
- **qec:** Make detector-circuit M(p) flip only the record (#620)([d07aac4](https://github.com/AbeCoull/prism-q/commit/d07aac49a81a825cdf15e8487c35547afc00f43e))
- **compiled:** Order parity blocks by their first row (#616)([62d9885](https://github.com/AbeCoull/prism-q/commit/62d98857b613aad0b3e0dd081596ca1b0cb892b4))
- Decline runtime angle[n] and strip terminal measurements once (#615) (**BREAKING**)([5f54d17](https://github.com/AbeCoull/prism-q/commit/5f54d179586d751c61000e998367731a4f80bd1c))

### Documentation

- **bench:** State the planned peaks for tn/scalar_hea_l7 (#634)([d6fb429](https://github.com/AbeCoull/prism-q/commit/d6fb429790bbde8b0e46944a94f4c31dfa0df9af))
- Drop the comparison heatmap from the README (#633)([10ba814](https://github.com/AbeCoull/prism-q/commit/10ba81460f2810e3ae2cbe60f6d85e73e5fd7ec6))
- Shorten the README to the pitch, quick start and docs map (#630)([acea3aa](https://github.com/AbeCoull/prism-q/commit/acea3aae576ce758d7642a1215c3a62c353f454c))
- Show the project card in docs link previews (#623)([082ae80](https://github.com/AbeCoull/prism-q/commit/082ae80fd0d1bd4c8dcf3bbc483ce396a798c114))
- Correct stabilizer-rank routing and GPU density sizing (#610)([b5271c5](https://github.com/AbeCoull/prism-q/commit/b5271c5357e092f93e107e113ce3f743d975d421))
- Correct stale pages and consolidate overlapping guides (#609)([9bfee40](https://github.com/AbeCoull/prism-q/commit/9bfee40d998de42235490de473e55788554cc1d9))
- Split the Python guide and tighten prose across the book (#603)([faf8d3e](https://github.com/AbeCoull/prism-q/commit/faf8d3ed00e6519d7ef0907c6f633138e4ac7944))
- **comparison:** Shorten the comparison pages and make figures zoomable (#601)([e39552e](https://github.com/AbeCoull/prism-q/commit/e39552ef8a3dbc7257be91ebfbde57e3f90ddd6f))

### Features

- **qasm:** Private subroutine bits and bit registers read as values (#632)([e258b68](https://github.com/AbeCoull/prism-q/commit/e258b68921a543a4308fd8d2b5568facc4b5d068))
- **qasm:** Chain extern exceptions and build extern calls by hand (#631)([b6b3a16](https://github.com/AbeCoull/prism-q/commit/b6b3a16df40943dfbb9c0e46fbb3a269191a6d6d))
- **qasm:** Bind extern declarations to registered functions (#628)([9861619](https://github.com/AbeCoull/prism-q/commit/986161941dade8b0f2914d51dc07f230cd16650d))
- **qec:** Read flip probabilities on MPP, pair measurements and MPAD (#626)([a9a4e84](https://github.com/AbeCoull/prism-q/commit/a9a4e84aed0bf56f2c7e5817ac57c3962b03b247))
- **qasm:** Link affine input angles and take input values (#625) (**BREAKING**)([bd69fef](https://github.com/AbeCoull/prism-q/commit/bd69fef22e8369c569fa9a8e3f4f39586e7cd01a))
- **qasm:** Fold complex values and array slices (#624)([83886c0](https://github.com/AbeCoull/prism-q/commit/83886c06189165f62422d095a547c75285b48117))
- **python:** Take Parameters in Query.gradient (#622) (**BREAKING**)([bb77d8f](https://github.com/AbeCoull/prism-q/commit/bb77d8f888728eb33101a7d0e8dcc8fad3076c1a))
- **api:** Add gradients to PreparedCircuit and take PauliObservable (#613) (**BREAKING**)([d5d1939](https://github.com/AbeCoull/prism-q/commit/d5d19397467dabcd0b6e49eb18287b405adadfd9))
- **qec:** Read circuit files in the external detector-circuit format (#612)([e2983b1](https://github.com/AbeCoull/prism-q/commit/e2983b11a9bb0982f216f19ae2106bab49999c9b))
- **api:** Settle on one Python expectation terminal (#605) (**BREAKING**)([22e3d23](https://github.com/AbeCoull/prism-q/commit/22e3d232fa716183de4270ef878a38da35a1c076))
- **qasm:** Support break and continue in for loops, and end (#604)([d99abca](https://github.com/AbeCoull/prism-q/commit/d99abcafd09a48c3f71d41fbcaf973ae46d057e2))
- **comparison:** Add a cross-simulator benchmark matrix (#600)([a8f4dc7](https://github.com/AbeCoull/prism-q/commit/a8f4dc7bd3d4a5142c78560d024e7c83612462b9))
- **qasm:** Lower runtime subroutine values and returns (#599)([fc7e0c9](https://github.com/AbeCoull/prism-q/commit/fc7e0c96996590ccc69c1cd0fea7322365b9b9b7))
- **qasm:** Support static returns and qubit register parameters (#598)([d21b9c9](https://github.com/AbeCoull/prism-q/commit/d21b9c9ca89ea849f3565ddc6fd2a8357ec8246b))
- **docs:** Refine circuit diagrams and documentation theme (#597)([7986b7d](https://github.com/AbeCoull/prism-q/commit/7986b7d858d037b8243e48a6b1afcd302bc90d36))

### Miscellaneous

- Release([37a5bc6](https://github.com/AbeCoull/prism-q/commit/37a5bc609861d71c8bfb88cd40dc310acf033e8e))
- **bench:** Lower TN HEA cap and fix bench and bit-order docs (#621)([3bf1744](https://github.com/AbeCoull/prism-q/commit/3bf17447c5a9252168a31621a10b57139fd9d3a7))

### Performance

- **compiled:** Move component samplers into filtered parity blocks (#618)([edd93a5](https://github.com/AbeCoull/prism-q/commit/edd93a555e0d990e6431deb1452a86a592ffd129))
- **spd:** Hold Pauli terms inline instead of in heap words (#617)([5db9eb6](https://github.com/AbeCoull/prism-q/commit/5db9eb65f0bb7cbd978ba7695f9d27d7e98e1609))
- **qec:** Stream chunked heralds and records into the final buffers (#614)([608624b](https://github.com/AbeCoull/prism-q/commit/608624b7997fcaebf41e288aa3a7ec06183842e2))
- **compiled:** Skip untouched rows in the dense forward sweep (#611)([3e0228d](https://github.com/AbeCoull/prism-q/commit/3e0228d03f6eba84a05097d87b34821b41c82d4e))
- **compiled:** Cut allocation churn in the dense forward compile (#608)([94070ac](https://github.com/AbeCoull/prism-q/commit/94070acdcbbdf31cea88986ca9b60a034177c6ca))
- **spd:** Propagate a weighted observable as one Pauli sum (#607) (**BREAKING**)([02fbedb](https://github.com/AbeCoull/prism-q/commit/02fbedbbbe17897cd1d424c9bbf04dd22cbc8115))
- **spd:** Hold the weighted Pauli sum as a term list (#606)([44f9311](https://github.com/AbeCoull/prism-q/commit/44f9311a5695c800694e19214a70c4b1717c4efb))

### Refactor

- **sim:** Share masked-bit packing with terminal sampling (#619)([eb2eb87](https://github.com/AbeCoull/prism-q/commit/eb2eb879c9a18d02d7e3214c0373b02ae789bccb))
- **circuit:** Share matrix transpose helper (#602)([747c3c3](https://github.com/AbeCoull/prism-q/commit/747c3c3e269124e340bbd58266495ec0262ffdb5))
## [py-v0.37.0] - 2026-11-02

### Miscellaneous

- **python:** Release 0.37.0([bc065e3](https://github.com/AbeCoull/prism-q/commit/bc065e37c77e5d6e8189c7cfb9f6beac658375ad))
## [0.37.0] - 2026-11-02

### Benchmarks

- Cover the dense unitary and product expectation kernels (#564)([379f6cc](https://github.com/AbeCoull/prism-q/commit/379f6cc3610485e08ffce5458f1370b4ccde494a))

### Bug Fixes

- **qasm:** Bound parser stack and per-call copy cost (#594)([db5ce49](https://github.com/AbeCoull/prism-q/commit/db5ce49fbc59c0133b90ae811d4c9d2118fbc2be))
- **sim:** Check two-qubit Kraus support at routing (#583)([6da00e8](https://github.com/AbeCoull/prism-q/commit/6da00e8e6cbaf426cd544e087f724cd160675d6d))
- **qec:** Stop the Auto tensor-network fallback from slicing (#565)([5179390](https://github.com/AbeCoull/prism-q/commit/5179390163ccf47c9620b986df072b2b824b3cd5))
- **circuit:** Scope SVG styles to the rendered figure (#563)([aab6fdc](https://github.com/AbeCoull/prism-q/commit/aab6fdcd55a1dcc1056d36fdee410c792bb8a032))
- **sim:** Run explicit FactoredStabilizer whole on decomposable circuits (#568)([bfd8b23](https://github.com/AbeCoull/prism-q/commit/bfd8b23298c6742bfa91c00d9fd451fe88b35765))
- **bench:** Give the batch merges an identity and name non-conflicts (#570)([f954878](https://github.com/AbeCoull/prism-q/commit/f95487865aa7b97f86bf5cc8413b982e978bb19b))
- **bench:** Keep commit hooks off the batch merge commits (#562)([91513f0](https://github.com/AbeCoull/prism-q/commit/91513f0a5b5935243df520db8c03e0ec105ccc1f))
- **noise:** Count chain complex dimensions through resets (#556)([f1486c3](https://github.com/AbeCoull/prism-q/commit/f1486c3ad023d48bf62f75ae2d80d17a4f500d1b))
- **noise:** Clear reset qubits in the error chain complex walk (#555)([0993123](https://github.com/AbeCoull/prism-q/commit/0993123d36e91d2cb2a0f0dfde89ce12dd3c493f))
- **noise:** Reject guarded gates in the error chain complex (#552)([3675392](https://github.com/AbeCoull/prism-q/commit/367539266f351cf499607629eb7d42a3ce4c2616))
- **qec:** Let feed-forward read padded and erased records (#550)([92400fa](https://github.com/AbeCoull/prism-q/commit/92400fa63cbfd40b0cf4cf2397bd4e426bc013cf))
- **distributed:** Split MPI calls that exceed the int count limit (#543)([7adde35](https://github.com/AbeCoull/prism-q/commit/7adde35d0bacaff71711148223ac8df06a008d01))
- **gpu:** Split launches past grid y and widen stabilizer row offsets (#542)([f8d32c0](https://github.com/AbeCoull/prism-q/commit/f8d32c09f53d5c67622ee204c921e2d5a015d488))
- **sim:** Size detector chunks by the measurement record (#539)([8e58cb2](https://github.com/AbeCoull/prism-q/commit/8e58cb28d64d40262372f7d27cc0249d87a611c2))

### CI

- **coverage:** Free runner disk before the instrumented build (#591)([5b8d033](https://github.com/AbeCoull/prism-q/commit/5b8d033f99471ae6f8923ed7433baf02b505255e))
- **bench:** Settle the runner after the build before measuring (#590)([8257fcd](https://github.com/AbeCoull/prism-q/commit/8257fcdf2580817c6559a72cbce47bfbce708265))

### Documentation

- Add a public roadmap page (#592)([2b051a2](https://github.com/AbeCoull/prism-q/commit/2b051a2ab4c0ea9acc984cebcd8f7667729beea8))
- Correct the two-qubit Kraus, QFT and coverage notes (#584)([949ac65](https://github.com/AbeCoull/prism-q/commit/949ac65a4d7e707a446dac4a5b7b0acb06d07a04))
- **sim:** Say where a shot loop still resolves per shot (#585)([fab621c](https://github.com/AbeCoull/prism-q/commit/fab621c2faf4d9b1b7ffb880feaa58f869bbca61))
- **distributed:** Match the noisy-shot docs to the rank-order gather (#553)([c865656](https://github.com/AbeCoull/prism-q/commit/c8656563d921a46df23d95cc0b6ca966c84caebf))
- Lead the README with backend selection and fix drifted claims (#548)([c2aae71](https://github.com/AbeCoull/prism-q/commit/c2aae719d5c94cd0bc56dd581000272f8c746b79))
- **atlas:** Add an interactive statevector and fusion atlas (#546)([a97ac8a](https://github.com/AbeCoull/prism-q/commit/a97ac8af70655902bdad74b5826810667fd27fbb))

### Features

- **qasm:** Write classical bits and hold floats at IEEE widths (#596) (**BREAKING**)([7a0eadd](https://github.com/AbeCoull/prism-q/commit/7a0eadddfd3e644e990059f05cb06c83e2f55628))
- **qasm:** Fold classical values at their declared types (#595) (**BREAKING**)([78dcfe1](https://github.com/AbeCoull/prism-q/commit/78dcfe114284a069e96bebce6e60e24e3ec60ed2))
- **qasm:** Parse names, pragmas, calibration and bit initializers (#593)([1e8ee97](https://github.com/AbeCoull/prism-q/commit/1e8ee978b1da82fe6ca1dea77dea4b5cb18c8a18))
- **sim:** Carry leakage and drift across dynamic program blocks (#582)([a33eb8c](https://github.com/AbeCoull/prism-q/commit/a33eb8c625fbfc55dc3f161f7434ac227bab5231))
- **gpu:** Apply readout error on the device for noisy counts (#567)([b55badb](https://github.com/AbeCoull/prism-q/commit/b55badb2b4ad738f3e90245c6dd071ad1aa2297e))
- **sim:** Run noisy trajectories through dynamic programs (#569)([49ff3e4](https://github.com/AbeCoull/prism-q/commit/49ff3e463073b2b846326c0d871686a55d0314a6))
- **distributed:** Run noisy shots in lockstep across ranks (#549)([0060038](https://github.com/AbeCoull/prism-q/commit/006003879d3a7b117dfe174f50673398b0b2d974))
- **simd:** Port the remaining AVX2 kernels to AVX-512 (#545)([07acc59](https://github.com/AbeCoull/prism-q/commit/07acc59bf9aba08b706bcc85efed35e0c456bb12))
- **simd:** Add an opt-in AVX-512 stabilizer row kernel (#544) (**BREAKING**)([44ac7c4](https://github.com/AbeCoull/prism-q/commit/44ac7c43fad44eac1d5ace24b4ada466a3abaabd))

### Miscellaneous

- Release([c205beb](https://github.com/AbeCoull/prism-q/commit/c205beb1bef227c2a22cc250b0403aa920c44b10))
- **bench:** Measure several changes per build or per A/B (#560)([d4ef83f](https://github.com/AbeCoull/prism-q/commit/d4ef83fe0c7e322a5201cc56bc50d35f5cd2bea9))
- **scripts:** Add a pre-PR check runner keyed on the branch diff (#561)([602d42d](https://github.com/AbeCoull/prism-q/commit/602d42d6dd1a20f9430dc9783bd3dcd08428923a))
- **bench:** Retry RERUN queue steps against their cached binaries (#559)([09a669b](https://github.com/AbeCoull/prism-q/commit/09a669b29077d6416c40005f6568f74dae6ccc5f))
- **crate:** Ship only the docs pages rustdoc includes (#547)([198d658](https://github.com/AbeCoull/prism-q/commit/198d6581219cc28c13ba59ddcfabddf5cf98abe4))

### Performance

- **sim:** Build multinomial counts outcomes on the pool (#588)([ca9df32](https://github.com/AbeCoull/prism-q/commit/ca9df32191132e677a0156f7808a31f8144afba6))
- **tn:** Pop exact planner pairs from per-size stacks (#589)([b44894d](https://github.com/AbeCoull/prism-q/commit/b44894d1a9a31e832e33c85905a0c893abcc1f89))
- **sim:** Walk the no-jump state damping shots share once (#587)([46c47f9](https://github.com/AbeCoull/prism-q/commit/46c47f95dd131dae9853020d1baa06a5ac8ee91f))
- **sim:** Walk only paired amplitudes in Clifford register gates (#572)([f2dc160](https://github.com/AbeCoull/prism-q/commit/f2dc160b26192932e3fb7810ac79a5233e305b1c))
- **sv:** Load AVX-512 radix-4 twiddle quads as vectors (#571)([8430ad0](https://github.com/AbeCoull/prism-q/commit/8430ad0bb3b228ef6af0ced781db62a106ca205a))
- **sim:** Keep small states and shot buffers off the Rayon pool (#573)([a68a7c0](https://github.com/AbeCoull/prism-q/commit/a68a7c0bce385435cf77326d6604d622a45e87f6))
- **sim:** Damp the excited half in the pass that reads P(1) (#574)([fbb5600](https://github.com/AbeCoull/prism-q/commit/fbb56006ae4e9ad09d568f0db5a5e542292c72f9))
- **mps:** Contract observable environments as matrix products (#575)([40fcdd8](https://github.com/AbeCoull/prism-q/commit/40fcdd8b9f7ac503ef4c95739f4ef21bdd2e53bb))
- **sim:** Split dense forward compile collapses across the pool (#576)([e9472c6](https://github.com/AbeCoull/prism-q/commit/e9472c6a4a56f924f2d289961adc68154118e990))
- **qec:** Cut copies and allocations from the surface-code compile (#577)([9d2d965](https://github.com/AbeCoull/prism-q/commit/9d2d965d5e84d5ead8716d284d4c69848c194994))
- **dm:** Skip the unit entry classes of the Rzz sandwich (#578)([e6b72da](https://github.com/AbeCoull/prism-q/commit/e6b72da96538fef7ab9b3e2e55680fa4db6df101))
- **dm:** Fold Pauli expectation rows across Rayon jobs (#579)([3474417](https://github.com/AbeCoull/prism-q/commit/3474417fbe1885daeff2900cd2dce7e7eddd01b6))
- **mps:** Take the gauge center from bond 128 rather than 16 (#580)([aa02c22](https://github.com/AbeCoull/prism-q/commit/aa02c224b973a5c94e73fd43d7b0862a636a6b25))
- **sim:** Compile noisy dynamic circuits with Pauli feed-forward (#581)([c48f2fc](https://github.com/AbeCoull/prism-q/commit/c48f2fced1d48ae2d5a9ba6df7a3116980c802ef))
- **dm:** Apply small one-qubit sandwiches in one blocked pass (#566)([a06c09e](https://github.com/AbeCoull/prism-q/commit/a06c09ee0165fb958313e72941b35898a3034704))
- **qec:** Decide small-unit noise misses from a dense rate array (#558)([c681c85](https://github.com/AbeCoull/prism-q/commit/c681c857bb684671e844d2f99c7ade662867c56c))
- **qec:** Walk parity events over their nonzero row words only (#557)([055fb59](https://github.com/AbeCoull/prism-q/commit/055fb59d765de6f96dfc0671ec94ba591301af6a))
- **qec:** Parse each REPEAT body once and replay its ops (#554)([a349be2](https://github.com/AbeCoull/prism-q/commit/a349be23a6df8467013a510ae8918e23b5ff5f54))
- **statevector:** Run parallel non-adjacent Fused2q on the pair loop (#541)([c83a3d2](https://github.com/AbeCoull/prism-q/commit/c83a3d234913a688927b0bb2b150d34d2538a085))
- **mps:** Read single-site densities from the center in two passes (#540)([4100ae1](https://github.com/AbeCoull/prism-q/commit/4100ae16943237ee0d037ce2ad0c5100fdaf711b))

### Testing

- **mps:** Take the Pauli reference sign from the ket index (#586)([5392c67](https://github.com/AbeCoull/prism-q/commit/5392c67733d625e853d15f384be6adc2db5fbd43))
- **routing:** Keep Auto off the tensor network on a wide QFT (#551)([abd5d98](https://github.com/AbeCoull/prism-q/commit/abd5d986572c384a64596cbd414ed86bba8cf356))
## [py-v0.36.0] - 2026-10-27

### Miscellaneous

- **python:** Release 0.36.0([afe53e6](https://github.com/AbeCoull/prism-q/commit/afe53e63120690720477fa18fbdf6c128101b2d4))
## [0.36.0] - 2026-10-27

### Benchmarks

- **interleave:** Stop early on settled verdicts, weigh wide controls (#509)([1453835](https://github.com/AbeCoull/prism-q/commit/145383587d8623f6ad3c81c72ed1eed74f78be03))
- **queue:** Mark a measurement in progress with a host-wide file (#507)([5edfdcb](https://github.com/AbeCoull/prism-q/commit/5edfdcb6e5665a0f3d7fe0f2d274489cbb5bf99d))
- Add an interleaved same-binary A/B runner (#481)([87ad6d3](https://github.com/AbeCoull/prism-q/commit/87ad6d3a8853e294556207f40f7e325ddd9d94a3))
- **statevector:** Count sweep passes against a tile lower bound (#473)([1dc8785](https://github.com/AbeCoull/prism-q/commit/1dc8785f6fba693117442f9cf3ee1751237809a2))
- **gpu:** Add throughput, floor and pass-census rows (#472)([a4ac5a8](https://github.com/AbeCoull/prism-q/commit/a4ac5a899ee85b9f618fd475738aad90831f466b))

### Bug Fixes

- **qasm:** Bound nesting, expansion work and declared widths (#528)([1c05767](https://github.com/AbeCoull/prism-q/commit/1c0576785adab84c5276b11f4c014c1a42ea2662))
- **noise:** Validate the model before building the error chain complex (#538)([72d0fc5](https://github.com/AbeCoull/prism-q/commit/72d0fc59a92b16900ac19bf087fb44403801f3ad))
- **statevector:** Fold repeated targets and split Multi2q tiers (#529)([f80478c](https://github.com/AbeCoull/prism-q/commit/f80478c1197e39185fa2d1571b7ca5ea643edad6))
- **qec:** Skip empty REPEAT blocks and accept instruction tags (#530)([d1c4b50](https://github.com/AbeCoull/prism-q/commit/d1c4b501c1270b1aff95791143eae86a40bbb1b2))
- **stabilizer:** Reject a save point on the sparse bulk path (#531)([6f25ec4](https://github.com/AbeCoull/prism-q/commit/6f25ec4d0378856fa3f3179ec545a3f4b697fbda))
- **qasm:** Fix shadowing, int wrap, wide conditions and ctrl gphase (#527)([5f9e2e9](https://github.com/AbeCoull/prism-q/commit/5f9e2e9ca741890f1b37bf409356876e161336fe))
- **mps:** Normalize measurement weights after truncation (#526)([32df922](https://github.com/AbeCoull/prism-q/commit/32df9224da9a194ddc0f8840fc3481fa5b2a1fd3))
- **sim:** Keep per-record reference bits, validate compile_forward (#525)([bf4afcf](https://github.com/AbeCoull/prism-q/commit/bf4afcf0d56b5a91e81343ca8361cb4af73b48da))
- **noise:** Fire noise on measurement and barrier slots (#524)([17a9a90](https://github.com/AbeCoull/prism-q/commit/17a9a90867e981396cf41427e55b7545a66f6bb8))
- **python:** Release the GIL in run_qasm (#532)([14c8e48](https://github.com/AbeCoull/prism-q/commit/14c8e487d5a9fb8a08880e38b9ab83f057433b90))
- **distributed:** Keep batched 2q order through a relabeled map (#515)([43fc7a6](https://github.com/AbeCoull/prism-q/commit/43fc7a67f50812fe4cb1adf40da317ee3ad59f84))
- **mps:** Report the bond on the decomposed route (#513)([384ed87](https://github.com/AbeCoull/prism-q/commit/384ed8766b9d3bf9f4ba5f4306848bec8b412384))
- **qec:** Keep QecOp::Tick at its discriminant and format a test (#506)([538f8e2](https://github.com/AbeCoull/prism-q/commit/538f8e2418d6a384b60b7218f36bc1638a3334ca))
- Dropped MultiFused targets and inaccurate faer SVDs (#476)([e5fd0b2](https://github.com/AbeCoull/prism-q/commit/e5fd0b20c92a1919ad3da09ec8db1ff9d655c455))
- Identity terms on the tensor route and tiny noise rates (#471)([73fd2fc](https://github.com/AbeCoull/prism-q/commit/73fd2fc7c18a7b663617e9a3237277d07b7c5b44))

### CI

- **bench:** Wait for the runner to settle before the gate measures (#516)([76b1340](https://github.com/AbeCoull/prism-q/commit/76b13404c1e8c81cfff0e0e7665ecbe3f54e8fc5))
- Gate instruction counts under callgrind with iai-callgrind (#508)([4ff648b](https://github.com/AbeCoull/prism-q/commit/4ff648bfbece15e69630eef0726db1fea2616a8f))
- **kani:** Give each heavy word harness its own runner (#502)([6f0fe01](https://github.com/AbeCoull/prism-q/commit/6f0fe01c6232853ed904a182ff1b9d06ea098d7f))
- Key nightly caches on the pinned toolchain (#492)([b37f8af](https://github.com/AbeCoull/prism-q/commit/b37f8af95cc74a06420810f4fc55134fd8e453c6))
- Share setup, gate on one result job, trim cache use (#491)([a72456c](https://github.com/AbeCoull/prism-q/commit/a72456cd1e0dfce539fb8b0dbd08315a0585f094))
- Run layered_mixed_14q in the lowered threshold lane (#482)([4d5fbc0](https://github.com/AbeCoull/prism-q/commit/4d5fbc0025282a1b4f2e374494ce8023a6665dfb))

### Documentation

- **dispatch:** Name the bench rows that bracket each threshold (#519)([440d516](https://github.com/AbeCoull/prism-q/commit/440d516b1aa5713c74747bb2b01a6c23defd46e4))

### Features

- **qec:** Measure detectors against the noiseless reference run (#523) (**BREAKING**)([078daa0](https://github.com/AbeCoull/prism-q/commit/078daa0926f7cd3fbc9a39db13a84504042eb55a))
- **qec:** Sample Pauli feed-forward on the compiled path (#511)([cc0a689](https://github.com/AbeCoull/prism-q/commit/cc0a6897fbf2dede5a8ca0bb557bb40dba747118))
- **distributed:** Answer reduced density matrices on the sharded state (#512)([0b7e6f0](https://github.com/AbeCoull/prism-q/commit/0b7e6f082e96b02767fcd6d11ad4354a0bb57315))
- **qec:** Cover the remaining QEC text instructions (#505)([8229d04](https://github.com/AbeCoull/prism-q/commit/8229d040c58c846e08d06ba67e1138fad866033e))
- **circuit:** Add a Trotter and Suzuki product-formula builder (#503)([d07cc03](https://github.com/AbeCoull/prism-q/commit/d07cc03c7c3a4ec5ca7c877b4b288c3c8be280b8))
- **noise:** Give guarded bodies their own noise slots (#499)([a4e1fe7](https://github.com/AbeCoull/prism-q/commit/a4e1fe709812e9afdd3966bca299015a79ebd31a))
- **backend:** Answer Schmidt values and entropy on the factored backend (#496)([831cc9d](https://github.com/AbeCoull/prism-q/commit/831cc9d07eb071d350b07e9add84b23cfc70f0b8))
- **sim:** Expose terminal execution plans (#484)([51aae99](https://github.com/AbeCoull/prism-q/commit/51aae99e3070b25177497c14af4a9f882bc1145a))
- **limits:** Set memory caps per request or per process (#480)([a2c1f74](https://github.com/AbeCoull/prism-q/commit/a2c1f749e6e8d86f611a14a42bd22c0de327df5f))

### Miscellaneous

- Release([97bb5fc](https://github.com/AbeCoull/prism-q/commit/97bb5fcef9b38d16770ed64b89327e0e686119ba))
- **deps:** Bump pypa/gh-action-pypi-publish (#522)([0f490dc](https://github.com/AbeCoull/prism-q/commit/0f490dcacf83b9e7e11b8d1d30de900a4e37e8ba))
- **deps:** Bump dtolnay/rust-toolchain (#520)([5ddfc8b](https://github.com/AbeCoull/prism-q/commit/5ddfc8b5690dbbc29cfd8e980fae37874036d1ac))
- Fold a dead conformance skip and correct contributor docs (#497)([224aa6d](https://github.com/AbeCoull/prism-q/commit/224aa6d31a9aa13fd381684e82fe025086c1749c))

### Performance

- **stabilizer:** Keep factored clusters reduced through measurement (#533)([454ab22](https://github.com/AbeCoull/prism-q/commit/454ab22990a7e2d75dec4c12932d62d93b12dacc))
- **qec:** Draw split noise units once and postselect on words (#534)([635f508](https://github.com/AbeCoull/prism-q/commit/635f50800e94850389dea477673c71b11799e0a4))
- **sim:** Count packed shots in blocks and build flip tables lazily (#535)([172124a](https://github.com/AbeCoull/prism-q/commit/172124aa5c57c47369f6db1a63e7ce9c13cf936c))
- **qasm:** Share definitions with expansion parsers (#536)([4004b27](https://github.com/AbeCoull/prism-q/commit/4004b27d02b790ef1bf6c48bd43919bbbc76e7c6))
- **statevector:** Sweep Cu with a low control over contiguous slices (#537)([51cbfbe](https://github.com/AbeCoull/prism-q/commit/51cbfbeca88d733edeeddbb4ed9a0257e3e66967))
- **fusion:** Batch diagonals from fourteen qubits in default builds (#521)([bafc9dc](https://github.com/AbeCoull/prism-q/commit/bafc9dcb44714bdb2f378ad20798b26e02afce8a))
- **gpu:** Issue the dense 2q Kraus multiply in Gauss form by default (#518)([5d8fb3e](https://github.com/AbeCoull/prism-q/commit/5d8fb3eed18c6cf8b7e601eed7c423df04a7f7f3))
- **dispatch:** Run one factored stabilizer from 16 qubits (#514)([54c3112](https://github.com/AbeCoull/prism-q/commit/54c31127b088c2eaf6fa13e9e11e438301c4197b))
- **noise:** Lower the noise model once per trajectory run (#510)([a65e341](https://github.com/AbeCoull/prism-q/commit/a65e3410f7915c88ac544f58fae1c95a8b6b7fdb))
- **fusion:** Batch diagonals and rebatch from fourteen qubits (#501)([dd017e0](https://github.com/AbeCoull/prism-q/commit/dd017e0aedfe0e67ff0ff75ba6e17028cac618a0))
- **gpu:** Issue the dense 2q Kraus multiply in Gauss form (#500)([6202216](https://github.com/AbeCoull/prism-q/commit/620221625adc8b3cb660e335ee7ec12753938c32))
- **sim:** Branch SPD rotations in place instead of rebuilding the map (#498)([0075b29](https://github.com/AbeCoull/prism-q/commit/0075b29dc02183ac61317644809ac9a38eea6803))
- **gpu:** Issue the dense 4x4 multiply in Gauss form (#489)([f7bd82a](https://github.com/AbeCoull/prism-q/commit/f7bd82a0cd9fe19780aab64af04212b4383870c6))
- **fusion:** Absorb rotations around controlled matrices (#488)([6d1dfe8](https://github.com/AbeCoull/prism-q/commit/6d1dfe819474c8e739dc26773e0e4b607d051fbe))
- **fusion:** Rebatch one-qubit layers from sixteen qubits (#487)([6cae038](https://github.com/AbeCoull/prism-q/commit/6cae038d4a7651f5bc5ce8e2c9ed830da6b84523))
- **backend:** Execute mixed CPU tile schedules (#486)([bb81e14](https://github.com/AbeCoull/prism-q/commit/bb81e14d3cd66eded703da1f199275796fdef367))
- **gpu:** Apply consecutive tile diagonals in one register pass (#485)([e174295](https://github.com/AbeCoull/prism-q/commit/e1742951c061fa41fd5899bd781c169d1a79041b))
- **gpu:** Apply fused gate runs as mixed shared-memory tiles (#483)([a866a9d](https://github.com/AbeCoull/prism-q/commit/a866a9d1d29a17fb705c2b17f2a7c34138c367f3))
- **gpu:** Run QftBlock as shared-memory DIF passes on the device (#478)([7d03da2](https://github.com/AbeCoull/prism-q/commit/7d03da2cd65274a67ca8d26350d61f504e7f6ce4))
- **fusion:** Stage tiled batches past the last-level cache (#479)([019069a](https://github.com/AbeCoull/prism-q/commit/019069a5525197297d47b970bf6fe2ee719848bc))
- **gpu:** Route exact permutation and diagonal 2q matrices (#477)([f6aff4d](https://github.com/AbeCoull/prism-q/commit/f6aff4d9b41eb20f43206fa4d75c1a447a8c17f4))

### Refactor

- **test:** Move large inline test modules into sibling files (#517)([252cc2b](https://github.com/AbeCoull/prism-q/commit/252cc2b6c443b8fa35f4db20c8037085896dda8f))

### Testing

- **kani:** Prove the NEON rowmul word kernel on an ARM runner (#504)([e1d7aff](https://github.com/AbeCoull/prism-q/commit/e1d7aff0f385639e494277af064adb2fc43d36b7))
- **kani:** Prove the AVX2 rowmul word kernels against scalar (#495)([4b93089](https://github.com/AbeCoull/prism-q/commit/4b93089347654d7c620a9e4987479afc2e578dcb))
- **kani:** Check the AVX2 rowmul against the bitwise phase rule (#494)([6a011c2](https://github.com/AbeCoull/prism-q/commit/6a011c2c223134df80e3f9669afadfa6b0686520))
- Merge integration tests into one binary (#493)([7ef066d](https://github.com/AbeCoull/prism-q/commit/7ef066d9c0d48ed7f547f617949cc401ea8e46c8))
- Compare sparse instead of tensor network on 18q QFT (#490)([0ad1628](https://github.com/AbeCoull/prism-q/commit/0ad162866aa674416f27befe60957ca9d11363b5))
- Add a route ledger and lowered route thresholds (#474)([0d4e55e](https://github.com/AbeCoull/prism-q/commit/0d4e55e83a04d81e2d12aa8f70d03e0141c321a3))
- **bench:** Smoke-test and check the bench fixtures (#475)([ae12495](https://github.com/AbeCoull/prism-q/commit/ae12495f8b8914112fe0e44b56164dde76a98599))
## [py-v0.35.0] - 2026-10-12

### Miscellaneous

- **python:** Release 0.35.0([368c41b](https://github.com/AbeCoull/prism-q/commit/368c41b6cc8fd68b5e72695e698566789ccaeb71))
## [0.35.0] - 2026-10-12

### Benchmarks

- Cover factored sampling, sparse noise and the fstab floor (#439)([66db32a](https://github.com/AbeCoull/prism-q/commit/66db32a07be08828ac323f146647c1af1de0140d))

### Bug Fixes

- **noise:** Reject measured circuits in density-matrix expectations (#461)([740496f](https://github.com/AbeCoull/prism-q/commit/740496f1df363f1893fe85ee4f7544e5f6746c84))
- **sim:** Sample shots per shot after a reset on an entangled qubit (#453)([307d270](https://github.com/AbeCoull/prism-q/commit/307d2701f884aa940b3f99e4f499177ae162b8b1))
- Correct diagram layout and require_exact route checks (#444)([68d20ff](https://github.com/AbeCoull/prism-q/commit/68d20ff8f8b20f7342a5960d809ee48171244c89))
- **sim:** Unpack the decomposition tuple in the temporal prefix test (#443)([e0814b5](https://github.com/AbeCoull/prism-q/commit/e0814b5c46ebdc9e6bdb544aaf12d4771211fc95))
- **sim:** Correct sampling correlations and strengthen tests (#436)([02efbd3](https://github.com/AbeCoull/prism-q/commit/02efbd379e6acde1c8a70534b63603af1f987edd))

### CI

- **python:** Test the wheel on Python 3.14 and declare it (#467)([b93be31](https://github.com/AbeCoull/prism-q/commit/b93be316fbe3dc61e6dff34cde71b386b31558fb))
- Refresh action majors and pin release tool versions (#468)([ed28bd1](https://github.com/AbeCoull/prism-q/commit/ed28bd153ae9ec2a35dd0eb984866671330d5085))

### Documentation

- Correct stale capability text and plan distributed noisy shots (#463)([4dd71b3](https://github.com/AbeCoull/prism-q/commit/4dd71b3e3e636489250d61ef749c9401b2f1f338))
- Add tutorials, example programs and a drawing guide (#452)([0a6d33a](https://github.com/AbeCoull/prism-q/commit/0a6d33aacbe34c6a0c0b3f84825de2f70a990342))

### Features

- **python:** Align names with Rust and require a parity decision (#455) (**BREAKING**)([ab280d1](https://github.com/AbeCoull/prism-q/commit/ab280d102fe6d1ef3cd4dd8bb48d8622034356c0))
- **noise:** Add leakage, quasi-static drift and scheduled idling (#451)([30c05c8](https://github.com/AbeCoull/prism-q/commit/30c05c8b671581d70428af1624c19c1f7a1d9387))
- **qec:** Add exact matching and BP+OSD decoders (#450)([5dbee10](https://github.com/AbeCoull/prism-q/commit/5dbee10d5d629d99d6621154dc0284d97982430a))
- **qec:** Add code generators, DEM text import and Pauli channels (#449) (**BREAKING**)([a12be4a](https://github.com/AbeCoull/prism-q/commit/a12be4a84d825386496c351427c05718d7f87079))
- Run while loops and runtime classical values per shot (#448)([e93c4c2](https://github.com/AbeCoull/prism-q/commit/e93c4c259759d1728090bdf5eeda5cae19c0e2fc))
- **python:** Close the main gaps between the Python and Rust APIs (#447)([2facc58](https://github.com/AbeCoull/prism-q/commit/2facc584d0ceea7fab54e8f37ddf445db5776fec))
- **gpu:** Ship CUDA support in the Linux and Windows wheels (#446)([07dfa01](https://github.com/AbeCoull/prism-q/commit/07dfa016f3722c7b537f390b56f7eba3008b1451))
- **qasm:** Accept timing, box, bit subroutines and classical arrays (#440)([a0b8ca0](https://github.com/AbeCoull/prism-q/commit/a0b8ca0e905b4865516185ae393cbb849afa368b))
- Extend Python APIs and accelerate noisy and compiled sampling (#435)([722df63](https://github.com/AbeCoull/prism-q/commit/722df6361435611d42092b94e526a945b6a202f1))

### Miscellaneous

- Release([79c4851](https://github.com/AbeCoull/prism-q/commit/79c4851f5a46ad38cfefb7c0e1fe087673c7c398))
- Raise the MSRV to 1.88 and pin the toolchain to 1.99.0 (#470) (**BREAKING**)([66c4abd](https://github.com/AbeCoull/prism-q/commit/66c4abd2ea65218549076c876b74250d3db936e1))
- **deps:** Refresh lockfiles and drop yanked versions (#469)([44d6cb8](https://github.com/AbeCoull/prism-q/commit/44d6cb8a74d0024c11e08c0dc92e7003605c0e50))

### Performance

- **statevector:** Run high QFT stages as gathered passes (#465)([87b6d32](https://github.com/AbeCoull/prism-q/commit/87b6d32ac8dad7376a1e2053ff4e52a89fb51e65))
- **sim:** Branch dynamic programs and sample terminal readouts (#464) (**BREAKING**)([ee8bdb1](https://github.com/AbeCoull/prism-q/commit/ee8bdb13cb46be41f05c1322999034ef52461e47))
- **statevector:** Gather high MultiFused targets into subcube tiles (#466)([b1cc3cf](https://github.com/AbeCoull/prism-q/commit/b1cc3cfda33790ad6d4c7cfc4f7b8c6105f4b07e))
- **dm:** Batch fused blocks on the density-matrix fused route (#462)([85fc820](https://github.com/AbeCoull/prism-q/commit/85fc820e03eb217a5016447877623190078d4bd3))
- **dm:** Fuse prepared circuits at the density-matrix buffer width (#460)([77d01b6](https://github.com/AbeCoull/prism-q/commit/77d01b6d90fa6523ce692d7514a6670b2c6f0dc9))
- **dm:** Fold pair and idle channels into the exact noisy walk (#459)([170272a](https://github.com/AbeCoull/prism-q/commit/170272a3106571cc4610742c8b09e23d8948ebb1))
- **fusion:** Route diagonal gates into DiagonalBatch (#457)([1360ea8](https://github.com/AbeCoull/prism-q/commit/1360ea8f9b9be510bbcc69f842864c1b882f0576))
- **qft:** Run QFTs that arrive as gates on the native FFT (#456)([edf8634](https://github.com/AbeCoull/prism-q/commit/edf8634d33b73931fc58e02b33fa78eb3c76aa28))
- **qec:** Keep QecProgram record and detector counts incremental (#454)([36626c0](https://github.com/AbeCoull/prism-q/commit/36626c07d1d0d73d2ac826a0d32130ecdae4284d))
- **sim:** Branch mid-circuit shots and draw sampled shots in blocks (#458) (**BREAKING**)([12c037f](https://github.com/AbeCoull/prism-q/commit/12c037f6a07df778bc1e6087e2e988df19b2de97))
- **qec:** Land parity noise on lazily zeroed detector rows (#441)([9a8bd4b](https://github.com/AbeCoull/prism-q/commit/9a8bd4bdd78a16304fae9dfe261d99f697d046cf))
- **gradient:** Schedule the adjoint sweep by commutation frontier (#437)([21492cc](https://github.com/AbeCoull/prism-q/commit/21492cccf6dfecbdd109b301617ebf985a38f642))
- **sim:** Reuse shot-invariant work in shot and trajectory loops (#438)([3d35bb3](https://github.com/AbeCoull/prism-q/commit/3d35bb37b98fc005c37b2b9d39a28f1c0b8e5836))
- **statevector:** Batch Pauli rotations into cache-tiled passes (#442)([ea147db](https://github.com/AbeCoull/prism-q/commit/ea147db91a0b11d85478a3f8f538ae7331d5cc26))
## [py-v0.34.0] - 2026-10-06

### Miscellaneous

- **python:** Release 0.34.0([006c345](https://github.com/AbeCoull/prism-q/commit/006c345dcaef7f12d06a1c78b58e2c0aebedb082))
## [0.34.0] - 2026-10-06

### Benchmarks

- **qec:** Time deep noiseless memories and pin their parities (#424)([70115e2](https://github.com/AbeCoull/prism-q/commit/70115e2001063dc4c655435f2ed9f97dc8b59245))
- Guard A/B runs against busy hosts and lane shifts (#384)([526ac06](https://github.com/AbeCoull/prism-q/commit/526ac06963c42e33a3e4c460cb5045c5df9741ad))
- Cut Criterion bootstrap resamples to 10,000 (#373)([0de0812](https://github.com/AbeCoull/prism-q/commit/0de08121e379754eff7aae11f3e0e6a600fa5fed))

### Bug Fixes

- **compiled:** Draw one sampler stream on every ISA (#422)([e1fedc1](https://github.com/AbeCoull/prism-q/commit/e1fedc1ab79d9f527097712db3edd3fa8adc64a6))
- **distributed:** Build MpiComm under Open MPI and test it on Linux (#413)([37266a0](https://github.com/AbeCoull/prism-q/commit/37266a01d8febf3a1af5fc62abf5f532bdfcedf8))
- **ci:** Clear a bench FAIL only on a valid confirming run (#410)([603b1eb](https://github.com/AbeCoull/prism-q/commit/603b1ebe6a9bf7e38b2aa53e16b73f9a5d5fa676))
- **compiled:** Count independent outcomes past rank 63 (#411)([8f94abb](https://github.com/AbeCoull/prism-q/commit/8f94abbc56ab70d5579559b333d2314f454e8bd0))
- **dm:** Drop noise that fires after a qubit's last measurement (#412)([1ed0181](https://github.com/AbeCoull/prism-q/commit/1ed018187b3801b7975fe07eec01c040bae33be9))
- **sim:** Hold every shot and count route to one sampling contract (#408)([a9b6e94](https://github.com/AbeCoull/prism-q/commit/a9b6e948ca755918c33494ef744b4a568925830c))
- **ci:** Run the MSRV check on the declared floor (#407)([ded5ed0](https://github.com/AbeCoull/prism-q/commit/ded5ed05854c8163c46c7287c76090991c4ff0d4))
- **compiled:** Keep reference bits and layout in detection events (#404)([35a54d5](https://github.com/AbeCoull/prism-q/commit/35a54d5b660d85a5852de25bcc53d34b327d48d9))
- **sim:** Key compiled Clifford counts by classical bit (#405)([5561619](https://github.com/AbeCoull/prism-q/commit/55616198c3100edf81c914192b556f481ffb85e9))
- **mps:** Recompute faer SVDs that return NaN singular vectors (#389)([7277175](https://github.com/AbeCoull/prism-q/commit/7277175ee47ef0dfe29077bef815a0ed3255834d))
- **sim:** Sample distributed start-state shots on the ranks (#383)([8df6dae](https://github.com/AbeCoull/prism-q/commit/8df6dae58febbd0975e5eba95300093b67fe4582))
- **fusion:** Keep multi-controlled phases out of diagonal batches (#374)([f8873b6](https://github.com/AbeCoull/prism-q/commit/f8873b69e7aa332f0f74a7a9e05e0b004a77e19b))
- **sparse:** Prune at roundoff scale so small amplitudes survive (#368)([6145e1d](https://github.com/AbeCoull/prism-q/commit/6145e1d0466c4e62973079a1693e861e8066314b))

### CI

- Check guide examples, semver, Windows and the Python stub (#377)([645cfce](https://github.com/AbeCoull/prism-q/commit/645cfce517078a155f875f3204f2e1d3a64d0a6c))
- **python:** Build a manylinux aarch64 wheel on a native ARM runner (#364)([d593d6c](https://github.com/AbeCoull/prism-q/commit/d593d6c0cb8bce22eaa4aeac183671cd46d0340c))

### Features

- **comparison:** Add a simulator comparison and reposition the docs (#426)([d102fa2](https://github.com/AbeCoull/prism-q/commit/d102fa2a3d65ce515b6f0890da372852b4b7d4b6))
- **py:** Pack QEC records to bytes and speed up result conversion (#417)([4ac3f8f](https://github.com/AbeCoull/prism-q/commit/4ac3f8f7dcc422d46b127d72f0a2471966995cfe))
- **python:** Hold a parsed PauliObservable across calls (#388)([94bb8d7](https://github.com/AbeCoull/prism-q/commit/94bb8d7cd049cb2908777bfcf245046392899bc5))

### Miscellaneous

- Release([7ba831c](https://github.com/AbeCoull/prism-q/commit/7ba831cfdb571467bf4556fd5521e1f3db58341c))
- **deps:** Bump pyo3 to 0.29.3 (#406)([b883ac8](https://github.com/AbeCoull/prism-q/commit/b883ac8a46f12a69f87a13e6e3cecf652ae99f19))

### Performance

- **qec:** Lower the deferred circuit to a 24-byte gate record (#434)([7f9ac2d](https://github.com/AbeCoull/prism-q/commit/7f9ac2d6c6c729a7f70ce54a232776cc2b49caca))
- **sim:** Compile forward measurements over live qubit slots (#433)([a707d72](https://github.com/AbeCoull/prism-q/commit/a707d72f75f9d1933d582286f88ae4ff7b1c068e))
- **qec:** Walk the parity compile in windows across the pool (#431)([17cf277](https://github.com/AbeCoull/prism-q/commit/17cf2775294dbc663c54b145386807e37075161e))
- **dm:** Set the noisy fold floor from the buffer's place in the cache (#428)([75028b5](https://github.com/AbeCoull/prism-q/commit/75028b566134f63ed2f733b55f6076b4ae5a7abb))
- **qec:** Walk the parity compile in output space (#429)([daf855e](https://github.com/AbeCoull/prism-q/commit/daf855ec1a8e040092678bc8bac5fc5a418084ee))
- **sv:** Leave the pool a tile per hardware thread (#430)([3d86626](https://github.com/AbeCoull/prism-q/commit/3d8662616ce06adda14ba111b92a86428f7bbb9f))
- **qec:** Compile noiseless record-free programs by the parity walk (#425)([fc75f00](https://github.com/AbeCoull/prism-q/commit/fc75f005f1365bc284edf487febd7becd84e9fa5))
- **backend:** Size tiles from the detected cache topology (#421)([ae9d1df](https://github.com/AbeCoull/prism-q/commit/ae9d1dfc5f811025dbb99e6ab0852025250f51d2))
- **qec:** Compile deep memories without records-by-aliases state (#420)([45e2968](https://github.com/AbeCoull/prism-q/commit/45e29684f47dab031b563c59504fb3c23b4c2d6f))
- **sv:** Fold the L3 MultiFused tier into shared passes past the cache (#418)([9335033](https://github.com/AbeCoull/prism-q/commit/933503369f5f1d0f5396e8daae07cd6a9ced29da))
- **sv:** Gather QFT twiddles per chunk and block the bit reversal (#419)([b924a0c](https://github.com/AbeCoull/prism-q/commit/b924a0cc29aa897c8390a7c4c98ce4429ad96917))
- **factored:** Split a measured or reset qubit out of its group (#414)([bba6797](https://github.com/AbeCoull/prism-q/commit/bba67977844bc9bb35aa2be6aa4974f60584fe05))
- **qec:** Draw QEC noise in fixed 8192-shot units (#416) (**BREAKING**)([dcd2621](https://github.com/AbeCoull/prism-q/commit/dcd2621f4cc286467ce957c6f7bcf77d8d8f7caf))
- **sim:** Build ShotsResult count keys in one reused buffer (#415)([7eaba6e](https://github.com/AbeCoull/prism-q/commit/7eaba6ead951651eb713a349f812735e38414b50))
- **qec:** Sample detector parities without dropped records (#409)([8c8165b](https://github.com/AbeCoull/prism-q/commit/8c8165bc3bfff31d494557246eda8b0f492b5504))
- **sim:** Count native samples from packed words (#403)([390edf0](https://github.com/AbeCoull/prism-q/commit/390edf0c3069f009b6d489e50ae6ebac5980d603))
- **dm:** Fold noisy 2q sweeps only where they beat native kernels (#400)([cc7f5e6](https://github.com/AbeCoull/prism-q/commit/cc7f5e6b5f015aefcb31ef6ec28758892dfe9996))
- **compiled:** Return deterministic counts without sampling (#401)([bb5488d](https://github.com/AbeCoull/prism-q/commit/bb5488d5242c3873a4b0439552c38ba6373f16e1))
- **factored:** Run batched 2q pairs in parallel on wide groups (#402)([42a7f3d](https://github.com/AbeCoull/prism-q/commit/42a7f3df43791ce12c18c8fb7bf058dcc7a51a11))
- **qasm:** Cut heap traffic from the parse path (#399)([2f35467](https://github.com/AbeCoull/prism-q/commit/2f35467f6c00eee5b36f676c1a1a093526daa1ff))
- **tn:** Contract expectations over the observable's light cone (#393)([cb76f42](https://github.com/AbeCoull/prism-q/commit/cb76f42ee2c27b9eb9d2a75d9fafb1c494d89f09))
- **sim:** Sample Clifford+T shots from a tableau and a T register (#398)([ec0f271](https://github.com/AbeCoull/prism-q/commit/ec0f271ec6d193e13e7c8e684dcf99197881b5f2))
- **sv:** Pack BatchRzz lookups by qubit set (#395)([f8b3165](https://github.com/AbeCoull/prism-q/commit/f8b3165fa631ece15532fda07b8ac465a0e03e45))
- **dm:** Fold one-qubit maps into the next two-qubit gate's sweep (#396)([2852b68](https://github.com/AbeCoull/prism-q/commit/2852b68550e8f16c01ac46e0be37cc135f9154af))
- **sim:** Route small-support circuits past the cap to the sparse map (#397)([9e02803](https://github.com/AbeCoull/prism-q/commit/9e028035286c83a350d929dd613e006bb496c2c8))
- **noise:** Stop routing noisy shots to the homological sampler (#390)([2078a05](https://github.com/AbeCoull/prism-q/commit/2078a05733aaee0f31ce9e817f98901d881f6e6f))
- **sim:** Sample a single Clifford shot through the compiled sampler (#391)([e4cb273](https://github.com/AbeCoull/prism-q/commit/e4cb273acd72c452b4444d1f5c2117c206e70ac3))
- **sim:** Route Clifford block circuits to the factored stabilizer (#385)([c16f998](https://github.com/AbeCoull/prism-q/commit/c16f998e2d4012646e3f3f1c5714b8e680e609c5))
- **gpu:** Take grouped observable moments on the device (#386)([1605820](https://github.com/AbeCoull/prism-q/commit/1605820f8ac58bdf2a3ce0744ace45e51057c054))
- **sim:** Branch Pauli trajectory groups off a noiseless checkpoint (#387)([01eebc8](https://github.com/AbeCoull/prism-q/commit/01eebc8d1b8b24952cb6f270aaa1ec65bce068cd))
- **tensornetwork:** Recycle replay buffers and group noisy shots (#370)([2cab1fd](https://github.com/AbeCoull/prism-q/commit/2cab1fd60fa2b0cf82e2b6c5d3e52d6cdbdc4406))
- **gpu:** Reduce Pauli masks that share an X part in one pass (#372)([21b9513](https://github.com/AbeCoull/prism-q/commit/21b951386a18c16626d157d72efb8eb5e23662f5))
- **statevector:** Zero the state in parallel on init (#369)([b2cba6e](https://github.com/AbeCoull/prism-q/commit/b2cba6e39bc432153f81d0d5a8fc93e370824095))
- **fusion:** Carry bare Cx and Swap gates in Multi2q tiles (#366)([f47ab35](https://github.com/AbeCoull/prism-q/commit/f47ab35c941378464675e1548c35aed514496f52))
- **statevector:** Skip Multi2q subcubes that gather as all zero (#367)([f88ac4c](https://github.com/AbeCoull/prism-q/commit/f88ac4c5016d801b42dee302e9287545c85ad8bb))
- **fusion:** Fill each Multi2q tile by scanning past misfit gates (#363)([ee6c156](https://github.com/AbeCoull/prism-q/commit/ee6c156a32a410ac3fbcf071bf9bf6c069c61f94))
- **fusion:** Fold trailing 1q runs back into their Fused2q (#362)([153f7bc](https://github.com/AbeCoull/prism-q/commit/153f7bccedd69663abbe37ae0dd050476f9fcb7b))
- **compiled:** Reuse measurement products and index tableau columns (#361)([750ffa0](https://github.com/AbeCoull/prism-q/commit/750ffa041eda7988adff4ad7b0004b845fce9d7b))

### Refactor

- **noise:** Remove the homological sampler (#392) (**BREAKING**)([2b86fd4](https://github.com/AbeCoull/prism-q/commit/2b86fd474eb611810b718c9b7fef88e205bcc2fb))
- **tensornetwork:** Share gate tensor and observable builders (#379)([3d44171](https://github.com/AbeCoull/prism-q/commit/3d4417143b7725e44ffa85d5d32bbaddbbd9f4a1))
- Dedupe Multi2q fusion bookkeeping and kernel tier sorting (#380)([d1d1c96](https://github.com/AbeCoull/prism-q/commit/d1d1c96b9bddb34e1f06ae50893d6c2730ab0be5))
- **gpu:** Share repeated device helpers and the Pauli finalize (#381)([107de68](https://github.com/AbeCoull/prism-q/commit/107de68529800bffdf4996e69bcdba2c43e04cdd))
- **api:** Close the surfaces a 1.0 tag would freeze (#376) (**BREAKING**)([e3bb845](https://github.com/AbeCoull/prism-q/commit/e3bb84532136c563f53acd8f032a6dae4e45cd6f))
- **gpu:** Fold duplicated launch glue into shared helpers (#378)([e8a508a](https://github.com/AbeCoull/prism-q/commit/e8a508a736e4b5478ce1bce001ffe9ce5e676caf))

### Testing

- **fuzz:** Fuzz fusion up to 18 qubits (#423)([3807663](https://github.com/AbeCoull/prism-q/commit/3807663dfa49ccefb70c64b1b63e5658296264fc))
- **gpu:** Fail the lib device tests when a GPU is required (#382)([c8390af](https://github.com/AbeCoull/prism-q/commit/c8390affc3680b27c3a5bf9cef45689e1eb3f81d))
- **fuzz:** Add cargo-fuzz targets for the QASM parser and fusion (#375)([dcfc1cc](https://github.com/AbeCoull/prism-q/commit/dcfc1cc1ee4f5bdeac56078f0169b84bb38b257f))
- Compare every backend against the statevector at 10 to 18 qubits (#365)([7a675e0](https://github.com/AbeCoull/prism-q/commit/7a675e029fdc77c4287bd813191992fe679af8f9))
## [py-v0.33.0] - 2026-09-24

### Miscellaneous

- **python:** Release 0.33.0([6958404](https://github.com/AbeCoull/prism-q/commit/695840414d71f62b68d420299638091e36364afe))
## [0.33.0] - 2026-09-24

### Benchmarks

- **auto:** Bracket Auto's routing constants with both arms (#331)([157fde3](https://github.com/AbeCoull/prism-q/commit/157fde3f43f36ba5f1fe6b13dfb91396c9a9e538))
- **ab:** Report a paired estimate beside the lane means (#321)([ab76ef0](https://github.com/AbeCoull/prism-q/commit/ab76ef0d37bc97261e889bd5c8797b2216f498f3))
- **driver:** Drop the duplicate classical_only row (#308)([19d0d7c](https://github.com/AbeCoull/prism-q/commit/19d0d7ca2af86e47ce97f5fdba45a556e6832f0a))

### Bug Fixes

- **sim:** Hand Auto marginals back when the Pauli sum outgrows it (#356)([a003f37](https://github.com/AbeCoull/prism-q/commit/a003f370851e8adecc14c4a8ba03278441bd2383))
- **circuit:** Print the truncation note when max_moments cuts a drawing (#345)([fac5795](https://github.com/AbeCoull/prism-q/commit/fac579587077ced7ef1d20a52fecf73c760b9634))
- **gates:** Compute the MultiFused diagonal flag instead of trusting it (#340) (**BREAKING**)([f8f395c](https://github.com/AbeCoull/prism-q/commit/f8f395ceb5b97060b037c94d2b7bee4b871daab7))
- **python:** Re-export run_batch and SaveSpec from the package (#341)([e689cbe](https://github.com/AbeCoull/prism-q/commit/e689cbef57a9b33e85dd1036904fe28531480e6f))
- **gates:** Correct three gate forms that lower or fuse wrongly (#330)([a22d964](https://github.com/AbeCoull/prism-q/commit/a22d96470fd87b378d646987eba02a7e3f1691ce))
- **config:** Warn and fall back on an unparseable environment knob (#306)([65adea2](https://github.com/AbeCoull/prism-q/commit/65adea25267faca379d5949e1fb2a8eaf92204a6))
- **qasm:** Export the sx family and round-trip generated programs (#305)([a1395f6](https://github.com/AbeCoull/prism-q/commit/a1395f6837c34453436906e76cd8299ed7fbaa93))
- **sim:** Exact bond-1 routes and analytic readout marginals (#301)([73f13ab](https://github.com/AbeCoull/prism-q/commit/73f13ab06f8913e55d72562f59ecbb2d325bad37))

### CI

- **bench:** Confirm a regression before it blocks the merge (#323)([951ce7e](https://github.com/AbeCoull/prism-q/commit/951ce7e490c90dce1dd3ebd55a993c1abfd35e1a))

### Documentation

- Cut docstrings that restate their items and fix wrong ones (#344)([3f2d933](https://github.com/AbeCoull/prism-q/commit/3f2d933c3f452c9b6f6780896267e55013d70cc4))
- Tighten the README and the book, and fix stale claims (#343)([6d3d375](https://github.com/AbeCoull/prism-q/commit/6d3d375b4662d36227a84238cfa8b37bbbd35199))
- Make three pages and a docstring agree with the code (#311)([142809c](https://github.com/AbeCoull/prism-q/commit/142809cd988c33396f288a354e3891aec8ab75bd))
- **qasm:** State the subset and decline timing by name (#316)([3812cf6](https://github.com/AbeCoull/prism-q/commit/3812cf6ad304d9c83c62cf67cb515f51cc87215c))
- Add an llms.txt index for the docs site (#298)([77d1d88](https://github.com/AbeCoull/prism-q/commit/77d1d88d5b23d7fbc1a420deb1f67d9ac8e524eb))

### Features

- **gates:** Carry a caller-supplied dense k-qubit unitary (#337)([66cb378](https://github.com/AbeCoull/prism-q/commit/66cb3780483c7784aaebba8c3db08d9f77927b6f))
- **backend:** Start the density matrix from a stored mixture (#334)([6c02b53](https://github.com/AbeCoull/prism-q/commit/6c02b53239e83530faea6d8ca6782fe104cacb5b))
- **noise:** Import a device calibration into a noise model (#333)([7527bf8](https://github.com/AbeCoull/prism-q/commit/7527bf88bf2e606d88af036603d0bb3669744ded))
- **stabilizer:** Import a tableau to resume a Clifford run (#335)([c2ab14c](https://github.com/AbeCoull/prism-q/commit/c2ab14cc42521d33c30cd909590a30c87e92ee8e))
- **sim:** Report the MPS peak bond and its cap (#336) (**BREAKING**)([0991adb](https://github.com/AbeCoull/prism-q/commit/0991adb30fe97770633038c7a2120412ceca06e6))
- **tn:** Slice or bound a contraction past the peak cap (#338)([95ead10](https://github.com/AbeCoull/prism-q/commit/95ead102527fa773f2943386e9adfe30dd871674))
- **circuit:** Record the state at a mid-circuit save point (#324)([c81c87d](https://github.com/AbeCoull/prism-q/commit/c81c87d331f16771e714d8c422d449982bc60080))
- **api:** Open the remaining public enums to new variants (#322)([d7c4b0e](https://github.com/AbeCoull/prism-q/commit/d7c4b0e9d9447938fe1b6fda96ae51001eb1656a))
- **noise:** Relax thermal qubits toward a configured steady state (#318)([4cc1b67](https://github.com/AbeCoull/prism-q/commit/4cc1b67a4abc88b8a6076b8e7af708a493762d5c))
- **qasm:** Accept a bare barrier across every declared qubit (#319)([81a88b1](https://github.com/AbeCoull/prism-q/commit/81a88b14cf667b200c8344127e56dbcbc488d21f))
- **python:** Overlap, shift gradients and reported expectations (#317)([4c35222](https://github.com/AbeCoull/prism-q/commit/4c3522299d87644da428570d4515532d11d114a4))
- **api:** Mark the growing public enums non_exhaustive (#309)([fbad70e](https://github.com/AbeCoull/prism-q/commit/fbad70e159bb6fcd911abf3620644d470eb8970d))
- **backend:** Reach the pair a two-qubit Kraus branch is drawn from (#302)([12f165c](https://github.com/AbeCoull/prism-q/commit/12f165cfb27188ce3066573cf2bbe162ff8993d4))

### Miscellaneous

- Release([525d4a0](https://github.com/AbeCoull/prism-q/commit/525d4a00b24bbe721f6b076cd5ca143509d6940f))

### Performance

- **sim:** Simulate each distinct Pauli error pattern once (#358) (**BREAKING**)([8382768](https://github.com/AbeCoull/prism-q/commit/8382768e268eb2f2ce9d75c6447320e0e0c20b47))
- **sim:** Rotate X and Y groups with in-place butterflies (#359)([84aee17](https://github.com/AbeCoull/prism-q/commit/84aee17386e71099a7914064b1565f42e5f53210))
- **sim:** Retune the batch split and the kernel parallel floor (#360)([219a00f](https://github.com/AbeCoull/prism-q/commit/219a00f94f7baae9c8f68933664749d57d1e8262))
- **sim:** Faster prepared sweeps, shift gradients and observables (#350)([569bcd2](https://github.com/AbeCoull/prism-q/commit/569bcd27f604208cb27f19bd861de80fc01261b4))
- **sim:** Split per-shot runs across cores below the parallel floor (#354)([3e1ac14](https://github.com/AbeCoull/prism-q/commit/3e1ac1496f25efa8d0b3df6ae0d700af682c301d))
- **sim:** Split small batches and shift gradients across cores (#342)([8f7b8e6](https://github.com/AbeCoull/prism-q/commit/8f7b8e61d9c62c382c3134d54674c982a748aa30))
- **auto:** Stop answering probabilities with the rank expansion (#339)([3f21c97](https://github.com/AbeCoull/prism-q/commit/3f21c97d9e3599c3686c3a2f823e6eb08cb24395))
- **statevector:** More of a wide layer per pass and cheaper 2q rows (#329)([79b3b70](https://github.com/AbeCoull/prism-q/commit/79b3b700355f6b11ce1b67ef43e77bcdbeec5a58))
- **mps:** Factorize wide gauge moves through a blocked Householder QR (#328)([a191930](https://github.com/AbeCoull/prism-q/commit/a1919300b65e6772bbdebc1bdef851e398b05b06))
- **factored:** Move merged tableau rows a word at a time (#327)([3df4ca9](https://github.com/AbeCoull/prism-q/commit/3df4ca9b8543b845dbbb2d739bdc3899dffb0a11))
- **statevector:** Fold the dense 2q cross terms into the FMA chains (#326)([9c2585b](https://github.com/AbeCoull/prism-q/commit/9c2585b8ca785a798dce608a9a0f0c4115c04fbf))
- **statevector:** Tile dense 2q batches by subcube, not by qubit index (#310)([2510172](https://github.com/AbeCoull/prism-q/commit/2510172778a878b5a986417afd9d8b1937b75295))
- **sim:** Route wide shallow Auto expectations through the tensor path (#307)([10f06b3](https://github.com/AbeCoull/prism-q/commit/10f06b31ef00299a0749a37e988967768c1b9adc))
- **gpu:** Reduce marginals on the device instead of reading back (#304)([be35cca](https://github.com/AbeCoull/prism-q/commit/be35cca9f0c12e1829a433bef5393cd8113267e5))
- **stabilizer:** Fuse CX chains and walk the index at a collapse (#303)([f541669](https://github.com/AbeCoull/prism-q/commit/f5416696c5fb4d2a391e1f2857548d3d235cf015))
- **factored-stabilizer:** Batch gate runs inside a cluster (#300)([aa6e71d](https://github.com/AbeCoull/prism-q/commit/aa6e71d37cc6c4e9809beb627c09c9a8a58d8c7c))
- **statevector:** Evaluate Pauli observables in place (#299)([c60da07](https://github.com/AbeCoull/prism-q/commit/c60da0767f612acb37b16faebc3fc8f20266d1e5))

### Refactor

- **qec:** Validate compiled QEC programs once (#346)([8a60f68](https://github.com/AbeCoull/prism-q/commit/8a60f68920b4ccffb322a8498cda890fce111e15))
- **sim:** Compile filtered blocks from one circuit partition (#347)([a5b4c6a](https://github.com/AbeCoull/prism-q/commit/a5b4c6a4695fb343fd84918d45f927a439585753))
- **sim:** Run the forward tableau pass on the backward kernels (#348)([f69e641](https://github.com/AbeCoull/prism-q/commit/f69e6419968c9b1007229ef77792a84a9107677b))
- **stabilizer:** Share the tableau-to-dense pipeline (#349)([39acc00](https://github.com/AbeCoull/prism-q/commit/39acc00b60c78d5cb3979eef7661dce96244e615))
- **sampler:** Drop the unreachable XOR DAG from shot sampling (#320)([96c8a85](https://github.com/AbeCoull/prism-q/commit/96c8a8590419b2f6ee9dd2d3263b9b4350444fc9))
## [py-v0.32.0] - 2026-09-16

### Miscellaneous

- **python:** Release 0.32.0([d804366](https://github.com/AbeCoull/prism-q/commit/d804366ae953bacee53fe7a964640233261f5d55))
## [0.32.0] - 2026-09-16

### Benchmarks

- Shorten the full A/B tier (#285)([18bd24e](https://github.com/AbeCoull/prism-q/commit/18bd24e232d77a764fbebd29a735c0d00b40d7f5))
- **distributed:** Add a timed real-rank arm to dist_mpi_check (#246)([53b45ae](https://github.com/AbeCoull/prism-q/commit/53b45ae7e7836cfb6e9e61d5b462c7b92a4fe70d))
- Add a light triage tier to bench_ab.sh (#233)([7e370ae](https://github.com/AbeCoull/prism-q/commit/7e370ae0242d54e19db9029d67784a20a5e5eb04))
- Drive two bench_driver groups through the backend they name (#223)([d22a038](https://github.com/AbeCoull/prism-q/commit/d22a0387ea7b9852ee8b587fbb054cd3feee904a))
- Price and trim an adjacent A/B before it runs (#221)([8a6f281](https://github.com/AbeCoull/prism-q/commit/8a6f28139d78c24e073c50b2ba9ee9f462ffd91a))

### Bug Fixes

- **gates:** Tighten the 1q matrix recognizer tolerance (#289)([1cfed30](https://github.com/AbeCoull/prism-q/commit/1cfed30d93dce3dca640b3f8e1eadf2f3c6d1fab))
- **qasm:** Honour gate modifiers on expanded gate bodies (#279)([0884343](https://github.com/AbeCoull/prism-q/commit/0884343deeee43724f58e1928b83d117cc07d8cc))
- **circuit:** Replay a pair Pauli rotation folded into a fused 4x4 (#283)([bdfb03e](https://github.com/AbeCoull/prism-q/commit/bdfb03e711baae1a9e515d4216be4c5dd57e8085))
- **mps:** Gauge threshold cuts by bond and route one-phase batches (#278)([3d26ba0](https://github.com/AbeCoull/prism-q/commit/3d26ba0146ef56d572217ec75522808ede0398b8))
- **mps:** Converge the Jacobi sweep on each pair's own norms (#277)([565b4ac](https://github.com/AbeCoull/prism-q/commit/565b4ac2962c62af34880e1e612943bf040cd09e))
- Four silent wrong answers in caps, readout, w_state and mcu (#273)([1d97463](https://github.com/AbeCoull/prism-q/commit/1d97463d6517cdbade2d435081762d7ef4313c7c))
- **mps:** Gauge the chain before a cut that can lose weight (#265)([85cdf2a](https://github.com/AbeCoull/prism-q/commit/85cdf2a1130a084dd4c865af7d8ce8905ea39b5a))
- **sim:** Match the unit probability route in the dispatch test (#256)([ba588ec](https://github.com/AbeCoull/prism-q/commit/ba588ec42ba99d0e32caf31f03c4df3373ea5811))
- **sparse:** Renormalize the state after a lossy prune (#248)([d99b451](https://github.com/AbeCoull/prism-q/commit/d99b451eda11429bb25efccb3348c3c5b31f0c3f))
- **mps:** Normalize the dense expansion of a truncated chain (#247)([bf249dd](https://github.com/AbeCoull/prism-q/commit/bf249dd2a8b1941f0c80b5bea1f159ccc0b461a2))
- **sim:** Keep readout error off classical bits no measurement writes (#249)([1132bac](https://github.com/AbeCoull/prism-q/commit/1132bacc218d0c6fb5784cf3395b6134cce96db7))
- **sim:** Reject readout error at run under a noise model (#250)([77a804a](https://github.com/AbeCoull/prism-q/commit/77a804a1c029b19fa89b1d3baf360f505772410e))
- **tensornetwork:** Name the width ceiling and cap the planned peak (#251)([21ba5d7](https://github.com/AbeCoull/prism-q/commit/21ba5d7019a25a55b076b7c1e96208266a079464))
- **distributed:** Request MPI_THREAD_FUNNELED and check the grant (#244)([ecf0a95](https://github.com/AbeCoull/prism-q/commit/ecf0a95eeffa6fbd173e4552137aeaab8d1a63cf))
- **sparse:** Reject circuits wider than the basis index (#227)([eb6d118](https://github.com/AbeCoull/prism-q/commit/eb6d118151b3f57f8002102b59b09a9942d2f059))
- **fusion:** Match a fused 1q matrix exactly, not up to a phase (#224)([0596d9f](https://github.com/AbeCoull/prism-q/commit/0596d9f2f74ab184f31f2edd13363deb230c6b17))
- **stabilizer:** Invalidate the generator index on dense mutation (#226)([d0cbc7b](https://github.com/AbeCoull/prism-q/commit/d0cbc7beab79257b7bb2b096671dcbbfc9777d7f))

### CI

- Run the unit and golden tests with debug assertions off (#274)([f3f736c](https://github.com/AbeCoull/prism-q/commit/f3f736c3919256162fc4c9735e8b7ba22ce6d1a6))
- Run the workflow on pull requests against any branch (#266)([ab76b6f](https://github.com/AbeCoull/prism-q/commit/ab76b6fca9d63ca37070b291c903820cd6d27aaa))
- Link the device-free GPU job against the driver stub (#264)([3f9a89b](https://github.com/AbeCoull/prism-q/commit/3f9a89b38331fc4b56a74f0173761f0772fece8e))
- Add scripts/test-gpu.ps1 for the device golden suites (#241)([7bb3ca3](https://github.com/AbeCoull/prism-q/commit/7bb3ca3bb9ea31d8811d21abdf7166f06654f459))

### Documentation

- **sim:** Correct two claims on the reported fidelity bound (#258)([0dacd5c](https://github.com/AbeCoull/prism-q/commit/0dacd5caf5b73ce7f48470e63709267e75d7e3aa))
- Correct the crate description and docs-site titles (#222)([deec484](https://github.com/AbeCoull/prism-q/commit/deec484c453fca54544f8cb7ce31e79c4017d6a5))

### Features

- **sim:** Braket result evaluation and the Python surface (#294)([45237e7](https://github.com/AbeCoull/prism-q/commit/45237e7ee19b70e0d9897565b74d6a39f680bf53))
- **qasm:** Braket dialect, pragmas, and the full gate-modifier set (#293)([1777b1a](https://github.com/AbeCoull/prism-q/commit/1777b1ab1862902bc952390e27f27de583ba66c5))
- **sim:** Stabilizer diagnostics and the state overlap terminal (#291)([1bbaea7](https://github.com/AbeCoull/prism-q/commit/1bbaea7bb4638a7dc04107cb27389cc0326f5469))
- **sim:** Reduced density matrix and entanglement entropy terminals (#287)([01144e6](https://github.com/AbeCoull/prism-q/commit/01144e6fb471be2c43272d36d6a6bd79331f93a8))
- **backend:** Schmidt values and entanglement entropy across a cut (#276)([c57693d](https://github.com/AbeCoull/prism-q/commit/c57693de4e11c6422ecf717f52ff84eee426f85e))
- **sim:** Name the sampler behind a compiled stabilizer result (#267)([72c9c19](https://github.com/AbeCoull/prism-q/commit/72c9c196fd6f538b13f0a429a81e9163e2193639))
- **sim:** Apply readout error on the Clifford noisy samplers (#260)([4699180](https://github.com/AbeCoull/prism-q/commit/4699180e75d15a93c3daef41d46ecd7809fdd4e6))
- **mps:** Move the orthogonality center with an exact walk (#261)([6f8f9df](https://github.com/AbeCoull/prism-q/commit/6f8f9dff3da65f3dc9784f0399661cad4469acce))
- **stabilizer:** Answer Pauli expectations on the tableau (#255)([68ba361](https://github.com/AbeCoull/prism-q/commit/68ba3613b20d3c168b776e6890924d51cfca80b1))
- **sim:** Lower fused, controlled, and grid rotations for Clifford+T (#254)([8ffe498](https://github.com/AbeCoull/prism-q/commit/8ffe4980abae2ae6010a7966ee13ad0e4ce84948))
- **distributed:** Start the sharded statevector from a given state (#242)([b7d4df3](https://github.com/AbeCoull/prism-q/commit/b7d4df366545c2d97df2d7fdaa49d4396e0911b4))

### Miscellaneous

- Release([6f9d341](https://github.com/AbeCoull/prism-q/commit/6f9d341a4cb752bc1a46d6714ccd73e3e8185b07))
- Cut dead API, duplicated helpers, and per-gate allocations (#232)([2531ee8](https://github.com/AbeCoull/prism-q/commit/2531ee8bfb18a128c86c4d0eebbfcfb79a164a8b))

### Performance

- **stabilizer:** Widen the gate index at a collapse (#297)([3b7d465](https://github.com/AbeCoull/prism-q/commit/3b7d465d0477c6231c1275db4ce7735001969a84))
- **mps:** Read the Born weight off the orthogonality center (#292)([8201ae1](https://github.com/AbeCoull/prism-q/commit/8201ae180bb90e5222892487f105b86a7c10eafb))
- **sim:** Fuse the adjoint gradient forward pass (#290)([d1674b3](https://github.com/AbeCoull/prism-q/commit/d1674b3dee88e77ce2e167dd0ada455f6fad4fee))
- **sim:** Batch the adjoint sweep by commuting runs (#288)([5d721db](https://github.com/AbeCoull/prism-q/commit/5d721dbc03ffe930454354d34978b47b2e5fa37a))
- **sim:** Walk only the light cone in the adjoint gradient (#284)([586e2f4](https://github.com/AbeCoull/prism-q/commit/586e2f48e25a58ea56aa716ecf0fc648b6c24442))
- **tn:** Cache the sampling sweep's contraction plan per position (#275)([b5cdab3](https://github.com/AbeCoull/prism-q/commit/b5cdab31b8e5be6b3984790ec74fbb8d4e65d883))
- **simd:** Build the 256-bit broadcast tables inside an AVX function (#270)([eeea6b0](https://github.com/AbeCoull/prism-q/commit/eeea6b05b9f2ec2030a7a3db0c4e6c3c82fdd7df))
- **mps:** Enter a brick layer from the end the center is at (#269)([b57b332](https://github.com/AbeCoull/prism-q/commit/b57b3328aa50c094d54ae0ac384d25f4d3b63442))
- **sim:** Gather the adjoint lambda build in one pass (#259)([0755a1e](https://github.com/AbeCoull/prism-q/commit/0755a1e52d33043d1bbadc3f4044bab8852c6304))
- **distributed:** Plan relabels over lookahead windows (#245)([8eeca3d](https://github.com/AbeCoull/prism-q/commit/8eeca3dd8aa01a7a0862241d874a7904f0e10dbe))
- **gpu:** Cache compiled kernel PTX per process and on disk (#243)([bfc49e5](https://github.com/AbeCoull/prism-q/commit/bfc49e55173735ecb3bea8bbf899d6b1ca416da0))
- **distributed:** Butterfly the two-global 2q exchange, tile the rest (#238)([f9fb014](https://github.com/AbeCoull/prism-q/commit/f9fb014f83751d493bb40d31c7aba867d183dcde))
- **gpu:** Land the statevector export in its final buffer (#239)([c982ed5](https://github.com/AbeCoull/prism-q/commit/c982ed58a6585c46639256778f5a73a51daad23a))
- **gpu:** Reduce Pauli expectations on the device (#237)([265641e](https://github.com/AbeCoull/prism-q/commit/265641e6af87c75a037dbe80dae1803540c0db0d))
- **gpu:** Tile MultiFused over chosen qubits, not the lowest ten (#236)([70044e5](https://github.com/AbeCoull/prism-q/commit/70044e580d4a438aefeb9cfb5b8b8975312538eb))
- **distributed:** Parallel shard kernels, per-pair loopback (#234)([cfe772a](https://github.com/AbeCoull/prism-q/commit/cfe772a94c2352d58de8011f5a441d95daa15885))
- **gpu:** Stop draining the stream on every fused or batched gate (#235)([2c15a4a](https://github.com/AbeCoull/prism-q/commit/2c15a4a64581960de91ab898985fb56660aab2e6))
- **statevector:** Pair-aware diagonal batch grouping (#216)([14c7d00](https://github.com/AbeCoull/prism-q/commit/14c7d00a99fd084717ef7a183ae55ccb680333d6))

### Refactor

- **openqasm:** Parse into a syntax tree and evaluate it (#296)([b70b41c](https://github.com/AbeCoull/prism-q/commit/b70b41cff97de88e3f99a38f5ade676b7fa33f0b))
- Share the cold-path duplicates and split the MPS SVD module (#286)([699e9c0](https://github.com/AbeCoull/prism-q/commit/699e9c0cde6ccfade7dc893b5e0c60a16edfc6e9))
- Drop dead kernel stubs, restating docs, duplicate tests (#280)([27e0130](https://github.com/AbeCoull/prism-q/commit/27e01302e7e0558e7e8c0e0869f277c645370561))
- **gpu:** Hold CUDA kernel source in .cu files (#282)([b15e3c5](https://github.com/AbeCoull/prism-q/commit/b15e3c504e718963207d566526e993a5a50bf100))
- One parser error constructor and a lock-free twiddle cache hit (#268)([601f2e2](https://github.com/AbeCoull/prism-q/commit/601f2e2f4c8c19e2176f29166febeab31ba5b031))
- **sim:** Drop the unreachable approximate stabilizer-rank arm (#253)([1491b68](https://github.com/AbeCoull/prism-q/commit/1491b68b0507c8be52fb8f8000022075eed3cf8d))

### Testing

- Consolidate the integration suite helpers and cap binaries (#281)([6ea2e1b](https://github.com/AbeCoull/prism-q/commit/6ea2e1bf66ab7f667b3a9af2fd18b2cef0dc974b))
## [py-v0.31.0] - 2026-09-03

### Miscellaneous

- **python:** Release 0.31.0([ad6d772](https://github.com/AbeCoull/prism-q/commit/ad6d772db2476e1253fb472e9c3b1f9bff43ef71))
## [0.31.0] - 2026-09-03

### Benchmarks

- **sparse:** Replace misrouted fixtures with pinned-entry families (#205)([35c1a4f](https://github.com/AbeCoull/prism-q/commit/35c1a4f9d950b892ddf2b6262dd62b757e0fff1e))
- **mps:** Routed brick-wall family at real bond (#203)([c8c0408](https://github.com/AbeCoull/prism-q/commit/c8c0408658b4b5e65c37dc823bb31433de2da4f9))
- **mps:** Brickwork chi ladder with a pinned entangling floor (#200)([8661da2](https://github.com/AbeCoull/prism-q/commit/8661da2ea7654bfbdace9b36accce71c572ccb21))
- **mps:** Bond-256 guard rows for the default cap (#195)([9fbf6ab](https://github.com/AbeCoull/prism-q/commit/9fbf6ab822e245acc83ba5c4880cbd50767dc311))
- **factored-stabilizer:** Rows interleaving gates and measurements (#194)([2d430e2](https://github.com/AbeCoull/prism-q/commit/2d430e2707079dd9c22d976cbc2429db00a5e4b8))

### Bug Fixes

- **factored-stabilizer:** Reduce clusters before split detection (#192)([b027b82](https://github.com/AbeCoull/prism-q/commit/b027b82ed96f8546ab98dcd37732a5f14d7939a6))
- Budget two growth allocations and pin QEC measurement conventions (#181)([530e60e](https://github.com/AbeCoull/prism-q/commit/530e60e65939905a77adf1475a034f04ed43f2db))

### Documentation

- Drop the performance decision log page (#190)([1ef2b6a](https://github.com/AbeCoull/prism-q/commit/1ef2b6a77a58997b5f5352c7e9c5a7cf382b4498))

### Features

- **circuit:** Basis and Pauli-product measurement on the builder (#211)([00054c3](https://github.com/AbeCoull/prism-q/commit/00054c39626f61c430e41ef0cd94646d2d433348))
- **sparse:** Settable pruning threshold with honest exactness (#207)([e5aba00](https://github.com/AbeCoull/prism-q/commit/e5aba00b32215e44000e468c6a7b1d298b7d4744))
- **mps:** Settable SVD truncation threshold (#201)([74cd9c8](https://github.com/AbeCoull/prism-q/commit/74cd9c8af31f56b80ce09cff5512b30e1d301925))
- **sim:** Rzz, arbitrary-axis rotations, and budgeted SPD truncation (#199)([efc7fdd](https://github.com/AbeCoull/prism-q/commit/efc7fddc5b67412e38001a293637b1ed77a28ac0))
- **tn:** Native qubit-by-qubit shot sampling (#198)([aae4b90](https://github.com/AbeCoull/prism-q/commit/aae4b90d7439a2b27334ea67fadd1985046ed25d))
- **tn:** Mid-circuit measurement without the dense collapse (#197)([4c6f3ae](https://github.com/AbeCoull/prism-q/commit/4c6f3ae551db835d08a47cc74c331741765af0b9))

### Miscellaneous

- Release([4bccfb1](https://github.com/AbeCoull/prism-q/commit/4bccfb13564888a250ac934e78eb1dea16b64848))
- Badge the published artifacts and retarget a crate keyword (#182)([879c510](https://github.com/AbeCoull/prism-q/commit/879c51005eb310725f9ee93e97ea499f933ff825))

### Performance

- **dm:** Gate fusion on buffer width and batch the diagonal sandwich (#210)([cf41a1a](https://github.com/AbeCoull/prism-q/commit/cf41a1ae0aa8a50fe3ffb310b6b374d35d9342de))
- **dm:** Fold the Rzz sandwich into one buffer pass (#209)([1a40700](https://github.com/AbeCoull/prism-q/commit/1a407003be88a4b8c9864523b467e4733dd06a17))
- **sparse:** Parallel native shot sampling (#208)([f2c6487](https://github.com/AbeCoull/prism-q/commit/f2c648781a48ef7b6a67c4fef8357dbc513712a9))
- **sparse:** Antidiagonal fast path for 1q gates (#206)([36b880f](https://github.com/AbeCoull/prism-q/commit/36b880f6f0898df2d6e13be21e95a768f0d15321))
- **sim:** Parallel MPS shot sampling with whole-word unpack (#204)([5b2e54a](https://github.com/AbeCoull/prism-q/commit/5b2e54a369a428e5017f391fdef10fc600bcf5ef))
- **mps:** Hold gate scratch across calls and halve the branch Gram (#202)([f68cb68](https://github.com/AbeCoull/prism-q/commit/f68cb687076cf74d1a45f4b8afacd2f3f1dd5df8))
- **tn:** Plan contraction on metadata with seeded noisy restarts (#196)([dca26cc](https://github.com/AbeCoull/prism-q/commit/dca26cc969e4ed8d77892d1749ddf645400f9e80))
- **factored-stabilizer:** Lazy destabilizers per cluster (#193)([24391ec](https://github.com/AbeCoull/prism-q/commit/24391eca8aca72ea11a00556f9b13388767e6138))
- **density-matrix:** AVX2 kernel for the dense 2q Kraus sweep (#191)([71aa91d](https://github.com/AbeCoull/prism-q/commit/71aa91d1314760621d082370e65113a66256621d))
- **density-matrix:** Diagonal fast path for 2q Kraus channels (#184)([7a85325](https://github.com/AbeCoull/prism-q/commit/7a8532523421865d97bb2f5dee4bda9d6be51769))
- **stabilizer:** Run lazy destabilizers on the general Clifford route (#187)([95d8458](https://github.com/AbeCoull/prism-q/commit/95d8458cbd68d29a1a720c03e634838f1b80a4c6))
- **mps:** Contract measurement environments once instead of twice (#188)([5a06cc2](https://github.com/AbeCoull/prism-q/commit/5a06cc257aaddee1c30dfd2a2f73d6e7c022b35c))
- **sparse:** Monomial fast path for the fused 4x4 kernel (#189)([5ae5cf8](https://github.com/AbeCoull/prism-q/commit/5ae5cf8ada034b4b23a012a9aefe673dafbf31b6))
- **density-matrix:** Accept fused gates and cut the channel kernels (#183)([84fd66a](https://github.com/AbeCoull/prism-q/commit/84fd66aa794c56a0271a531dbd962229221adbb3))
## [py-v0.30.0] - 2026-08-20

### Miscellaneous

- **python:** Release 0.30.0([592781f](https://github.com/AbeCoull/prism-q/commit/592781f76aab00ef0c8c3e294df75a3ab9c4e96a))
## [0.30.0] - 2026-08-20

### Bug Fixes

- **bench:** Measure the backend each row names (#176)([700cff7](https://github.com/AbeCoull/prism-q/commit/700cff7e543c9fded961e8519a98e0da1e9520f1))

### CI

- **bench:** Cut the gate to eight rows and a cached reference (#167)([ab5b952](https://github.com/AbeCoull/prism-q/commit/ab5b952a168885bd08bf19ca4094237d3f56cd53))

### Documentation

- Name the peer-access condition on multi GPU (#166)([287f490](https://github.com/AbeCoull/prism-q/commit/287f4904a61ec74f6c456889606fe7afd850a6ab))
- **readme:** Sync with the current API surface and revise wording (#154)([56faebe](https://github.com/AbeCoull/prism-q/commit/56faebe1516ea48ffe29eff464143d783a9e869e))

### Features

- **python:** Parameter binding and Pauli rotations from Python (#177)([e2331f1](https://github.com/AbeCoull/prism-q/commit/e2331f113817913bd64cb275f110710928bdd5e7))
- **qasm:** Parse input and output declarations (#178)([85d6dda](https://github.com/AbeCoull/prism-q/commit/85d6ddad67cfdd5ac47917932b3395d5af44db05))
- **pauli:** Arbitrary-angle Z rotations in the Pauli engines (#174)([5e04400](https://github.com/AbeCoull/prism-q/commit/5e04400d46ad4b418dea0cc0f8cdecb799805477))
- **threading:** Caller-supplied Rayon pool (#173)([3b6cd73](https://github.com/AbeCoull/prism-q/commit/3b6cd73a7b1f05ccc4de4ac14b15396f39313540))
- **circuit:** Else, switch, and QEC feed-forward on guarded regions (#170)([04897a0](https://github.com/AbeCoull/prism-q/commit/04897a01e6d1acceea1d4cbe8adf491c08a81dfb))
- **noise:** Rule-based noise model construction (#169)([df1f81f](https://github.com/AbeCoull/prism-q/commit/df1f81f6194122a5ee77156e2a36aa5eff7889d5))
- **circuit:** Guarded regions over spans of instructions (#168)([2f51bda](https://github.com/AbeCoull/prism-q/commit/2f51bda58638719f289584e3357fa945956df288))
- **gradient:** Differentiate the native Pauli rotation (#165)([07c37db](https://github.com/AbeCoull/prism-q/commit/07c37db7aaf31105f73f3b24d8b62b6d32a7ae8d))
- Native multi-qubit Pauli rotation gate with ladder fallback (#164)([1bd7713](https://github.com/AbeCoull/prism-q/commit/1bd77137d1149cb1d51362fd6d9f1bfabea4a7d9))
- Weighted Pauli observables with grouped variance (#162)([7a321bb](https://github.com/AbeCoull/prism-q/commit/7a321bb7a76b6d084f98369d3acdf7a42dd627c1))
- **backend:** Bound the sparse, MPS, and factored growth paths (#161)([15ab247](https://github.com/AbeCoull/prism-q/commit/15ab2471808c2ae4128f85c4b644f6bfc06ea18c))
- **qec:** Decode detector samples with a built-in union-find decoder (#159)([79bd347](https://github.com/AbeCoull/prism-q/commit/79bd347728399b23da2d84ce0c1851dea08542ae))
- **qec:** Decompose detector error models into graphlike form (#158)([57c312a](https://github.com/AbeCoull/prism-q/commit/57c312a7224122221cda2b35471056925dd09c13))
- **qec:** Derive and export detector error models (#157)([647bcb6](https://github.com/AbeCoull/prism-q/commit/647bcb6a4951f4533571160d120208fa46c3fd86))
- Report result provenance and close noise-surface holes (#156)([9c767a4](https://github.com/AbeCoull/prism-q/commit/9c767a4060d6c8f20919bfb6d08c8d14c3dfcd5d))
- **distributed:** Out-of-core tiled statevector prototype (#155)([5a5e018](https://github.com/AbeCoull/prism-q/commit/5a5e01873e60753036942506a3eb6eb828b1a237))

### Miscellaneous

- Release([084727a](https://github.com/AbeCoull/prism-q/commit/084727a58c6de1bb73b5b8f449a7a662415a80c6))

### Performance

- **backend:** Evaluate a batch of observables in one traversal (#175)([7415856](https://github.com/AbeCoull/prism-q/commit/7415856c7ad5f18d748beafd481fe8da14b9570d))
- **circuit:** Fuse guarded region bodies (#172)([b49fcb0](https://github.com/AbeCoull/prism-q/commit/b49fcb0e1fa26226676c2e3422e8133eab057253))
- On-device 1q density matrix and distributed exchange cuts (#160)([fb8c1e0](https://github.com/AbeCoull/prism-q/commit/fb8c1e076ccc2e5fb8a317134bbaf54cab95286b))

### Refactor

- **statevector:** Share the tiered 1q sweep with factored (#171)([6e8ac63](https://github.com/AbeCoull/prism-q/commit/6e8ac63daaecf6a958c4efbcc3d77e8edc867f7c))

### Testing

- Pin thread-count determinism and add miri and TSan CI jobs (#163)([f5c4492](https://github.com/AbeCoull/prism-q/commit/f5c449208a27006e8831fd83e286f8b943c648bf))
## [py-v0.29.0] - 2026-08-10

### Miscellaneous

- **python:** Release 0.29.0([4903042](https://github.com/AbeCoull/prism-q/commit/490304272184e44fbff32d26ae7739688f984157))
## [0.29.0] - 2026-08-10

### Benchmarks

- **tn:** Add a wide low-treewidth scalar-expectation row (#145)([abfec50](https://github.com/AbeCoull/prism-q/commit/abfec50600ab7b84d1891f389c2fc75839c5c323))
- **config:** Lower the default sample count from 100 to 30 (#137)([c5e661a](https://github.com/AbeCoull/prism-q/commit/c5e661a9f2d867fb5b25c1b5696b4067ce7ff746))

### Bug Fixes

- **factored:** Decline oversize probabilities instead of shifting past a word (#138)([5831fad](https://github.com/AbeCoull/prism-q/commit/5831fadb45f2aa06fd10000b4fc82039d6104a2d))
- **stabilizer:** Rebuild the SGI index after a random-outcome reset (#134)([d42c421](https://github.com/AbeCoull/prism-q/commit/d42c421210f5c22717cd19c0df057990d4f48c41))
- **density-matrix:** Remap payload qubit indices onto the ket register (#128)([788f5ff](https://github.com/AbeCoull/prism-q/commit/788f5ffb9b6abc857832c5b38dcdc88104e3828f))
- **gpu:** Close bound, contract, and portability holes (#125)([9ea002f](https://github.com/AbeCoull/prism-q/commit/9ea002fce7231ae0c1128bd4b84cec4ef32698a2))
- **fusion:** Bound the fused-batch payloads to the kernel tables (#124)([37209ca](https://github.com/AbeCoull/prism-q/commit/37209ca8e9635e7fda21c0f69941d3c5fd7e7a1a))

### CI

- **bench:** Gate on an adjacent-binary A/B against the PR base (#144)([74934ea](https://github.com/AbeCoull/prism-q/commit/74934ea3929bb3fdbfd94870fdff879182b98b0b))

### Documentation

- **bench:** Correct the dynamic_advantage component comment (#136)([6bad133](https://github.com/AbeCoull/prism-q/commit/6bad13397ed4edb06e7a4b7d3b603fe40d7139f9))

### Features

- **tn:** Reduced density matrix and native Pauli expectations (#153)([f7345a4](https://github.com/AbeCoull/prism-q/commit/f7345a46b9f0b4ce9acab6a5bcf99784b4de638a))
- **circuit:** Export a Circuit to OpenQASM 3.0 (#152)([2d66336](https://github.com/AbeCoull/prism-q/commit/2d66336d8d32f9e0604500261d28dcdd15b9654f))
- **sim:** Parameter-shift gradients on any observable backend (#133)([0736c3d](https://github.com/AbeCoull/prism-q/commit/0736c3d223634e8a3d3b080a247395e619bfe47b))
- **python:** Reach the GPU backends from Python (#132)([18ce57b](https://github.com/AbeCoull/prism-q/commit/18ce57b3b8ba1b2095a89d53f1242563afb13f00))
- **sim:** Start a simulation from a state other than |0...0> (#131)([2535bcf](https://github.com/AbeCoull/prism-q/commit/2535bcfef89c11930e9161fd0a197933cf248caa))
- **sim:** Answer marginals from a backend's native observable path (#129)([d903c21](https://github.com/AbeCoull/prism-q/commit/d903c2150b4738be00669caf8404c6bfa6c0a55a))
- **factored-stabilizer:** Export a statevector across clusters (#130)([06ee1c9](https://github.com/AbeCoull/prism-q/commit/06ee1c90c99227944fa7b76e1db44b6b51d9aae3))
- **distributed:** Answer shots, observables, and marginals per rank (#127)([70eaba7](https://github.com/AbeCoull/prism-q/commit/70eaba7d965e3127bdd2caaaf774c9655e998671))

### Miscellaneous

- Release([14c4d97](https://github.com/AbeCoull/prism-q/commit/14c4d97eeb760149e20edb43d7744053aa8dc4f7))

### Performance

- Factored observable norm and high-target 1q traversal (#143)([fa92719](https://github.com/AbeCoull/prism-q/commit/fa92719a4c72978dbfa00f3d9b2f0f92eee1663b))
- **mps:** Share prefix contractions across the dense expansion (#142)([9b0860c](https://github.com/AbeCoull/prism-q/commit/9b0860c85d9e3d815473f405da23d43f575899a4))
- **sim:** Share one state traversal across a batch of observables (#141)([c1068c2](https://github.com/AbeCoull/prism-q/commit/c1068c2bad40dea0174d29883edb7da5ba41282d))
- **density-matrix:** Compose a 1q gate with the channel that follows it (#140)([89a0350](https://github.com/AbeCoull/prism-q/commit/89a0350d4a295986c691e9f4233cb0d6ae2da465))
- **stabilizer:** Restrict the batch measure index to the stabilizer half (#135)([2c6378a](https://github.com/AbeCoull/prism-q/commit/2c6378a23d9c160b1f1253760cd982571bd3474a))
## [py-v0.28.0] - 2026-08-02

### Miscellaneous

- **python:** Release 0.28.0([b23eb28](https://github.com/AbeCoull/prism-q/commit/b23eb2854d32c33ccc7eaa031e15c0d334e33b7d))
## [0.28.0] - 2026-08-02

### Bug Fixes

- Drop the serialization feature that never had an implementation (#114)([9dfedc7](https://github.com/AbeCoull/prism-q/commit/9dfedc796cdc1d498e2f4be37393d0e2874ab606))
- **backend:** Check the memory budget before a backend allocates its state (#112)([f4a733a](https://github.com/AbeCoull/prism-q/commit/f4a733a8aa55da365015ff97faf3448281e3f12f))

### CI

- **release:** Switch release workflow to manual dispatch (#106)([bb23f04](https://github.com/AbeCoull/prism-q/commit/bb23f04d7ae1ceb65fb3f130d634a2ecef8201c8))

### Documentation

- Restructure, condense, and consolidate docs across multiple backends (#118)([c189f6a](https://github.com/AbeCoull/prism-q/commit/c189f6a4949a594c417a2e49c42bce67cb7fcb34))
- **python:** Add a bindings chapter and fix install-page drift (#111)([f764c97](https://github.com/AbeCoull/prism-q/commit/f764c9729476f7642dab4109b0bffdcb2376fdd1))

### Features

- **sim:** Route noise to the density matrix across the terminals (#123)([59596a1](https://github.com/AbeCoull/prism-q/commit/59596a19341fb83e5774714bc8891949bda0a1ba))
- **backend:** Answer shots and observables from the product state (#119)([a6c4888](https://github.com/AbeCoull/prism-q/commit/a6c4888af72550043133b47b1e8c2b39fc107e7d))
- **backend:** Close the trait coverage holes, fix release and bench gating (#117)([5e67d1d](https://github.com/AbeCoull/prism-q/commit/5e67d1d95ebfecc55735fe31efdd0a3848ed1b03))
- **backend:** Sample shots and observables without a dense vector (#115)([67d40f6](https://github.com/AbeCoull/prism-q/commit/67d40f6ba7a77b8811c78f17a2e43e3985577171))
- **python:** Expose the density-matrix backend and Pauli expectation values (#110)([aeba173](https://github.com/AbeCoull/prism-q/commit/aeba173fa9d16116cfcd279819045580c9f26ff6))
- **backend:** Add measurement, noise, and expectation to the density-matrix backend (#107)([7282629](https://github.com/AbeCoull/prism-q/commit/72826296072e0f6a7f07943916199597348f9d5a))

### Miscellaneous

- Release([658cd71](https://github.com/AbeCoull/prism-q/commit/658cd71a3387edac98de6e3bf3dbf8c1a37c93d4))
- Extend CI coverage, split test modules, unify shot routing (#122)([f3c5cf2](https://github.com/AbeCoull/prism-q/commit/f3c5cf2388330b948655a35b07217e0998ca0b40))

### Performance

- **backend:** Parallelize the full-state passes that still ran serial (#121)([80ee075](https://github.com/AbeCoull/prism-q/commit/80ee075ffa6842d945ad12169be707251c35030c))
- **backend:** Fold diagonal gate runs into one pass, sync backend docs (#120)([5f46619](https://github.com/AbeCoull/prism-q/commit/5f4661944b67c95ce7a3678f4b94f411f54f096b))
- **bench:** Cut test and benchmark cycle time (#116)([e776411](https://github.com/AbeCoull/prism-q/commit/e776411b9141e77f19d5a06287d62751ca9ca220))
- **backend:** Cut redundant passes, hashing, and division from three backends (#113)([fa7c74d](https://github.com/AbeCoull/prism-q/commit/fa7c74dba92810d15b9d56721a990fc30f972ef1))

### Testing

- Add a cross-backend conformance harness and clean up the suite (#109)([397f02a](https://github.com/AbeCoull/prism-q/commit/397f02a52b2062daa1863bcc506383bff2e4d803))
## [py-v0.27.0] - 2026-07-24

### Miscellaneous

- **python:** Release 0.27.0([b080a18](https://github.com/AbeCoull/prism-q/commit/b080a18eeb4adcff448a0c7249b6ca9b3b1f4f7a))
## [0.27.0] - 2026-07-24

### Features

- **backend:** Add exact density-matrix simulator backend (#105)([6787816](https://github.com/AbeCoull/prism-q/commit/678781677337dec2afdd662b3ee1a55450276dde))

### Miscellaneous

- Release([9ef1a0f](https://github.com/AbeCoull/prism-q/commit/9ef1a0f706789c25cbb21ec58fc1d1faf1980cac))
## [py-v0.26.0] - 2026-07-24

### Miscellaneous

- **python:** Release 0.26.0([1ed472a](https://github.com/AbeCoull/prism-q/commit/1ed472a781c2fb12e8423bd9d58398123b254ab2))
## [0.26.0] - 2026-07-24

### Features

- **qec:** Evaluate EXP_VAL end to end with final-state estimator semantics (#104)([e4d387a](https://github.com/AbeCoull/prism-q/commit/e4d387a28c2119536f40bd23f6cbd48fc5000137))

### Miscellaneous

- Release([d1c76d0](https://github.com/AbeCoull/prism-q/commit/d1c76d0c0f2cc5be745347ad956bc533cb40da84))

### Refactor

- **sim:** Mark trainable gates with a fluent builder marker (#103)([678e7c4](https://github.com/AbeCoull/prism-q/commit/678e7c456c65a3c26b1ac0354b17d8cc841307a5))
## [py-v0.25.0] - 2026-07-23

### Miscellaneous

- **python:** Release 0.25.0([158194e](https://github.com/AbeCoull/prism-q/commit/158194e4dfaa6618209f1064a5b5afc74e075acd))
## [0.25.0] - 2026-07-23

### Features

- **sim:** Adjoint-method expectation-value gradients (#102)([39070e3](https://github.com/AbeCoull/prism-q/commit/39070e3a3f340c27af2fe32d023b7dbae441e0f9))

### Miscellaneous

- Release([862c90d](https://github.com/AbeCoull/prism-q/commit/862c90d881e316ff7c5495df7c45ae2d1a7b6ce7))

### Refactor

- Consolidate shared scaffolding across sim, fusion, GPU, and backends (#101)([e4b0723](https://github.com/AbeCoull/prism-q/commit/e4b07236e16ae90561774226f27cc7af7755a426))

### Testing

- **sim:** Pin noisy sampling engines to one observable-result contract (#100)([8772dd7](https://github.com/AbeCoull/prism-q/commit/8772dd71396cae03bede270e7e71269449f60fcf))
## [py-v0.24.0] - 2026-07-21

### Miscellaneous

- **python:** Release 0.24.0([40ae7a2](https://github.com/AbeCoull/prism-q/commit/40ae7a233556719b3a61a39bdacf6271ab599462))
## [0.24.0] - 2026-07-21

### Documentation

- Update pages to have a sitemap and fill in metadata for the python bindings (#96)([cdb3361](https://github.com/AbeCoull/prism-q/commit/cdb3361265c31ddc078f589d3f604620a24c535f))

### Features

- **sim:** Unify backend dispatch behind a per-family resolver (#99)([9beaafc](https://github.com/AbeCoull/prism-q/commit/9beaafc9671ccf702d454add2e117820ffd9bc36))

### Miscellaneous

- Release([492c374](https://github.com/AbeCoull/prism-q/commit/492c37450b2bb6031b1dcfa983ca9d9d7b3b3896))
- **circuit:** Add reset to builder (#97)([7aa78ec](https://github.com/AbeCoull/prism-q/commit/7aa78eccd4cfc620846a1b8e0119dbab29b0f55c))
## [py-v0.23.0] - 2026-07-17

### Miscellaneous

- **python:** Release 0.23.0([0cf206b](https://github.com/AbeCoull/prism-q/commit/0cf206b532c219b87cd9f969ee67c4f03675d307))
## [0.23.0] - 2026-07-17

### Features

- **sim:** Route Auto dispatch to GPU via opt-in AutoGpu context (#95)([6f78da3](https://github.com/AbeCoull/prism-q/commit/6f78da320879de56e1be7324537d55b6459d5eed))

### Miscellaneous

- Release([9ccbdef](https://github.com/AbeCoull/prism-q/commit/9ccbdef61159b298f1ff1ef954b8a8583dfa370e))
## [py-v0.22.1] - 2026-07-17

### Miscellaneous

- **python:** Release 0.22.1([4fe7246](https://github.com/AbeCoull/prism-q/commit/4fe72462410111ddf39ebd73b916db17004b9091))
## [0.22.1] - 2026-07-17

### Bug Fixes

- **parser:** Return Parse error for nameless gate definition (#94)([a562449](https://github.com/AbeCoull/prism-q/commit/a562449652a3d279fabcefbcac9b8e38d1e60b29))

### Miscellaneous

- Release([69a8fa8](https://github.com/AbeCoull/prism-q/commit/69a8fa8800e514f6f87752603078a48fafcb6aa1))

### Testing

- **bench:** Add high-shot chunked sampling bench and memory profiler (#92)([2672a0b](https://github.com/AbeCoull/prism-q/commit/2672a0b6bb371dd1c3d9b1e39c7c606bab924315))
- **bench:** Add opt-in 28q/30q statevector Criterion rows (#91)([ab9f329](https://github.com/AbeCoull/prism-q/commit/ab9f3293eb69d271afcd09963d6d876b54275561))
## [py-v0.22.0] - 2026-07-16

### Miscellaneous

- **python:** Release 0.22.0([997d11a](https://github.com/AbeCoull/prism-q/commit/997d11aa7c4ecd11f71d0d02a0b1997620e64e2d))
## [0.22.0] - 2026-07-16

### Features

- **sim:** Add Pauli expectation value (#90)([f24ee68](https://github.com/AbeCoull/prism-q/commit/f24ee680215560aec27456206481f36b04f85f34))

### Miscellaneous

- Release([f551276](https://github.com/AbeCoull/prism-q/commit/f55127672af4a8dbda015292911d2587f535fff4))
## [py-v0.21.1] - 2026-07-15

### Miscellaneous

- **python:** Release 0.21.1([a2e94e3](https://github.com/AbeCoull/prism-q/commit/a2e94e3fd641fc24892dc0272d937be822e81dd7))
## [0.21.1] - 2026-07-15

### Bug Fixes

- **qft:** Correct textbook QFT decomposition to match native FFT (#89)([5f64e2b](https://github.com/AbeCoull/prism-q/commit/5f64e2b791d80c83a2ee150282f85f0d76b6f58a))

### Miscellaneous

- Release([249571a](https://github.com/AbeCoull/prism-q/commit/249571ac639fba94d293d32948b9690a42af910a))
- Only use latest macos runners (#87)([701d215](https://github.com/AbeCoull/prism-q/commit/701d215d8f9ab9d303490fb15cfb3b8c3676a58e))

### Infra

- **deps:** Bump CI workflow versions (#88)([d8dfc35](https://github.com/AbeCoull/prism-q/commit/d8dfc354b8e7e3612c41885f90d4b33e5c7334b9))
## [py-v0.21.0] - 2026-07-15

### Miscellaneous

- **python:** Release 0.21.0([7553292](https://github.com/AbeCoull/prism-q/commit/7553292d12fa61606e41f61a89f12df0eef6cc28))
## [0.21.0] - 2026-07-15

### Features

- **deps:** Modernize rust and dependencies (#86)([fb92606](https://github.com/AbeCoull/prism-q/commit/fb9260630abeb24dbd8c8a7d4a4d7c43c3c98638))

### Miscellaneous

- Release([171fd5b](https://github.com/AbeCoull/prism-q/commit/171fd5b3b28cb5fabec1cbbd02bd068b93a280a5))
- **python:** Add PyO3/maturin Python bindings (#85)([0594079](https://github.com/AbeCoull/prism-q/commit/059407938a26dac94651af05eefe64c768c054f9))
## [0.20.0] - 2026-06-16

### Features

- **distributed:** Add statevector shot sampling (#84)([b483dae](https://github.com/AbeCoull/prism-q/commit/b483dae300a234349f250b61a9ad8bd15e919966))

### Miscellaneous

- **release:** 0.20.0([9aef078](https://github.com/AbeCoull/prism-q/commit/9aef078175cb0e7c9e5d5acbbe96a67c4e5b0184))
## [0.19.0] - 2026-06-10

### Features

- **dist:** Add fusion, measurement, and tiled exchange to the distributed backend (#83)([c4f3749](https://github.com/AbeCoull/prism-q/commit/c4f374976d1f1d14ff8068dae9485ab4ea6a0149))

### Miscellaneous

- **release:** 0.19.0([ad630b1](https://github.com/AbeCoull/prism-q/commit/ad630b17e0fceea4bfd7ce9e7c6b066ae4537d08))
## [0.18.0] - 2026-06-08

### Features

- **dist:** Support global multi-qubit gates (#82)([1c65673](https://github.com/AbeCoull/prism-q/commit/1c656731471cbad9e32775545ac7eb40027f0608))

### Miscellaneous

- **release:** 0.18.0([0d1f7c1](https://github.com/AbeCoull/prism-q/commit/0d1f7c12e179ea4e55f8f7af894e8b62150c5b91))
## [0.17.0] - 2026-06-05

### Documentation

- Add supported status for cpu/gpu architectures (#80)([ddb2005](https://github.com/AbeCoull/prism-q/commit/ddb2005cb0fc6ab04d3e1742501b40085af6e56e))

### Features

- **dist:** Add MPI base for the state vector backend (#81)([550a717](https://github.com/AbeCoull/prism-q/commit/550a717fd0dc2623aaaac2ca8020a5a9e1440545))

### Miscellaneous

- **release:** 0.17.0([7258bdd](https://github.com/AbeCoull/prism-q/commit/7258bdd6380a2dbcc99f4bcf57086481b2964361))
## [0.16.1] - 2026-05-30

### Bug Fixes

- **kernel:** Add kernel checks across CPU arch and GPU (#79)([b5cc9a4](https://github.com/AbeCoull/prism-q/commit/b5cc9a478fa3415f1d80a892ce59c701d208a960))

### Documentation

- Update docs to properly include architecture breakdown and bett… (#78)([e5266d8](https://github.com/AbeCoull/prism-q/commit/e5266d87cf37c9c05a49c57c22e6e7a19c63c159))
- Add github pages (#75)([7474e5d](https://github.com/AbeCoull/prism-q/commit/7474e5db947c687a9e55a3c56b289c02759a9b7c))

### Miscellaneous

- **release:** 0.16.1([3967113](https://github.com/AbeCoull/prism-q/commit/3967113cf30bc8c63e9ccc27a9989445437dff34))
- Make parallel feature opt-out instead of opt-in (#76)([22d0a25](https://github.com/AbeCoull/prism-q/commit/22d0a259136f8625a0dcac18ad67a6bc551e45bc))
## [0.16.0] - 2026-05-29

### Features

- **qec:** Add T strategy ladder for stabilizer simulator (#74)([d6503aa](https://github.com/AbeCoull/prism-q/commit/d6503aaec9486fdfe800d2ffd5318a8065f43548))

### Miscellaneous

- **release:** 0.16.0([cb5fb54](https://github.com/AbeCoull/prism-q/commit/cb5fb548fc3e2d6ab36ac7d3927b066ef929e925))
## [0.15.0] - 2026-05-20

### Documentation

- Add quantum computing category and updating README (#72)([f304e39](https://github.com/AbeCoull/prism-q/commit/f304e390d58e07c0d75c2fb9e76ba1e3e8c4c5f7))

### Features

- Expand benchmark regression tests (#73)([c7937e4](https://github.com/AbeCoull/prism-q/commit/c7937e422250e564d1b85ebfac1958e3d59dcc44))

### Miscellaneous

- **release:** 0.15.0([a2239ec](https://github.com/AbeCoull/prism-q/commit/a2239ecc7e57d8427feb38e1023ad9bb599647f5))
## [0.14.4] - 2026-05-20

### Bug Fixes

- **sim:** Tighten packed shots and dispatch metadata (#71)([64da8fa](https://github.com/AbeCoull/prism-q/commit/64da8faa6f53ce6c81150fb2b6372f27007cd7f5))

### Miscellaneous

- **release:** 0.14.4([8043b43](https://github.com/AbeCoull/prism-q/commit/8043b4367e62856462aded0229b997316c9a0ba6))

### Testing

- Consolidate backend correctness matrix and use nextest (#70)([fcec12a](https://github.com/AbeCoull/prism-q/commit/fcec12ab57049e310a6cfaf2a1a1cc38a6dcf8eb))
## [0.14.3] - 2026-05-18

### Miscellaneous

- **release:** 0.14.3([d0df681](https://github.com/AbeCoull/prism-q/commit/d0df6810aff5679df594ab5cb0a06108dffcd513))

### Performance

- **sim:** Streamline query APIs with terminal sampling fast paths (#69)([6d328d6](https://github.com/AbeCoull/prism-q/commit/6d328d61db6ba2bf4bc54b23f8352c3fbc755c1b))
## [0.14.2] - 2026-05-18

### Bug Fixes

- **sim:** Correct backward sign for SX, SXdg, and CZ in compiled Pauli propagation (#68)([6a2c273](https://github.com/AbeCoull/prism-q/commit/6a2c273ffeb8f901416dd2a2316a0e293862a858))

### Miscellaneous

- **release:** 0.14.2([6c88249](https://github.com/AbeCoull/prism-q/commit/6c882499c8c55445d0b3c18c146f0b93ca3fbcde))

### Refactor

- **sim:** Consolidate simulator hot path helpers (#65)([5ebb2b8](https://github.com/AbeCoull/prism-q/commit/5ebb2b885035a0ad185a78fbe9d77b318d8cbab9))

### Testing

- Really boring but test coverage is good and this is an attempt to add more (#67)([42cc7e8](https://github.com/AbeCoull/prism-q/commit/42cc7e8ce502483e7f1df65eb08a8d1fed8c2253))
## [0.14.1] - 2026-05-13

### Documentation

- Cleanup safety with docstrings, consolidate code, and general housekeeping (#62)([59dfc93](https://github.com/AbeCoull/prism-q/commit/59dfc93f1ef32588975a6f78261565174ed8a2fd))

### Miscellaneous

- **release:** 0.14.1([6add832](https://github.com/AbeCoull/prism-q/commit/6add8329838d869fc4348bb3d01e4f216db8d18e))

### Performance

- **qft:** Add native statevector QFT block kernel (#64)([203290b](https://github.com/AbeCoull/prism-q/commit/203290b46d009354aeccc46101d0fd3e1edde6f9))
- **backend:** Block-based CX kernels and NT-store rowmul for stabilizer (#63)([faa6227](https://github.com/AbeCoull/prism-q/commit/faa6227e262c09eadf3c094d1c0f8efdab9cbf6e))
## [0.14.0] - 2026-05-09

### Features

- **qec:** Add noisy validation and staged profiling benchmarks (#61)([d351102](https://github.com/AbeCoull/prism-q/commit/d3511026228cd890b3695969bfc46f2218911d68))

### Miscellaneous

- **release:** 0.14.0([38f07ee](https://github.com/AbeCoull/prism-q/commit/38f07ee6e23b9bff7e8aedc71390d2a29449a3ef))
## [0.13.0] - 2026-05-04

### Features

- **qec:** Add native Clifford QEC program runner with Pauli noise (#60)([93e91fe](https://github.com/AbeCoull/prism-q/commit/93e91fedb98c35b4929d91cceb889f187010074e))

### Miscellaneous

- **release:** 0.13.0([1668d93](https://github.com/AbeCoull/prism-q/commit/1668d931ede825902d0c3e568d9d6774d1baed93))
## [0.12.2] - 2026-05-02

### Bug Fixes

- **openqasm:** Support for-loops, def subroutines, classical expressions (#59)([37743a4](https://github.com/AbeCoull/prism-q/commit/37743a45cd448278e5938d709223503f0fa7330f))

### Miscellaneous

- **release:** 0.12.2([fcfcdeb](https://github.com/AbeCoull/prism-q/commit/fcfcdeb5fabcaa9ad0b10cfbc808e5c585d94c73))
## [0.12.1] - 2026-05-02

### Bug Fixes

- **openqasm:** Support Qiskit and native hardware gates (#58)([f831f43](https://github.com/AbeCoull/prism-q/commit/f831f43c12dc84fd22ebd4772ff5a83b7e9472df))

### Miscellaneous

- **release:** 0.12.1([a968a99](https://github.com/AbeCoull/prism-q/commit/a968a990cd37628e9de1d3123e03fc8b7d2af112))
## [0.12.0] - 2026-05-02

### CI

- Add benchmark regression workflow (#56)([291f26b](https://github.com/AbeCoull/prism-q/commit/291f26bff6c6ae96c657f2a310a45c1f0d0bed0f))

### Documentation

- **general:** Add code of conduct (#54)([3114ef4](https://github.com/AbeCoull/prism-q/commit/3114ef4bf15cab194c02cb143319accfd9ab474f))

### Features

- **qec:** Add packed detector sampler (#57)([e245a30](https://github.com/AbeCoull/prism-q/commit/e245a3087fc68b7137860335c6605a54eb110402))

### Miscellaneous

- **release:** 0.12.0([6709b85](https://github.com/AbeCoull/prism-q/commit/6709b8519ff04bb0ef6e5fdd624849eeec483d34))

### Testing

- **correctness:** Complete per-backend correctness matrix (#55)([3bb6204](https://github.com/AbeCoull/prism-q/commit/3bb62046fc8cba7e24cece2a90e2488eec71705a))
## [0.11.4] - 2026-04-30

### Documentation

- **ci:** Add github issues template (#45)([4782b6f](https://github.com/AbeCoull/prism-q/commit/4782b6f695de0c188b434f3424f250762adb050f))

### Miscellaneous

- **release:** 0.11.4([c98c763](https://github.com/AbeCoull/prism-q/commit/c98c76366702a84ca45b3b0891dde03417a68edd))

### Performance

- **statevector:** AVX2 paired-group 2q kernel and Fused2q reorder (#52)([12f51a7](https://github.com/AbeCoull/prism-q/commit/12f51a7f6bdea070bdd757d1488ef2ace906604e))

### Testing

- **correctness:** Add cross-backend correctness suite scaffolding (#51)([43031a7](https://github.com/AbeCoull/prism-q/commit/43031a7b49b33ad6183f5ab8ef9bc992678be337))
## [0.11.3] - 2026-04-26

### Miscellaneous

- **release:** 0.11.3([55943d8](https://github.com/AbeCoull/prism-q/commit/55943d8992b8baad12209a2a073cf192b25917ff))

### Performance

- **factored:** SIMD inner loop on substate tensor product merge (#44)([6e632ba](https://github.com/AbeCoull/prism-q/commit/6e632ba608f8bdce000042f098338e8230a74229))
## [0.11.2] - 2026-04-25

### Miscellaneous

- **release:** 0.11.2([354d23d](https://github.com/AbeCoull/prism-q/commit/354d23dfb0dfa39f809dd8d65a5cb29d4e65350a))

### Performance

- **statevector:** Fuse repeated 2q blocks and optimize adjacent fused gates (#43)([b8fe8d9](https://github.com/AbeCoull/prism-q/commit/b8fe8d931b7b3fbc10b624cc7201f7ee52b2a6ad))
## [0.11.1] - 2026-04-25

### Bug Fixes

- Enforce qubit bounds and finite gate parameters in release builds (#42)([54dc825](https://github.com/AbeCoull/prism-q/commit/54dc825feaa754fa60339ac40687f366d964b51d))

### Miscellaneous

- **release:** 0.11.1([5b3994b](https://github.com/AbeCoull/prism-q/commit/5b3994b74d9535ee7e0846b52b7caaed4f2d152e))

### Refactor

- **gpu:** Cache launcher metadata and reduce measure-prob on device (#41)([2df45d3](https://github.com/AbeCoull/prism-q/commit/2df45d3aa163b3f7c09d265476076952f27b44c0))
## [0.11.0] - 2026-04-24

### Documentation

- Add install instructions to the README (#39)([d255725](https://github.com/AbeCoull/prism-q/commit/d255725b4600a779b94f673ea0ed87533cc7e4b4))

### Features

- **noise:** Support dense custom Kraus trajectory noise (#40)([0816f3a](https://github.com/AbeCoull/prism-q/commit/0816f3a6567b7852c823a9f92c2f2168381fe629))

### Miscellaneous

- **release:** 0.11.0([6d33f13](https://github.com/AbeCoull/prism-q/commit/6d33f13b607b05fced0016540477b2c9d5c28b93))
## [0.10.0] - 2026-04-24

### Documentation

- Add architecture glossary and link from architecture.md (#37)([ca9d1b7](https://github.com/AbeCoull/prism-q/commit/ca9d1b73c08324c54e0db8c9a54c51d0b2bc220f))

### Features

- **gpu:** Stabilizer GPU kernels, dispatch, and bench group (#38)([e76a621](https://github.com/AbeCoull/prism-q/commit/e76a621c57560b6a805ec456002abe4c0d7def5b))

### Miscellaneous

- **release:** 0.10.0([69d8fa4](https://github.com/AbeCoull/prism-q/commit/69d8fa4005af92989d99aec46b7d09283c52a629))
## [0.9.1] - 2026-04-24

### Bug Fixes

- Add a SECURITY.md (#36)([83a5b47](https://github.com/AbeCoull/prism-q/commit/83a5b47d113c9fe85b47a09368765ac527c4a6bd))

### Miscellaneous

- **release:** 0.9.1([01feedb](https://github.com/AbeCoull/prism-q/commit/01feedbae631dbc708f0c04217cfbe17862e7ebc))
## [0.9.0] - 2026-04-21

### Features

- **gpu:** Stabilizer GPU scaffol (#34)([30d7d42](https://github.com/AbeCoull/prism-q/commit/30d7d42df89ac1758b3baa1aeba2a7063f427fd3))

### Miscellaneous

- **release:** 0.9.0([379b7e3](https://github.com/AbeCoull/prism-q/commit/379b7e30c3b6c7f74ba0318971cfc346ba433c22))
## [0.8.0] - 2026-04-20

### Features

- **gpu:** Observability  and benchmarking infra for gpu code (#33)([d133066](https://github.com/AbeCoull/prism-q/commit/d133066c1abf8f61253c1606f4e2a738d737d9f6))

### Miscellaneous

- **release:** 0.8.0([c5120bb](https://github.com/AbeCoull/prism-q/commit/c5120bb70846f176196bbd6943643542e981b9ab))
## [0.7.0] - 2026-04-19

### Documentation

- Update docs and add a pull request template (#31)([13b381e](https://github.com/AbeCoull/prism-q/commit/13b381efd7da4556ca8ed84f3fbafb67a2dfffd7))

### Features

- **gpu:** Dispatch-level crossover and decomposition-aware routing (#32)([1c2627d](https://github.com/AbeCoull/prism-q/commit/1c2627d92c3ecdaca9d62da092f73f8b857292f7))

### Miscellaneous

- **release:** 0.7.0([d4c3007](https://github.com/AbeCoull/prism-q/commit/d4c3007153e6bd0fe09c02573e664eb3ef70d231))
## [0.6.0] - 2026-04-18

### Features

- **gpu:** Batched kernels for fused gate variants (#30)([02bb5fb](https://github.com/AbeCoull/prism-q/commit/02bb5fb15fe24024696210c93562eefb88ce717c))

### Miscellaneous

- **release:** 0.6.0([3b0df64](https://github.com/AbeCoull/prism-q/commit/3b0df64d62418cf90c330547ba3f610939736736))
## [0.5.0] - 2026-04-18

### Features

- **statevector:** Add optional CUDA GPU backend for processing gates (#29)([61d56a1](https://github.com/AbeCoull/prism-q/commit/61d56a1300cd63592dc2c053476752814c248a08))

### Miscellaneous

- **release:** 0.5.0([f9f6eb2](https://github.com/AbeCoull/prism-q/commit/f9f6eb2ef66bbeaa994593d08abd7ec55a59e01d))
## [0.4.0] - 2026-04-17

### Features

- **statevector:** Add optional GPU acceleration (#27)([c99c752](https://github.com/AbeCoull/prism-q/commit/c99c7528bcb16c0acc38261e006077183a97721c))

### Miscellaneous

- **release:** 0.4.0([036a349](https://github.com/AbeCoull/prism-q/commit/036a3491ff560e4847d992bd4d88302d3c35814b))
## [0.3.0] - 2026-04-17

### Features

- **gpu:** Shared GPU execution resource scaffold (#26)([9132747](https://github.com/AbeCoull/prism-q/commit/9132747bc5e30032c52b235b775f596b8c3b360c))

### Miscellaneous

- **release:** 0.3.0([5781bd7](https://github.com/AbeCoull/prism-q/commit/5781bd71d1dccf0ccf77b2b2364c06a39c03bffb))
## [0.2.4] - 2026-04-16

### Miscellaneous

- **release:** 0.2.4([fa01a49](https://github.com/AbeCoull/prism-q/commit/fa01a49171c9510b0756ef4371b0984e0a9a27a1))

### Performance

- **compiled:** Skip deterministic rows in BTS sampling (#25)([533495b](https://github.com/AbeCoull/prism-q/commit/533495ba0995d6b161fcf286be71e5910526481b))

### Testing

- **dispatch:** Add validation, error path, and smoke tests for Backe… (#24)([f6950b8](https://github.com/AbeCoull/prism-q/commit/f6950b8d7534c9467882e1d99aebc3a51a3fc34b))
## [0.2.3] - 2026-04-16

### Miscellaneous

- **release:** 0.2.3([ce31d89](https://github.com/AbeCoull/prism-q/commit/ce31d898219da3e4915c36fba1606674633345b9))

### Performance

- **compiled:** AVX2 DAG kernel + parallel BTS DAG pass-through (#23)([4be7d31](https://github.com/AbeCoull/prism-q/commit/4be7d313c11fc01e612294da3906be573a34aa96))
## [0.2.2] - 2026-04-14

### Miscellaneous

- **release:** 0.2.2([77e2bcd](https://github.com/AbeCoull/prism-q/commit/77e2bcd77e3fc6a52e25915fa172c35fec9ed909))

### Performance

- **mps:** Keep routed qubits in a persistent logical layout (#22)([24d3788](https://github.com/AbeCoull/prism-q/commit/24d3788a969a5ee6727eda793dab7afbfbea30c8))
## [0.2.1] - 2026-04-10

### Miscellaneous

- **release:** 0.2.1([ef6e5c7](https://github.com/AbeCoull/prism-q/commit/ef6e5c7c145f1e716a83af25de3feaa96a12dc8c))
## [0.2.0] - 2026-04-10

### Bug Fixes

- Update release flows (#21)([31ba60a](https://github.com/AbeCoull/prism-q/commit/31ba60a35788cc23b189fc8b41d268ff87e1b5c6))
## [0.1.0] - 2026-04-10

### Bug Fixes

- Add shot accumulator for clifford sims (#12)([9c8ab55](https://github.com/AbeCoull/prism-q/commit/9c8ab55fd3d29b43f75cfbcaee680d5035effd4a))
- Update coverage github badge action (#11)([5be3a43](https://github.com/AbeCoull/prism-q/commit/5be3a43316303f6baeeb3f0e29a6e7c056b6036e))
- Update shot processing to end of the simulation (#2)([3a2a9ca](https://github.com/AbeCoull/prism-q/commit/3a2a9cad39718e5bdaaf8b6684a881317b0de5aa))

### CI

- Update to include coverage and docs runs (#4)([709a629](https://github.com/AbeCoull/prism-q/commit/709a6292bef82d5210dd372303327376c3c227fd))

### Features

- Add crate publishing workflow (#20)([9307d81](https://github.com/AbeCoull/prism-q/commit/9307d8165af2cc63942d21e90860e54f8f37aea7))
- Add quantum trajectories (#19)([ec30253](https://github.com/AbeCoull/prism-q/commit/ec302534e93341b7dcbd8305d4fcbe614647a70d))
- Add circuit visualizer (#18)([88251f6](https://github.com/AbeCoull/prism-q/commit/88251f64ed0630a5f54117eccbea14038a8da0e0))
- Refactor the stabilizer backend (#7)([7648541](https://github.com/AbeCoull/prism-q/commit/7648541ff9a8bc272d5eeceff2c426b66335bf7e))
- Add arm support for kernel (#1)([7016588](https://github.com/AbeCoull/prism-q/commit/70165887d9b0ea7f3d9476e46c5583f1f97d5744))

### Performance

- Add better stabilizer perf at higher shot count and benchmarking (#14)([cfe251d](https://github.com/AbeCoull/prism-q/commit/cfe251d44c5df1b3741c4d31de29ca4eb05ab06b))
- Optimize stabilizer measurement and Gaussian elimination (#6)([6ff849b](https://github.com/AbeCoull/prism-q/commit/6ff849b0259e75973302aa12b70ee8ab03503a1c))
- Cache fusion across shots in run_shots_with slow path (#5)([7a0f7b9](https://github.com/AbeCoull/prism-q/commit/7a0f7b91dcfc8d4659fd820953c94bb435fab17c))
- Optimize rowmul phase and inline measurement rowmul (#3)([c579931](https://github.com/AbeCoull/prism-q/commit/c5799311309ea1f8beb95857076995dcab12d3a1))

### Refactor

- Move items to shared file path and fix visibility (#17)([1583b9a](https://github.com/AbeCoull/prism-q/commit/1583b9a3eced48274a4c44245b1e2f30ddbec13e))
- Clean up the way users interface with the package (#16)([263ecdc](https://github.com/AbeCoull/prism-q/commit/263ecdc81109f4c1010fe21f1b0930925520df3e))
- Split larger files and better organize dispatch utils (#15)([bca4c1d](https://github.com/AbeCoull/prism-q/commit/bca4c1d165c69fe223c604bb74f55bc4e474d17b))
- Add nullAccum for testing paths and speed up histogram (#13)([9846b5f](https://github.com/AbeCoull/prism-q/commit/9846b5f43bb7a896eed5d66746f0bfc600edcab0))
- Rewriting to speed up shots at higher values and changing output type (#10)([b3f1ab5](https://github.com/AbeCoull/prism-q/commit/b3f1ab55dfc09685975743a7065c326f9861e8d2))
- Replace quasi_prob with unified SPP/SPD backends (#9)([c1e1d25](https://github.com/AbeCoull/prism-q/commit/c1e1d25744e2b746e5a1853850db50edaca804fa))

### `fix

- Fusion pass fixes with temporal blocking (#8)([eb9fc76](https://github.com/AbeCoull/prism-q/commit/eb9fc762a122e66903defb793a1345b3b3e2a5ad))

