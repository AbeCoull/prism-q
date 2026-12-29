# Run the GPU golden suites against a real device.
#
# Usage:   powershell -ExecutionPolicy Bypass -File scripts\test-gpu.ps1
#
# tests/golden_gpu.rs, tests/golden_gpu_real.rs, tests/golden_gpu_density_matrix.rs,
# tests/golden_gpu_spectral_dm.rs, tests/golden_gpu_supersite.rs, tests/golden_gpu_pauli_path.rs, and tests/golden_gpu_adjoint.rs compare device against host for every gate, channel, and fusion shape. The lib's gpu_scaffold tests
# round-trip a state through the device, and the lib tests under src/gpu/ (gpu::)
# cover the device sampler walk, the kernels and the NVRTC image cache.
# tests/gpu_pass_census.rs checks the launch, pass and drain counters behind
# bench-internal, tests/session_and_primitives.rs exercises GPU sessions and
# device-resident checkpoints, the integration binary's device_plan_ test checks a
# device plan against its execution, and lib GPU tests cover PTM density matrix,
# distributed GPU shards, trajectory GPU reseeding, and lazy stabilizer GPU paths.
# Every GPU test fails when no CUDA device opens (PRISM_ALLOW_NO_GPU is cleared and
# PRISM_REQUIRE_GPU is set to 1).
# CI never opens a device (the gpu-check job runs the device-free kernel
# name registry test only), so run this on a host with a card before merging a
# change to device code (src/gpu/ and the gpu modules elsewhere), the gate
# set (src/gates/mod.rs, data.rs), the fusion passes the device profile runs
# (src/circuit/fusion/ and its phase, rzz, and stage passes), or the diagonal
# batch tables the kernels read. Any of those can break the device path while every
# CPU gate stays green; scripts/pre_pr.sh prints this run as owed for each of them.

$ErrorActionPreference = 'Stop'
$clock = [System.Diagnostics.Stopwatch]::StartNew()

function Resolve-Nvrtc12Bin {
    $dll = 'nvrtc64_120_0.dll'
    foreach ($dir in ($env:PATH -split ';')) {
        if ($dir -and (Test-Path (Join-Path $dir $dll) -ErrorAction SilentlyContinue)) {
            return $null
        }
    }
    $globs = @(
        (Join-Path $env:APPDATA 'Python\Python*\site-packages\nvidia\cuda_nvrtc\bin'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python*\Lib\site-packages\nvidia\cuda_nvrtc\bin'),
        'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.*\bin'
    )
    foreach ($glob in $globs) {
        $matches = Get-Item -Path $glob -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
        foreach ($dir in $matches) {
            if (Test-Path (Join-Path $dir.FullName $dll) -ErrorAction SilentlyContinue) {
                return $dir.FullName
            }
        }
    }
    return $null
}

$nvrtcBin = Resolve-Nvrtc12Bin
if ($nvrtcBin) {
    Write-Host "Prepending CUDA 12 NVRTC bin to PATH: $nvrtcBin"
    $env:PATH = "$nvrtcBin;$env:PATH"
}

Remove-Item Env:PRISM_ALLOW_NO_GPU -ErrorAction SilentlyContinue
$env:PRISM_REQUIRE_GPU = '1'
$features = 'parallel gpu distributed bench-internal'
$suites = @('--lib', '--test', 'golden_gpu', '--test', 'golden_gpu_real', '--test', 'golden_gpu_density_matrix', '--test', 'golden_gpu_spectral_dm', '--test', 'golden_gpu_supersite', '--test', 'golden_gpu_pauli_path', '--test', 'golden_gpu_adjoint', '--test', 'golden_gpu_qec', '--test', 'gpu_pass_census', '--test', 'session_and_primitives', '--test', 'integration')
$filter = @('-E', '(kind(test) & not binary(integration) & not binary(session_and_primitives)) | (binary(session_and_primitives) & test(/gpu/)) | (kind(lib) & (test(/gpu_scaffold::/) | test(/^gpu::/) | test(/^backend::ptm_density_matrix::tests::.*(gpu|sim_noisy_density_matrix_routes_ptm)/) | test(/^backend::distributed_statevector::tests::gpu_shards::/) | test(/^engines::trajectory::tests::grouped::gpu_/) | test(/^backend::stabilizer::gpu::/) | test(/^engines::supersite::gpu::/))) | (binary(integration) & test(/::device_plan_/))')

Write-Host "`n== Building GPU golden suites ($features) =="
cargo nextest run --features $features @suites --no-run
if ($LASTEXITCODE -ne 0) { throw "GPU golden suite build failed" }

Write-Host "`n== Running GPU golden suites =="
cargo nextest run --features $features @suites @filter
if ($LASTEXITCODE -ne 0) { throw "GPU golden suites failed" }

$clock.Stop()
Write-Host ("`nAll GPU golden checks passed in {0:N0} s (build plus run)." -f $clock.Elapsed.TotalSeconds)
