// Direct GPU probability readout for quest_runner when built with CUDA.
// Replaces QuEST's generic calcProbsOfAllMultiQubitOutcomes kernel,
// which loops over bits per amplitude and calls atomicAdd even when reading all qubits.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace {

__global__ void svProbsKernel(const double2* __restrict__ amps, double* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const double2 a = amps[i];
        out[i] = a.x * a.x + a.y * a.y;
    }
}

__global__ void dmProbsKernel(const double2* __restrict__ amps, double* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = amps[i * (n + 1)].x;
    }
}

void checkCuda(cudaError_t err, const char* step) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s failed: %s\n", step, cudaGetErrorString(err));
        std::exit(4);
    }
}

}  // namespace

extern "C" void questGpuReadoutProbs(const void* gpuAmps, double* hostOut, size_t numProbs, bool densityMatrix) {
    double* devProbs = nullptr;
    const size_t bytes = numProbs * sizeof(double);
    checkCuda(cudaMalloc(&devProbs, bytes), "cudaMalloc");
    const unsigned int threads = 256;
    const unsigned int blocks = static_cast<unsigned int>((numProbs + threads - 1) / threads);
    const auto* amps = static_cast<const double2*>(gpuAmps);
    if (densityMatrix) {
        dmProbsKernel<<<blocks, threads>>>(amps, devProbs, numProbs);
    } else {
        svProbsKernel<<<blocks, threads>>>(amps, devProbs, numProbs);
    }
    checkCuda(cudaGetLastError(), "kernel launch");
    checkCuda(cudaMemcpy(hostOut, devProbs, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy");
    checkCuda(cudaFree(devProbs), "cudaFree");
}
