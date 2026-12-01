// QuEST comparator for the cross-simulator comparison harness, driven through
// the same gate-list protocol as tools/compare_runner.rs:
//
//   quest_runner time|dm-time <iterations>              (gate list on stdin)
//   quest_runner probabilities|dm-probabilities <path>  (gate list on stdin)
//   quest_runner version
//
// The timed region covers register allocation, gate execution, and probability
// readout. OpenMP reads OMP_NUM_THREADS for the thread count.

#include <quest.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

enum class OpKind { H, Cx, Swap, Rx, Ry, Rz, Cp, Rzz };
enum class NoiseKind { Depol1, AmpDamp1, Depol2 };

struct Op {
    OpKind kind;
    int a;
    int b;
    double angle;
};

struct NoiseOp {
    NoiseKind kind;
    double rate;
};

struct Program {
    int numQubits = 0;
    std::vector<NoiseOp> noise;
    std::vector<Op> ops;
};

[[noreturn]] void fail(int code, const std::string& message) {
    std::cerr << message << "\n";
    std::exit(code);
}

void checkQubit(int q, int n, const std::string& line) {
    if (q < 0 || q >= n) fail(3, "qubit out of range in `" + line + "`");
}

Program parseGateList(std::istream& in) {
    Program program;
    std::string line;
    bool header = false;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string name;
        if (!(fields >> name)) continue;
        if (!header) {
            if (name != "qubits" || !(fields >> program.numQubits)) fail(3, "expected `qubits N`");
            if (program.numQubits < 1 || program.numQubits > 62) {
                fail(3, "numQubits must be in [1, 62]");
            }
            header = true;
            continue;
        }
        if (name == "noise_1q" || name == "noise_2q") {
            std::string kind;
            double rate = 0.0;
            if (!(fields >> kind >> rate)) fail(3, "malformed " + name + " line `" + line + "`");
            if (name == "noise_1q" && kind == "depol") {
                program.noise.push_back({NoiseKind::Depol1, rate});
            } else if (name == "noise_1q" && kind == "amp_damp") {
                program.noise.push_back({NoiseKind::AmpDamp1, rate});
            } else if (name == "noise_2q" && kind == "depol") {
                program.noise.push_back({NoiseKind::Depol2, rate});
            } else {
                fail(3, "unsupported noise directive `" + name + " " + kind + "`");
            }
            continue;
        }
        Op op{};
        bool twoQubit = false;
        if (name == "h") {
            op.kind = OpKind::H;
            fields >> op.a;
        } else if (name == "cx") {
            op.kind = OpKind::Cx;
            fields >> op.a >> op.b;
            twoQubit = true;
        } else if (name == "swap") {
            op.kind = OpKind::Swap;
            fields >> op.a >> op.b;
            twoQubit = true;
        } else if (name == "rx") {
            op.kind = OpKind::Rx;
            fields >> op.a >> op.angle;
        } else if (name == "ry") {
            op.kind = OpKind::Ry;
            fields >> op.a >> op.angle;
        } else if (name == "rz") {
            op.kind = OpKind::Rz;
            fields >> op.a >> op.angle;
        } else if (name == "cp") {
            op.kind = OpKind::Cp;
            fields >> op.a >> op.b >> op.angle;
            twoQubit = true;
        } else if (name == "rzz") {
            op.kind = OpKind::Rzz;
            fields >> op.a >> op.b >> op.angle;
            twoQubit = true;
        } else {
            fail(3, "unsupported gate line `" + line + "`");
        }
        if (fields.fail()) fail(3, "malformed gate line `" + line + "`");
        checkQubit(op.a, program.numQubits, line);
        if (twoQubit) {
            checkQubit(op.b, program.numQubits, line);
            if (op.a == op.b) fail(3, "repeated qubit in `" + line + "`");
        }
        program.ops.push_back(op);
    }
    if (!header) fail(3, "empty gate list");
    return program;
}

struct Probs {
    std::unique_ptr<double[]> data;
    size_t size;
};

const char* simulatorName(bool dm) {
#ifdef QUEST_RUNNER_GPU
    return dm ? "quest-dm-gpu" : "quest-gpu";
#else
    return dm ? "quest-dm" : "quest";
#endif
}

double elapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::string jsonEscape(const char* s) {
    std::string out;
    for (const unsigned char* c = reinterpret_cast<const unsigned char*>(s); *c; ++c) {
        if (*c == '\\' || *c == '"') {
            out += '\\';
            out += static_cast<char>(*c);
        } else if (*c == '\n') {
            out += "\\n";
        } else if (*c == '\r') {
            out += "\\r";
        } else if (*c == '\t') {
            out += "\\t";
        } else if (*c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", *c);
            out += buf;
        } else {
            out += static_cast<char>(*c);
        }
    }
    return out;
}

Probs run(const Program& program, bool densityMatrix = false) {
    QuESTEnv env = getQuESTEnv();
    Qureg qureg;
    if (densityMatrix) {
        qureg = createCustomQureg(program.numQubits, 1, env.isDistributed, env.isGpuAccelerated, env.isMultithreaded);
    } else {
#ifdef QUEST_RUNNER_GPU
        qureg = createForcedQureg(program.numQubits);
#else
        qureg = createQureg(program.numQubits);
#endif
    }
    for (const Op& op : program.ops) {
        bool isTwoQubit = false;
        switch (op.kind) {
            case OpKind::H: applyHadamard(qureg, op.a); break;
            case OpKind::Cx: applyControlledPauliX(qureg, op.a, op.b); isTwoQubit = true; break;
            case OpKind::Swap: applySwap(qureg, op.a, op.b); isTwoQubit = true; break;
            case OpKind::Rx: applyRotateX(qureg, op.a, op.angle); break;
            case OpKind::Ry: applyRotateY(qureg, op.a, op.angle); break;
            case OpKind::Rz: applyRotateZ(qureg, op.a, op.angle); break;
            case OpKind::Cp: applyTwoQubitPhaseShift(qureg, op.a, op.b, op.angle); isTwoQubit = true; break;
            case OpKind::Rzz: {
                int targets[2] = {op.a, op.b};
                applyPhaseGadget(qureg, targets, 2, op.angle);
                isTwoQubit = true;
                break;
            }
        }
        if (densityMatrix && !program.noise.empty()) {
            for (const NoiseOp& n : program.noise) {
                if (isTwoQubit && n.kind == NoiseKind::Depol2 && n.rate > 0.0) {
                    mixTwoQubitDepolarising(qureg, op.a, op.b, n.rate);
                } else if (!isTwoQubit && n.kind == NoiseKind::Depol1 && n.rate > 0.0) {
                    mixDepolarising(qureg, op.a, n.rate);
                } else if (!isTwoQubit && n.kind == NoiseKind::AmpDamp1 && n.rate > 0.0) {
                    mixDamping(qureg, op.a, n.rate);
                }
            }
        }
    }
    const size_t numProbs = static_cast<size_t>(1ULL << program.numQubits);
    Probs probs{std::unique_ptr<double[]>(new double[numProbs]), numProbs};
    double* out = probs.data.get();
#ifndef QUEST_RUNNER_GPU
    if (!densityMatrix) {
        const qcomp* amps = qureg.cpuAmps;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (qindex i = 0; i < qureg.numAmps; ++i) {
            const double re = std::real(amps[i]);
            const double im = std::imag(amps[i]);
            out[i] = re * re + im * im;
        }
        destroyQureg(qureg);
        return probs;
    }
#endif
    std::vector<int> qubits(static_cast<size_t>(program.numQubits));
    for (int i = 0; i < program.numQubits; ++i) qubits[static_cast<size_t>(i)] = i;
    calcProbsOfAllMultiQubitOutcomes(out, qureg, qubits.data(), program.numQubits);
    destroyQureg(qureg);
    return probs;
}

int threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void printTimes(const Program& program, bool dm, const std::vector<double>& times) {
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::printf(
        "{\"schema\":\"prismq-compare-runner/2\",\"simulator\":\"%s\",\"version\":\"%s\","
        "\"num_qubits\":%d,\"num_operations\":%zu,\"threads\":\"%d\",\"median_ms\":%.4f,"
        "\"min_ms\":%.4f,\"times_ms\":[",
        simulatorName(dm), QUEST_RUNNER_TAG, program.numQubits, program.ops.size(), threads(),
        sorted[sorted.size() / 2], sorted.front());
    for (size_t i = 0; i < times.size(); ++i) std::printf("%s%.4f", i ? "," : "", times[i]);
    std::printf("]}\n");
}

[[noreturn]] void usage() {
    fail(1,
         "Usage: quest_runner time|dm-time <iterations>              (gate list on stdin)\n"
         "       quest_runner probabilities|dm-probabilities <path>  (gate list on stdin)\n"
         "       quest_runner version");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) usage();
    const std::string command = argv[1];
    if (command == "version") {
        std::printf("{\"simulator\":\"%s\",\"version\":\"%s\",\"build\":\"%s\"}\n", simulatorName(false),
                    QUEST_RUNNER_TAG, QUEST_RUNNER_BUILD);
        return 0;
    }
    if (argc != 3) usage();
    const bool dm = (command == "dm-time" || command == "dm-probabilities");
    const bool isTime = (command == "time" || command == "dm-time");
    const bool isProbs = (command == "probabilities" || command == "dm-probabilities");
    if (!isTime && !isProbs) usage();

    initQuESTEnv();
    const Program program = parseGateList(std::cin);
    if (!dm && !program.noise.empty()) {
        finalizeQuESTEnv();
        fail(3, "statevector mode does not support noise directives; use dm-time or dm-probabilities");
    }
    if (isTime) {
        const int iterations = std::atoi(argv[2]);
        if (iterations <= 0) usage();
        volatile double sink = run(program, dm).data[0];
        std::vector<double> times;
        times.reserve(static_cast<size_t>(iterations));
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            Probs probs = run(program, dm);
            times.push_back(elapsedMs(start));
            sink = probs.data[0];
        }
        (void)sink;
        printTimes(program, dm, times);
    } else {
        const auto start = std::chrono::steady_clock::now();
        Probs probs = run(program, dm);
        const double first_ms = elapsedMs(start);
        std::ofstream out(argv[2], std::ios::binary);
        out.write(reinterpret_cast<const char*>(probs.data.get()),
                  static_cast<std::streamsize>(probs.size * sizeof(double)));
        if (!out) fail(4, "failed to write the probability vector");
        std::printf(
            "{\"schema\":\"prismq-compare-runner/2\",\"simulator\":\"%s\",\"num_qubits\":%d,"
            "\"num_operations\":%zu,\"length\":%zu,\"dtype\":\"<f8\",\"path\":\"%s\",\"first_ms\":%.4f}\n",
            simulatorName(dm), program.numQubits, program.ops.size(), probs.size, jsonEscape(argv[2]).c_str(),
            first_ms);
    }
    finalizeQuESTEnv();
    return 0;
}
