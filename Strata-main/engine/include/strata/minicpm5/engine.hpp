// include/strata/minicpm5/engine.hpp - the OpenBMB MiniCPM5-15B-A2.5B (GGUF architecture minicpm5_moe)
// engine path as a library. `strata` hands a minicpm5_moe model to it at the top of main() (the family
// switch in program/generate.cpp), the same shape as the qwen35 path. The implementation (src/minicpm5/
// m5_engine.cpp) drives the Tesla-P4-class CUDA runner in m5_cuda.cu: everything that fits in VRAM runs
// on the GPU, the trailing MoE layers whose experts do not fit spill to mapped host memory and are
// streamed per layer (layered loading), with the GPU doing all of the math.
#pragma once

namespace strata::minicpm5 {

/// The engine's command line. Accepts the model under --model (or -m) and a token-id prompt under
/// --tokens; generation length under --max-new (or -n); context cap under --context (or -c); the VRAM
/// expert budget under --budget-mib (0 = auto). --time prints a prefill/decode timing line. --teacher
/// FILE runs the teacher-forced rank check against a golden-ids file instead of generating. Returns the
/// process exit code. Greedy mode prints PROMPT_IDS / GEN_IDS lines (the oracle-comparable format).
int run(int argc, char ** argv);

}  // namespace strata::minicpm5