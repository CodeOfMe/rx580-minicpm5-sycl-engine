// Copyright 2026 The Clspv Authors. All rights reserved.

#include "llvm/IR/Module.h"
#include "llvm/IR/PassManager.h"

#ifndef _CLSPV_LIB_LOWER_HALF_PASS_H
#define _CLSPV_LIB_LOWER_HALF_PASS_H

namespace clspv {
struct LowerHalfPass : llvm::OptionalPassInfoMixin<LowerHalfPass> {
  llvm::PreservedAnalyses run(llvm::Module &M, llvm::ModuleAnalysisManager &);
};
} // namespace clspv

#endif
