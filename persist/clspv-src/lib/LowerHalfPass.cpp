// Copyright 2026 The Clspv Authors. All rights reserved.

#include "LowerHalfPass.h"

#include "Constants.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/Pass.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;

namespace {

Type *HalfBitsType(Type *Ty) {
  if (Ty->isHalfTy())
    return Type::getInt16Ty(Ty->getContext());
  if (auto *VT = dyn_cast<FixedVectorType>(Ty)) {
    if (VT->getElementType()->isHalfTy())
      return FixedVectorType::get(Type::getInt16Ty(Ty->getContext()),
                                  VT->getNumElements());
  }
  return Ty;
}

bool ContainsHalf(Type *Ty) {
  if (Ty->isHalfTy())
    return true;
  if (auto *VT = dyn_cast<FixedVectorType>(Ty))
    return VT->getElementType()->isHalfTy();
  return false;
}

// Recursive layout-preserving replacement used for pointer address
// calculations (GEP source element types) that mention half in aggregates.
Type *ReplaceHalfInType(Type *Ty) {
  if (Ty->isHalfTy())
    return Type::getInt16Ty(Ty->getContext());
  if (auto *VT = dyn_cast<FixedVectorType>(Ty)) {
    if (VT->getElementType()->isHalfTy())
      return FixedVectorType::get(Type::getInt16Ty(Ty->getContext()),
                                  VT->getNumElements());
    return Ty;
  }
  if (auto *AT = dyn_cast<ArrayType>(Ty)) {
    Type *Elem = ReplaceHalfInType(AT->getElementType());
    if (Elem != AT->getElementType())
      return ArrayType::get(Elem, AT->getNumElements());
    return Ty;
  }
  if (auto *ST = dyn_cast<StructType>(Ty)) {
    bool Changed = false;
    SmallVector<Type *, 8> Elems;
    for (Type *ElemTy : ST->elements()) {
      Type *NewElem = ReplaceHalfInType(ElemTy);
      Changed |= (NewElem != ElemTy);
      Elems.push_back(NewElem);
    }
    if (Changed)
      return StructType::get(Ty->getContext(), Elems, ST->isPacked());
    return Ty;
  }
  return Ty;
}

bool TypeContainsHalf(Type *Ty) {
  if (Ty->isHalfTy())
    return true;
  if (auto *VT = dyn_cast<FixedVectorType>(Ty))
    return VT->getElementType()->isHalfTy();
  if (auto *AT = dyn_cast<ArrayType>(Ty))
    return TypeContainsHalf(AT->getElementType());
  if (auto *ST = dyn_cast<StructType>(Ty)) {
    for (Type *ElemTy : ST->elements())
      if (TypeContainsHalf(ElemTy))
        return true;
    return false;
  }
  return false;
}

bool IsHalfBits(Type *Ty) {
  if (Ty->isIntegerTy(16))
    return true;
  if (auto *VT = dyn_cast<FixedVectorType>(Ty))
    return VT->getElementType()->isIntegerTy(16);
  return false;
}

Value *HalfConstantBits(Constant *C) {
  Type *Ty = C->getType();
  if (!ContainsHalf(Ty))
    return nullptr;
  if (auto *CFP = dyn_cast<ConstantFP>(C)) {
    if (CFP->getType()->isHalfTy()) {
      uint64_t Bits = CFP->getValueAPF().bitcastToAPInt().getZExtValue();
      return ConstantInt::get(Type::getInt16Ty(C->getContext()), Bits);
    }
  }
  if (auto *VT = dyn_cast<FixedVectorType>(Ty)) {
    ElementCount EC = VT->getElementCount();
    Type *I16 = Type::getInt16Ty(C->getContext());
    Type *BitsVT = FixedVectorType::get(I16, EC.getKnownMinValue());
    unsigned N = EC.getKnownMinValue();
    if (C->isNullValue())
      return Constant::getNullValue(BitsVT);
    if (auto *CA = dyn_cast<ConstantAggregate>(C)) {
      std::vector<Constant *> Elems;
      Elems.reserve(N);
      for (unsigned i = 0; i < N; ++i) {
        auto *Elem = dyn_cast<Constant>(CA->getOperand(i));
        if (!Elem)
          return nullptr;
        Value *Bits = HalfConstantBits(Elem);
        if (!Bits)
          return nullptr;
        Elems.push_back(cast<Constant>(Bits));
      }
      return ConstantVector::get(Elems);
    }
    if (auto *CDS = dyn_cast<ConstantDataSequential>(C)) {
      std::vector<Constant *> Elems;
      Elems.reserve(N);
      for (unsigned i = 0; i < N; ++i) {
        Value *Bits = HalfConstantBits(CDS->getElementAsConstant(i));
        if (!Bits)
          return nullptr;
        Elems.push_back(cast<Constant>(Bits));
      }
      return ConstantVector::get(Elems);
    }
  }
  if (isa<UndefValue>(C) || isa<PoisonValue>(C))
    return Constant::getNullValue(HalfBitsType(Ty));
  return nullptr;
}

Value *ConvertBitsToFloat(Value *Bits, Type *DstTy, Instruction *InsertBefore) {
  auto *M = InsertBefore->getParent()->getParent()->getParent();
  LLVMContext &Ctx = M->getContext();
  Type *FloatTy = Type::getFloatTy(Ctx);
  Type *Float2Ty = FixedVectorType::get(FloatTy, 2);
  FunctionCallee Fn = M->getOrInsertFunction(
      clspv::UnpackFunction(), FunctionType::get(Float2Ty, Type::getInt32Ty(Ctx), false));

  auto ConvertScalar = [&](Value *Bits16, IRBuilder<> &B) -> Value * {
    Value *Z = B.CreateZExt(Bits16, Type::getInt32Ty(Ctx));
    CallInst *Call = B.CreateCall(Fn, {Z});
    Call->setCallingConv(CallingConv::SPIR_FUNC);
    return B.CreateExtractElement(Call, B.getInt32(0));
  };

  IRBuilder<> B(InsertBefore);
  if (!DstTy->isVectorTy()) {
    return ConvertScalar(Bits, B);
  }
  auto *VecTy = cast<FixedVectorType>(DstTy);
  Value *Result = PoisonValue::get(VecTy);
  for (unsigned i = 0; i < VecTy->getNumElements(); ++i) {
    Value *Elem = B.CreateExtractElement(Bits, (uint64_t)i);
    Value *F = ConvertScalar(Elem, B);
    Result = B.CreateInsertElement(Result, F, (uint64_t)i);
  }
  return Result;
}

// Software RNE f32 -> f16, matching the bit-exact helper the engine's kernels use.
// PackHalf2x16 rounds toward zero on some Vulkan implementations when shaderFloat16
// is disabled, so lower the conversion explicitly instead of relying on the driver.
Value *ConvertScalarFloatToBits(Value *FVal, Instruction *InsertBefore) {
  Value *F = FVal;
  if (F->getType()->isVectorTy()) {
    // Caller handles vectors element-wise.
    llvm_unreachable("scalar expected");
  }
  LLVMContext &Ctx = InsertBefore->getContext();
  Type *I32 = Type::getInt32Ty(Ctx);
  IRBuilder<> B(InsertBefore);
  auto C = [&](uint32_t v) { return ConstantInt::get(I32, v); };

  Value *x = B.CreateBitCast(F, I32);
  Value *sign = B.CreateAnd(B.CreateLShr(x, C(16)), C(0x8000u));
  Value *rawexp = B.CreateAnd(B.CreateLShr(x, C(23)), C(0xFFu));
  Value *man = B.CreateAnd(x, C(0x7FFFFFu));
  Value *exp = B.CreateSub(rawexp, C(112u)); // rawexp - 127 + 15

  // Normal path.
  Value *h_norm = B.CreateOr(
      sign, B.CreateOr(B.CreateShl(exp, C(10)), B.CreateLShr(man, C(13))));
  Value *rem_norm = B.CreateAnd(man, C(0x1FFFu));
  Value *round_norm = B.CreateOr(
      B.CreateICmpUGT(rem_norm, C(0x1000u)),
      B.CreateAnd(B.CreateICmpEQ(rem_norm, C(0x1000u)),
                  B.CreateICmpNE(B.CreateAnd(h_norm, C(1u)), C(0u))));
  h_norm = B.CreateSelect(round_norm, B.CreateAdd(h_norm, C(1u)), h_norm);

  // Subnormal path: clamp the shift so speculative lane evaluation cannot create
  // poison; the result is used only when 0 >= exp >= -10.
  Value *sh_raw = B.CreateSub(C(14u), exp);
  Value *sh_lt1 = B.CreateICmpSLT(sh_raw, C(1u));
  Value *sh_gt31 = B.CreateICmpSGT(sh_raw, C(31u));
  Value *sh = B.CreateSelect(sh_lt1, C(1u),
                             B.CreateSelect(sh_gt31, C(31u), sh_raw));
  Value *m_sub = B.CreateOr(man, C(0x800000u));
  Value *h_sub = B.CreateAnd(B.CreateLShr(m_sub, sh), C(0x3FFu));
  Value *one_sh = B.CreateShl(C(1u), sh);
  Value *half = B.CreateShl(C(1u), B.CreateSub(sh, C(1u)));
  Value *rem_sub = B.CreateAnd(m_sub, B.CreateSub(one_sh, C(1u)));
  Value *round_sub = B.CreateOr(
      B.CreateICmpUGT(rem_sub, half),
      B.CreateAnd(B.CreateICmpEQ(rem_sub, half),
                  B.CreateICmpNE(B.CreateAnd(h_sub, C(1u)), C(0u))));
  h_sub = B.CreateSelect(round_sub, B.CreateAdd(h_sub, C(1u)), h_sub);
  Value *r_sub = B.CreateOr(sign, h_sub);

  Value *r_under = sign;
  Value *r_exp_le0 = B.CreateSelect(B.CreateICmpSLT(exp, C(-10)), r_under, r_sub);
  Value *r_overflow = B.CreateOr(sign, C(0x7C00u));
  Value *r_finite = B.CreateSelect(B.CreateICmpSGE(exp, C(31)), r_overflow,
                                   B.CreateSelect(B.CreateICmpSLE(exp, C(0)),
                                                  r_exp_le0, h_norm));
  Value *r_inf_nan = B.CreateOr(
      sign, B.CreateOr(C(0x7C00u),
                       B.CreateSelect(B.CreateICmpNE(man, C(0u)), C(0x200u),
                                      C(0u))));
  Value *r = B.CreateSelect(B.CreateICmpEQ(rawexp, C(0xFFu)), r_inf_nan, r_finite);
  return B.CreateTrunc(r, Type::getInt16Ty(Ctx));
}

Value *ConvertFloatToBits(Value *F, Type *BitsTy, Instruction *InsertBefore) {
  IRBuilder<> B(InsertBefore);
  if (!BitsTy->isVectorTy()) {
    return ConvertScalarFloatToBits(F, InsertBefore);
  }
  auto *VecTy = cast<FixedVectorType>(BitsTy);
  Value *Result = PoisonValue::get(VecTy);
  for (unsigned i = 0; i < VecTy->getNumElements(); ++i) {
    Value *Elem = B.CreateExtractElement(F, (uint64_t)i);
    Value *Bits = ConvertScalarFloatToBits(Elem, InsertBefore);
    Result = B.CreateInsertElement(Result, Bits, (uint64_t)i);
  }
  return Result;
}

Value *ToBitsValue(Value *V, Instruction *InsertBefore) {
  if (!ContainsHalf(V->getType()))
    return V;
  if (auto *C = dyn_cast<Constant>(V))
    return HalfConstantBits(C);
  return nullptr;
}

} // namespace

PreservedAnalyses clspv::LowerHalfPass::run(Module &M,
                                            ModuleAnalysisManager &) {
  PreservedAnalyses PA;
  for (Function &F : M) {
    if (F.isDeclaration())
      continue;
    bool Changed = true;
    unsigned Iter = 0;
    while (Changed) {
      Changed = false;
      if (++Iter > 1000) {
        llvm::errs() << "LowerHalfPass: failed to reach fixed point\n";
        break;
      }
      for (BasicBlock &BB : F) {
        for (auto It = BB.begin(), E = BB.end(); It != E;) {
          Instruction *I = &*It++;
          if (auto *LI = dyn_cast<LoadInst>(I)) {
            if (ContainsHalf(LI->getType())) {
              Type *NT = HalfBitsType(LI->getType());
              IRBuilder<> B(LI);
              LoadInst *NL = B.CreateLoad(NT, LI->getPointerOperand(),
                                           LI->isVolatile(), LI->getName());
              NL->setAlignment(LI->getAlign());
              NL->copyMetadata(*LI);
              LI->replaceAllUsesWith(NL);
              LI->eraseFromParent();
              Changed = true;
            }
          } else if (auto *SI = dyn_cast<StoreInst>(I)) {
            Value *Val = SI->getValueOperand();
            if (ContainsHalf(Val->getType())) {
              Value *Bits = ToBitsValue(Val, SI);
              if (!Bits)
                continue;
              SI->setOperand(0, Bits);
              Changed = true;
            }
          } else if (auto *GEP = dyn_cast<GetElementPtrInst>(I)) {
            Type *SrcTy = GEP->getSourceElementType();
            if (TypeContainsHalf(SrcTy)) {
              Type *NewSrcTy = ReplaceHalfInType(SrcTy);
              SmallVector<Value *, 8> Idxs(GEP->indices());
              IRBuilder<> B(GEP);
              auto *NG = B.CreateGEP(NewSrcTy, GEP->getPointerOperand(), Idxs,
                                     "", GEP->isInBounds());
              GEP->replaceAllUsesWith(NG);
              GEP->eraseFromParent();
              Changed = true;
            }
          } else if (auto *BI = dyn_cast<BitCastInst>(I)) {
            Value *Src = BI->getOperand(0);
            if (ContainsHalf(Src->getType()) || ContainsHalf(BI->getType())) {
              Value *Bits = ToBitsValue(Src, BI);
              if (!Bits)
                continue;
              Type *DstBits = HalfBitsType(BI->getType());
              Value *NewVal = Bits;
              if (Bits->getType() != DstBits) {
                if (Bits->getType()->getPrimitiveSizeInBits() !=
                    DstBits->getPrimitiveSizeInBits())
                  continue;
                NewVal = new BitCastInst(Bits, DstBits, "", BI->getIterator());
              }
              BI->replaceAllUsesWith(NewVal);
              BI->eraseFromParent();
              Changed = true;
            }
          } else if (auto *FE = dyn_cast<FPExtInst>(I)) {
            Value *Src = FE->getOperand(0);
            if (ContainsHalf(Src->getType()) || IsHalfBits(Src->getType())) {
              Value *Bits = ToBitsValue(Src, FE);
              if (!Bits)
                continue;
              Value *NewVal = ConvertBitsToFloat(Bits, FE->getType(), FE);
              FE->replaceAllUsesWith(NewVal);
              FE->eraseFromParent();
              Changed = true;
            }
          } else if (auto *FT = dyn_cast<FPTruncInst>(I)) {
            Type *DstTy = FT->getType();
            if (ContainsHalf(DstTy) || IsHalfBits(DstTy)) {
              Type *BitsTy = HalfBitsType(DstTy);
              Value *NewVal =
                  ConvertFloatToBits(FT->getOperand(0), BitsTy, FT);
              FT->replaceAllUsesWith(NewVal);
              FT->eraseFromParent();
              Changed = true;
            }
          } else if (auto *PHI = dyn_cast<PHINode>(I)) {
            if (ContainsHalf(PHI->getType())) {
              Type *BitsTy = HalfBitsType(PHI->getType());
              bool Ready = true;
              for (unsigned i = 0; i < PHI->getNumIncomingValues(); ++i) {
                Value *Inc = PHI->getIncomingValue(i);
                if (ContainsHalf(Inc->getType()) && !ToBitsValue(Inc, PHI))
                  Ready = false;
              }
              if (!Ready)
                continue;
              SmallVector<std::pair<Value *, BasicBlock *>, 8> Incoming;
              for (unsigned i = 0; i < PHI->getNumIncomingValues(); ++i) {
                Value *Inc = PHI->getIncomingValue(i);
                if (ContainsHalf(Inc->getType()))
                  Inc = ToBitsValue(Inc, PHI);
                Incoming.emplace_back(Inc, PHI->getIncomingBlock(i));
              }
              PHINode *NewPhi = PHINode::Create(BitsTy, PHI->getNumIncomingValues(),
                                                PHI->getName(), PHI->getIterator());
              for (auto &P : Incoming)
                NewPhi->addIncoming(P.first, P.second);
              PHI->replaceAllUsesWith(NewPhi);
              PHI->eraseFromParent();
              Changed = true;
            }
          } else if (auto *SI = dyn_cast<SelectInst>(I)) {
            if (ContainsHalf(SI->getType())) {
              Value *T = SI->getTrueValue();
              Value *Fv = SI->getFalseValue();
              if (ContainsHalf(T->getType()))
                T = ToBitsValue(T, SI);
              if (ContainsHalf(Fv->getType()))
                Fv = ToBitsValue(Fv, SI);
              if (!T || !Fv)
                continue;
              Type *BitsTy = HalfBitsType(SI->getType());
              if (T->getType() != BitsTy || Fv->getType() != BitsTy)
                continue;
              SelectInst *NS = SelectInst::Create(SI->getCondition(), T, Fv,
                                                  SI->getName(), SI->getIterator());
              SI->replaceAllUsesWith(NS);
              SI->eraseFromParent();
              Changed = true;
            }
          } else if (auto *EE = dyn_cast<ExtractElementInst>(I)) {
            if (ContainsHalf(EE->getType())) {
              Value *Vec = EE->getVectorOperand();
              if (ContainsHalf(Vec->getType())) {
                Value *Bits = ToBitsValue(Vec, EE);
                if (!Bits)
                  continue;
                Value *NE = ExtractElementInst::Create(Bits, EE->getIndexOperand(),
                                                       "", EE->getIterator());
                EE->replaceAllUsesWith(NE);
                EE->eraseFromParent();
                Changed = true;
              } else if (IsHalfBits(Vec->getType())) {
                Value *NE = ExtractElementInst::Create(Vec, EE->getIndexOperand(),
                                                       "", EE->getIterator());
                EE->replaceAllUsesWith(NE);
                EE->eraseFromParent();
                Changed = true;
              }
            }
          } else if (auto *IE = dyn_cast<InsertElementInst>(I)) {
            if (ContainsHalf(IE->getType())) {
              Value *Vec = IE->getOperand(0);
              Value *Elem = IE->getOperand(1);
              if (IsHalfBits(Vec->getType()) && ContainsHalf(Elem->getType())) {
                Value *Bits = ToBitsValue(Elem, IE);
                if (!Bits)
                  continue;
                InsertElementInst *NI = InsertElementInst::Create(
                    Vec, Bits, IE->getOperand(2), "", IE->getIterator());
                IE->replaceAllUsesWith(NI);
                IE->eraseFromParent();
                Changed = true;
              }
            }
          }
        }
      }
    }
  }

  // Report any remaining half-typed values hidden in function signatures.
  for (Function &F : M) {
    if (ContainsHalf(F.getReturnType())) {
      llvm::errs() << "LowerHalfPass: unsupported half return in function "
                   << F.getName() << "\n";
    }
    for (auto &Arg : F.args()) {
      if (ContainsHalf(Arg.getType())) {
        llvm::errs() << "LowerHalfPass: unsupported half argument in function "
                     << F.getName() << "\n";
      }
    }
  }
  return PA;
}
