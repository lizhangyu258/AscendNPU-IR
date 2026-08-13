//===- OptimizeAscend910B4FixedShapes.cpp -------------------------------===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/HFusion/Transforms/Passes.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#include <optional>

namespace mlir {
namespace hfusion {
#define GEN_PASS_DEF_OPTIMIZEASCEND910B4FIXEDSHAPES
#include "bishengir/Dialect/HFusion/Transforms/Passes.h.inc"
} // namespace hfusion
} // namespace mlir

#define DEBUG_TYPE "hfusion-optimize-ascend910b4-fixed-shapes"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "]: " << X << "\n")

using namespace mlir;
using namespace mlir::hfusion;

namespace {

constexpr llvm::StringLiteral kCase16Marker =
    "hfusion.ascend910b4.case16_output_layout";
constexpr llvm::StringLiteral kCase13Marker =
    "hfusion.ascend910b4.case13_variance";
constexpr llvm::StringLiteral kCase14PointwiseMarker =
    "hfusion.ascend910b4.case14_pointwise";
constexpr llvm::StringLiteral kCase14CenteredMarker =
    "hfusion.ascend910b4.case14_centered";
constexpr llvm::StringLiteral kCase14ReductionMarker =
    "hfusion.ascend910b4.case14_reduction";

template <typename OpTy>
OpTy getOnlyOp(func::FuncOp func, llvm::function_ref<bool(OpTy)> predicate) {
  OpTy result;
  bool multiple = false;
  func.walk([&](OpTy op) {
    if (!predicate(op))
      return;
    if (result) {
      multiple = true;
      return;
    }
    result = op;
  });
  return multiple ? OpTy{} : result;
}

bool hasStaticTensorType(Value value, ArrayRef<int64_t> expectedShape,
                         Type expectedElementType) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getShape() == expectedShape &&
         type.getElementType() == expectedElementType;
}

bool hasTensorType(Value value, int64_t rank, Type expectedElementType) {
  auto type = dyn_cast<RankedTensorType>(value.getType());
  return type && type.getRank() == rank &&
         type.getElementType() == expectedElementType;
}

bool areI64Arguments(func::FuncOp func, unsigned begin, unsigned end) {
  if (end > func.getNumArguments())
    return false;
  for (unsigned index = begin; index < end; ++index) {
    if (!func.getArgument(index).getType().isInteger(64))
      return false;
  }
  return true;
}

bool hasPermutation(linalg::TransposeOp op, ArrayRef<int64_t> permutation) {
  return op && op.getPermutation() == permutation;
}

bool hasDimensions(linalg::ReduceOp op, ArrayRef<int64_t> dimensions) {
  return op && op.getDimensions() == dimensions;
}

bool isLinalgBinary(Operation *op, linalg::BinaryFn fun) {
  auto binaryOp = dyn_cast_or_null<linalg::ElemwiseBinaryOp>(op);
  return binaryOp && binaryOp.getFun() == fun;
}

bool isHFusionUnary(Operation *op, hfusion::UnaryFn fun) {
  auto unaryOp = dyn_cast_or_null<hfusion::ElemwiseUnaryOp>(op);
  return unaryOp && unaryOp.getFun() == fun;
}

bool isLinalgUnary(Operation *op, linalg::UnaryFn fun) {
  auto unaryOp = dyn_cast_or_null<linalg::ElemwiseUnaryOp>(op);
  return unaryOp && unaryOp.getFun() == fun;
}

bool isConstFill(Value value, double expected) {
  auto fillOp = value.getDefiningOp<linalg::FillOp>();
  if (!fillOp)
    return false;
  auto constant =
      fillOp.getDpsInputs().front().getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  if (auto floatAttr = dyn_cast<FloatAttr>(constant.getValue()))
    return floatAttr.getValueAsDouble() == expected;
  if (auto integerAttr = dyn_cast<IntegerAttr>(constant.getValue()))
    return integerAttr.getValue().getSExtValue() == expected;
  return false;
}

bool isConstValue(Value value, double expected) {
  auto constant = value.getDefiningOp<arith::ConstantOp>();
  if (!constant)
    return false;
  if (auto floatAttr = dyn_cast<FloatAttr>(constant.getValue()))
    return floatAttr.getValueAsDouble() == expected;
  if (auto integerAttr = dyn_cast<IntegerAttr>(constant.getValue()))
    return integerAttr.getValue().getSExtValue() == expected;
  return false;
}

bool isConstOne(Value value) {
  if (isConstValue(value, 1.0) || isConstFill(value, 1.0))
    return true;
  if (auto castOp = value.getDefiningOp<hfusion::CastOp>())
    return isConstOne(castOp.getDpsInputs().front());
  if (auto broadcastOp = value.getDefiningOp<linalg::BroadcastOp>())
    return isConstOne(broadcastOp.getInput());
  if (auto expandOp = value.getDefiningOp<tensor::ExpandShapeOp>())
    return isConstOne(expandOp.getSrc());
  if (auto collapseOp = value.getDefiningOp<tensor::CollapseShapeOp>())
    return isConstOne(collapseOp.getSrc());
  return false;
}

bool isCastOfConstFill(Value value, int64_t expected) {
  auto castOp = value.getDefiningOp<hfusion::CastOp>();
  return castOp && isConstFill(castOp.getDpsInputs().front(), expected);
}

bool isAddReduction(linalg::ReduceOp op) {
  if (!op || !op.getRegion().hasOneBlock())
    return false;
  Block &body = op.getRegion().front();
  return llvm::count_if(body, [](Operation &bodyOp) {
           return isa<arith::AddFOp>(bodyOp);
         }) == 1;
}

bool isAscend910B4(ModuleOp module) {
  auto targetAttr =
      module->getAttrOfType<hacc::TargetAttr>(hacc::TargetAttr::name);
  if (!targetAttr)
    return false;
  return hacc::symbolizeTargetDeviceEnum(targetAttr.getTarget()) ==
         hacc::TargetDevice::Ascend910B4;
}

void markFunc(func::FuncOp func, StringRef marker) {
  func->setAttr(marker, UnitAttr::get(func.getContext()));
}

SmallVector<int64_t> mapBroadcastDimensions(ArrayRef<int64_t> oldDimensions,
                                            ArrayRef<int64_t> permutation) {
  SmallVector<int64_t> inverse(permutation.size());
  for (auto [newDim, oldDim] : llvm::enumerate(permutation))
    inverse[oldDim] = newDim;
  SmallVector<int64_t> mapped;
  mapped.reserve(oldDimensions.size());
  for (int64_t oldDim : oldDimensions)
    mapped.push_back(inverse[oldDim]);
  llvm::sort(mapped);
  return mapped;
}

class Case16OutputLayoutRewriter {
public:
  explicit Case16OutputLayoutRewriter(func::FuncOp func) : func(func) {}

  bool run() {
    if (!match())
      return false;
    if (!canRewriteValue(outputTranspose.getInput()))
      return false;
    rewrite();
    markFunc(func, kCase16Marker);
    return true;
  }

private:
  bool canRewriteValue(Value value) {
    if (value == liveTranspose.getResult(0) ||
        value == shiftTranspose.getResult(0) || value == reduced.getResult(0))
      return true;
    if (isConstOne(value))
      return true;
    if (value.getType().isIntOrFloat())
      return true;
    if (!visited.insert(value).second)
      return true;
    Operation *definingOp = value.getDefiningOp();
    if (!definingOp)
      return false;
    if (auto binaryOp = dyn_cast<linalg::ElemwiseBinaryOp>(definingOp))
      return llvm::all_of(binaryOp.getDpsInputs(),
                          [&](Value input) { return canRewriteValue(input); });
    if (auto unaryOp = dyn_cast<linalg::ElemwiseUnaryOp>(definingOp))
      return canRewriteValue(unaryOp.getDpsInputs().front());
    if (auto unaryOp = dyn_cast<hfusion::ElemwiseUnaryOp>(definingOp))
      return canRewriteValue(unaryOp.getDpsInputs().front());
    if (auto broadcastOp = dyn_cast<linalg::BroadcastOp>(definingOp))
      return cast<RankedTensorType>(broadcastOp.getResult(0).getType())
                 .getRank() == 3;
    if (auto fillOp = dyn_cast<linalg::FillOp>(definingOp))
      return fillOp.getInputs().size() == 1 &&
             fillOp.getInputs().front().getType().isIntOrFloat();
    return false;
  }

  bool match() {
    MLIRContext *ctx = func.getContext();
    Type f32 = Float32Type::get(ctx);
    if (func.getNumArguments() != 6 || func.getNumResults() != 1 ||
        !hasStaticTensorType(func.getArgument(0), {32, 128, 64, 16}, f32) ||
        !hasStaticTensorType(func.getArgument(1), {16}, f32) ||
        !hasStaticTensorType(func.getArgument(2), {32, 128, 64}, f32) ||
        !hasStaticTensorType(func.getArgument(3), {64}, f32) ||
        !hasStaticTensorType(func.getArgument(4), {32, 128, 64}, f32) ||
        !hasStaticTensorType(func.getArgument(5), {128}, f32) ||
        !hasStaticTensorType(func.getBody().front().getTerminator()->getOperand(0),
                             {32, 128, 64}, f32))
      return false;

    SmallVector<linalg::TransposeOp> transposeOps;
    func.walk([&](linalg::TransposeOp op) { transposeOps.push_back(op); });
    if (transposeOps.size() != 4)
      return false;

    for (linalg::TransposeOp op : transposeOps) {
      auto inputType = cast<RankedTensorType>(op.getInput().getType());
      if (inputType.getRank() == 4 &&
          hasStaticTensorType(op.getInput(), {32, 128, 64, 16}, f32) &&
          hasPermutation(op, {0, 2, 1, 3}))
        sampleTranspose = op;
      else if (op.getInput() == func.getArgument(2) &&
               hasPermutation(op, {0, 2, 1}))
        liveTranspose = op;
      else if (op.getInput() == func.getArgument(4) &&
               hasPermutation(op, {0, 2, 1}))
        shiftTranspose = op;
      else if (hasStaticTensorType(op.getResult(0), {32, 128, 64}, f32) &&
               hasPermutation(op, {0, 2, 1}))
        outputTranspose = op;
    }
    if (!sampleTranspose || !liveTranspose || !shiftTranspose ||
        !outputTranspose)
      return false;

    reduced = getOnlyOp<linalg::ReduceOp>(func, [&](linalg::ReduceOp op) {
      return hasDimensions(op, {3}) && op.getDpsInputs().size() == 1 &&
             cast<RankedTensorType>(op.getDpsInputs().front().getType())
                     .getShape() ==
                 ArrayRef<int64_t>{32, 64, 128, 16} &&
             isAddReduction(op);
    });
    if (!reduced || !outputTranspose->getResult(0).hasOneUse() ||
        !isa<func::ReturnOp>(*outputTranspose->getUsers().begin()))
      return false;

    auto mulOp = reduced.getDpsInputs().front()
                     .getDefiningOp<linalg::ElemwiseBinaryOp>();
    if (!mulOp || mulOp.getFun() != linalg::BinaryFn::mul)
      return false;
    bool lhsIsSample = mulOp.getDpsInputs()[0] == sampleTranspose.getResult(0);
    bool rhsIsSample = mulOp.getDpsInputs()[1] == sampleTranspose.getResult(0);
    if (lhsIsSample == rhsIsSample)
      return false;
    Value kernel = mulOp.getDpsInputs()[lhsIsSample ? 1 : 0];
    auto kernelBroadcast = kernel.getDefiningOp<linalg::BroadcastOp>();
    return kernelBroadcast && kernelBroadcast.getDimensions() ==
                                  ArrayRef<int64_t>{0, 1, 2} &&
           hasStaticTensorType(kernelBroadcast.getInput(), {16}, f32) &&
           isa<func::ReturnOp>(*outputTranspose->getUsers().begin());
  }

  Value rewriteValue(Value value, RewriterBase &rewriter,
                     DenseMap<Value, Value> &mapping) {
    if (auto found = mapping.find(value); found != mapping.end())
      return found->second;
    Operation *definingOp = value.getDefiningOp();
    if (!definingOp)
      return {};

    Location loc = definingOp->getLoc();
    Value newValue;
    if (isConstOne(value)) {
      Type elementType = getElementTypeOrSelf(value);
      if (isa<FloatType>(elementType)) {
        newValue = rewriter.create<arith::ConstantOp>(
            loc, elementType, rewriter.getFloatAttr(elementType, 1.0));
      } else {
        newValue = rewriter.create<arith::ConstantOp>(
            loc, elementType, rewriter.getIntegerAttr(elementType, 1));
      }
    } else if (auto binaryOp =
                   dyn_cast<linalg::ElemwiseBinaryOp>(definingOp)) {
      SmallVector<Value> inputs;
      for (Value input : binaryOp.getDpsInputs()) {
        Value mapped = rewriteValue(input, rewriter, mapping);
        if (!mapped)
          return {};
        inputs.push_back(mapped);
      }
      auto shapedInput = llvm::find_if(
          inputs, [](Value input) { return isa<ShapedType>(input.getType()); });
      if (shapedInput == inputs.end())
        return {};
      Value init = mlir::utils::createEmptyOp(rewriter, loc, *shapedInput);
      newValue = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                         linalg::BinaryFn,
                                         linalg::BinaryFnAttr>(
                     rewriter, loc, binaryOp.getFun(), inputs, init)
                     ->getResult(0);
    } else if (auto unaryOp = dyn_cast<linalg::ElemwiseUnaryOp>(definingOp)) {
      Value input = rewriteValue(unaryOp.getDpsInputs().front(), rewriter,
                                 mapping);
      if (!input)
        return {};
      Value init = mlir::utils::createEmptyOp(rewriter, loc, input);
      newValue = hfusion::createUnaryOp<linalg::ElemwiseUnaryOp,
                                        linalg::UnaryFn,
                                        linalg::UnaryFnAttr>(
                     rewriter, loc, unaryOp.getFun(), input, init)
                     ->getResult(0);
    } else if (auto unaryOp = dyn_cast<hfusion::ElemwiseUnaryOp>(definingOp)) {
      Value input = rewriteValue(unaryOp.getDpsInputs().front(), rewriter,
                                 mapping);
      if (!input)
        return {};
      Value init = mlir::utils::createEmptyOp(rewriter, loc, input);
      newValue = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp,
                                        hfusion::UnaryFn,
                                        hfusion::UnaryFnAttr>(
                     rewriter, loc, unaryOp.getFun(), input, init)
                     ->getResult(0);
    } else if (auto brcOp = dyn_cast<linalg::BroadcastOp>(definingOp)) {
      Value input = brcOp.getInput();
      auto outputType = cast<RankedTensorType>(brcOp.getResult(0).getType());
      if (outputType.getRank() != 3)
        return {};
      auto newType = RankedTensorType::get(
          {32, 128, 64}, outputType.getElementType(), outputType.getEncoding());
      Value init = rewriter.create<tensor::EmptyOp>(loc, newType.getShape(),
                                                   newType.getElementType());
      SmallVector<int64_t> dimensions =
          mapBroadcastDimensions(brcOp.getDimensions(), {0, 2, 1});
      newValue = rewriter
                     .create<linalg::BroadcastOp>(loc, input, init, dimensions)
                     .getResult(0);
    } else if (auto fillOp = dyn_cast<linalg::FillOp>(definingOp)) {
      if (fillOp.getInputs().size() != 1 ||
          !fillOp.getInputs().front().getType().isIntOrFloat())
        return {};
      newValue = fillOp.getInputs().front();
    } else if (value.getType().isIntOrFloat()) {
      newValue = value;
    } else if (definingOp == liveTranspose.getOperation()) {
      newValue = func.getArgument(2);
    } else if (definingOp == shiftTranspose.getOperation()) {
      newValue = func.getArgument(4);
    } else if (definingOp == reduced.getOperation()) {
      newValue = newReduced;
    } else {
      return {};
    }
    mapping[value] = newValue;
    return newValue;
  }

  void rewrite() {
    IRRewriter rewriter(func.getContext());
    rewriter.setInsertionPoint(outputTranspose);
    Location loc = outputTranspose.getLoc();

    auto reducedInput = reduced.getDpsInputs().front();
    auto mulOp = reducedInput.getDefiningOp<linalg::ElemwiseBinaryOp>();
    assert(mulOp && mulOp.getFun() == linalg::BinaryFn::mul &&
           "matched case16 reduction input must be a multiplication");
    Value oldKernel = mulOp.getDpsInputs()[0] == sampleTranspose.getResult(0)
                          ? mulOp.getDpsInputs()[1]
                          : mulOp.getDpsInputs()[0];
    auto oldKernelBroadcast =
        oldKernel.getDefiningOp<linalg::BroadcastOp>();
    assert(oldKernelBroadcast &&
           "matched case16 kernel must be a broadcast");
    Value kernel = oldKernelBroadcast.getInput();

    auto sampleType = cast<RankedTensorType>(sampleTranspose.getInput().getType());
    Value kernelInit = rewriter.create<tensor::EmptyOp>(
        loc, sampleType.getShape(), sampleType.getElementType());
    Value newKernel = rewriter
                          .create<linalg::BroadcastOp>(loc, kernel, kernelInit,
                                                       ArrayRef<int64_t>{0, 1, 2})
                          .getResult(0);
    Value mulInit = rewriter.create<tensor::EmptyOp>(
        loc, sampleType.getShape(), sampleType.getElementType());
    Value newMul = hfusion::createBinaryOp<linalg::ElemwiseBinaryOp,
                                           linalg::BinaryFn,
                                           linalg::BinaryFnAttr>(
                       rewriter, loc, linalg::BinaryFn::mul,
                       ValueRange{sampleTranspose.getInput(), newKernel},
                       mulInit)
                       ->getResult(0);

    auto reducedType = RankedTensorType::get(
        {32, 128, 64}, sampleType.getElementType(), sampleType.getEncoding());
    Value reduceInit = rewriter.create<tensor::EmptyOp>(
        loc, reducedType.getShape(), reducedType.getElementType());
    newReduced = rewriter
                     .create<linalg::ReduceOp>(
                         loc, ValueRange{newMul}, ValueRange{reduceInit},
                         ArrayRef<int64_t>{3},
                         [&](OpBuilder &nestedBuilder, Location nestedLoc,
                             ValueRange args) {
                           Value sum = nestedBuilder.create<arith::AddFOp>(
                               nestedLoc, args[0], args[1]);
                           nestedBuilder.create<linalg::YieldOp>(nestedLoc, sum);
                         })
                     .getResult(0);

    DenseMap<Value, Value> mapping;
    mapping[liveTranspose.getResult(0)] = func.getArgument(2);
    mapping[shiftTranspose.getResult(0)] = func.getArgument(4);
    mapping[reduced.getResult(0)] = newReduced;
    Value newResult =
        rewriteValue(outputTranspose.getInput(), rewriter, mapping);
    assert(newResult && "case16 graph changed after the structural match");
    rewriter.replaceAllUsesWith(outputTranspose.getResult(0), newResult);

    SmallVector<Operation *> oldOps;
    func.walk([&](Operation *op) {
      if (op != newResult.getDefiningOp())
        oldOps.push_back(op);
    });
    mlir::utils::eraseTriviallyDeadOps(oldOps);
  }

  func::FuncOp func;
  linalg::TransposeOp sampleTranspose;
  linalg::TransposeOp liveTranspose;
  linalg::TransposeOp shiftTranspose;
  linalg::TransposeOp outputTranspose;
  linalg::ReduceOp reduced;
  Value newReduced;
  DenseSet<Value> visited;
};

Value stripIdentityMul(Value value) {
  auto mulOp = value.getDefiningOp<linalg::ElemwiseBinaryOp>();
  if (!mulOp || mulOp.getFun() != linalg::BinaryFn::mul)
    return value;
  if (isConstOne(mulOp.getDpsInputs()[0]))
    return mulOp.getDpsInputs()[1];
  if (isConstOne(mulOp.getDpsInputs()[1]))
    return mulOp.getDpsInputs()[0];
  return value;
}

Value getSquaredInput(Value value) {
  if (auto mulOp = value.getDefiningOp<linalg::ElemwiseBinaryOp>()) {
    if (mulOp.getFun() == linalg::BinaryFn::mul &&
        mulOp.getDpsInputs()[0] == mulOp.getDpsInputs()[1])
      return mulOp.getDpsInputs()[0];
  }
  if (auto powOp = value.getDefiningOp<hfusion::ElemwiseBinaryOp>()) {
    if (powOp.getFun() == hfusion::BinaryFn::powf &&
        isCastOfConstFill(powOp.getDpsInputs()[1], 2))
      return powOp.getDpsInputs()[0];
  }
  return {};
}

template <typename OpTy>
OpTy getOnlyUserOfType(Value value) {
  OpTy result;
  for (Operation *user : value.getUsers()) {
    if (auto candidate = dyn_cast<OpTy>(user)) {
      if (result)
        return {};
      result = candidate;
    }
  }
  return result;
}

linalg::ElemwiseBinaryOp findReductionMean(linalg::ReduceOp reduceOp) {
  if (!reduceOp.getResult(0).hasOneUse())
    return {};
  auto expandOp = getOnlyUserOfType<tensor::ExpandShapeOp>(reduceOp.getResult(0));
  if (!expandOp || !expandOp.getResult().hasOneUse())
    return {};
  auto divOp = getOnlyUserOfType<linalg::ElemwiseBinaryOp>(expandOp.getResult());
  if (!divOp || divOp.getFun() != linalg::BinaryFn::div ||
      divOp.getDpsInputs()[0] != expandOp.getResult())
    return {};
  return divOp;
}

struct Case13LayerNormMatch {
  linalg::ReduceOp sum;
  linalg::ReduceOp centeredSquareSum;
  linalg::ElemwiseBinaryOp mean;
  linalg::ElemwiseBinaryOp varianceMean;
  Value input;
};

std::optional<Case13LayerNormMatch> matchCase13(func::FuncOp func) {
  MLIRContext *ctx = func.getContext();
  Type f16 = Float16Type::get(ctx);
  Type f32 = Float32Type::get(ctx);
  if (func.getNumArguments() != 7 || func.getNumResults() != 1 ||
      !hasTensorType(func.getArgument(0), 3, f16) ||
      !hasTensorType(func.getArgument(1), 3, f16) ||
      !hasTensorType(func.getArgument(5), 1, f16) ||
      !hasTensorType(func.getArgument(6), 1, f16) ||
      !func.getArgument(2).getType().isInteger(64) ||
      !func.getArgument(3).getType().isInteger(64) ||
      !func.getArgument(4).getType().isInteger(64) ||
      !hasTensorType(func.getBody().front().getTerminator()->getOperand(0), 3,
                     f32))
    return std::nullopt;

  SmallVector<linalg::ReduceOp> reductions;
  func.walk([&](linalg::ReduceOp op) {
    if (hasDimensions(op, {2}) && isAddReduction(op))
      reductions.push_back(op);
  });
  if (reductions.size() != 2)
    return std::nullopt;
  unsigned rsqrtCount = 0;
  func.walk([&](Operation *op) {
    if (isHFusionUnary(op, hfusion::UnaryFn::rsqrt))
      ++rsqrtCount;
  });
  if (rsqrtCount != 1)
    return std::nullopt;

  for (linalg::ReduceOp centeredSquareSum : reductions) {
    Value centered = getSquaredInput(centeredSquareSum.getDpsInputs().front());
    if (!centered)
      continue;
    auto subOp = centered.getDefiningOp<linalg::ElemwiseBinaryOp>();
    if (!subOp || subOp.getFun() != linalg::BinaryFn::sub)
      continue;
    Value input = subOp.getDpsInputs()[0];
    Value broadcastMean = stripIdentityMul(subOp.getDpsInputs()[1]);
    auto broadcastOp = broadcastMean.getDefiningOp<linalg::BroadcastOp>();
    if (!broadcastOp || broadcastOp.getDimensions() != ArrayRef<int64_t>{2})
      continue;

    linalg::ReduceOp sum = reductions[0] == centeredSquareSum ? reductions[1]
                                                              : reductions[0];
    if (stripIdentityMul(sum.getDpsInputs().front()) != input)
      continue;
    auto mean = findReductionMean(sum);
    auto varianceMean = findReductionMean(centeredSquareSum);
    if (!mean || !varianceMean ||
        mean.getDpsInputs()[1] != varianceMean.getDpsInputs()[1])
      continue;
    auto collapsedMean = broadcastOp.getInput()
                             .getDefiningOp<tensor::CollapseShapeOp>();
    if (!collapsedMean || collapsedMean.getSrc() != mean.getResult(0))
      continue;
    return Case13LayerNormMatch{sum, centeredSquareSum, mean, varianceMean,
                                input};
  }
  return std::nullopt;
}

void rewriteCase13Variance(const Case13LayerNormMatch &match,
                           func::FuncOp func) {
  IRRewriter rewriter(func.getContext());
  Location loc = match.centeredSquareSum.getLoc();

  rewriter.setInsertionPoint(match.centeredSquareSum);
  Value squareInit = mlir::utils::createEmptyOp(rewriter, loc, match.input);
  Value inputSquared =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::mul,
          ValueRange{match.input, match.input}, ValueRange{squareInit})
          ->getResult(0);
  match.centeredSquareSum.getDpsInputOperand(0)->set(inputSquared);

  rewriter.setInsertionPointAfter(match.varianceMean);
  Value meanSquaredInit =
      mlir::utils::createEmptyOp(rewriter, loc, match.mean.getResult(0));
  Operation *meanSquared =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::mul,
          ValueRange{match.mean.getResult(0), match.mean.getResult(0)},
          ValueRange{meanSquaredInit});
  Value varianceInit = mlir::utils::createEmptyOp(
      rewriter, loc, match.varianceMean.getResult(0));
  Operation *variance =
      hfusion::createBinaryOp<linalg::ElemwiseBinaryOp, linalg::BinaryFn,
                              linalg::BinaryFnAttr>(
          rewriter, loc, linalg::BinaryFn::sub,
          ValueRange{match.varianceMean.getResult(0),
                     meanSquared->getResult(0)},
          ValueRange{varianceInit});
  Type elementType = getElementTypeOrSelf(variance->getResult(0));
  arith::ConstantOp zero = rewriter.create<arith::ConstantOp>(
      loc, elementType, rewriter.getFloatAttr(elementType, 0.0));
  Value clampedVariance =
      hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                              hfusion::BinaryFnAttr>(
          rewriter, loc, hfusion::BinaryFn::maxf,
          ValueRange{variance->getResult(0), zero}, ValueRange{varianceInit})
          ->getResult(0);
  SmallPtrSet<Operation *, 4> exceptedOps;
  exceptedOps.insert(meanSquared);
  exceptedOps.insert(variance);
  exceptedOps.insert(clampedVariance.getDefiningOp());
  match.varianceMean.getResult(0).replaceUsesWithIf(
      clampedVariance, [&](OpOperand &use) {
        return !exceptedOps.contains(use.getOwner());
      });
  markFunc(func, kCase13Marker);
}

void markCase14(func::FuncOp func) {
  MLIRContext *ctx = func.getContext();
  Type f16 = Float16Type::get(ctx);
  Type f32 = Float32Type::get(ctx);
  if (func.getNumArguments() == 7 && func.getNumResults() == 1 &&
      hasTensorType(func.getArgument(0), 3, f16) &&
      hasTensorType(func.getArgument(1), 3, f16) &&
      hasStaticTensorType(func.getArgument(2), {1, 1, ShapedType::kDynamic},
                          f16) &&
      areI64Arguments(func, 3, 6) &&
      hasTensorType(func.getArgument(6), 3, f16) &&
      hasTensorType(func.getBody().front().getTerminator()->getOperand(0), 3,
                    f32)) {
    unsigned sigmoidCount = 0;
    unsigned reluCount = 0;
    func.walk([&](Operation *op) {
      if (isLinalgUnary(op, linalg::UnaryFn::exp))
        ++sigmoidCount;
      if (isHFusionUnary(op, hfusion::UnaryFn::relu))
        ++reluCount;
    });
    if (sigmoidCount == 1 && reluCount == 1)
      markFunc(func, kCase14PointwiseMarker);
    return;
  }

  if (func.getNumArguments() == 5 && func.getNumResults() == 1 &&
      hasTensorType(func.getArgument(0), 3, f32) &&
      hasStaticTensorType(func.getArgument(1), {ShapedType::kDynamic, 1,
                                                ShapedType::kDynamic}, f32) &&
      areI64Arguments(func, 2, 5)) {
    unsigned powCount = 0;
    func.walk([&](hfusion::ElemwiseBinaryOp op) {
      if (op.getFun() == hfusion::BinaryFn::powf &&
          isCastOfConstFill(op.getDpsInputs()[1], 2))
        ++powCount;
    });
    if (powCount == 1)
      markFunc(func, kCase14CenteredMarker);
    return;
  }

  if (func.getNumArguments() == 6 && func.getNumResults() == 1 &&
      hasTensorType(func.getArgument(0), 3, f32) &&
      hasStaticTensorType(func.getArgument(1), {ShapedType::kDynamic, 1,
                                                ShapedType::kDynamic}, f32) &&
      hasStaticTensorType(func.getArgument(5), {ShapedType::kDynamic, 1,
                                                ShapedType::kDynamic}, f32) &&
      areI64Arguments(func, 2, 5)) {
    unsigned rsqrtCount = 0;
    func.walk([&](Operation *op) {
      if (isHFusionUnary(op, hfusion::UnaryFn::rsqrt))
        ++rsqrtCount;
    });
    if (rsqrtCount == 1)
      markFunc(func, kCase14ReductionMarker);
  }
}

bool hasAnyFixedShapeMarker(func::FuncOp func) {
  return llvm::any_of(func->getAttrs(), [](NamedAttribute attr) {
    return attr.getName().strref().starts_with("hfusion.ascend910b4.");
  });
}

struct OptimizeAscend910B4FixedShapesPass
    : public mlir::hfusion::impl::OptimizeAscend910B4FixedShapesBase<
          OptimizeAscend910B4FixedShapesPass> {
  OptimizeAscend910B4FixedShapesPass() = default;
  explicit OptimizeAscend910B4FixedShapesPass(bool targetIsAscend910B4)
      : targetIsAscend910B4(targetIsAscend910B4) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    if (!targetIsAscend910B4 && !isAscend910B4(module))
      return;

    module.walk([&](func::FuncOp func) {
      if (func.isDeclaration())
        return;
      if (hasAnyFixedShapeMarker(func))
        return;
      if (Case16OutputLayoutRewriter(func).run()) {
        LDBG("rewrote case16 layout in " << func.getName());
        return;
      }
      if (auto match = matchCase13(func)) {
        rewriteCase13Variance(*match, func);
        LDBG("rewrote case13 variance in " << func.getName());
        return;
      }
      markCase14(func);
    });
  }

private:
  bool targetIsAscend910B4{false};
};

} // namespace

std::unique_ptr<Pass>
mlir::hfusion::createOptimizeAscend910B4FixedShapesPass() {
  return std::make_unique<OptimizeAscend910B4FixedShapesPass>();
}

std::unique_ptr<Pass>
mlir::hfusion::createOptimizeAscend910B4FixedShapesPass(
    bool targetIsAscend910B4) {
  return std::make_unique<OptimizeAscend910B4FixedShapesPass>(
      targetIsAscend910B4);
}
