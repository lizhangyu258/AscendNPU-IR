// RUN: bishengir-opt %s --hfusion-optimize-ascend910b4-fixed-shapes -split-input-file | FileCheck %s

// CHECK-LABEL: func.func @case14_pointwise
// CHECK-SAME: hfusion.ascend910b4.case14_pointwise
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
func.func @case14_pointwise(
    %arg0: tensor<?x?x?xf16>, %arg1: tensor<?x?x?xf16>,
    %arg2: tensor<1x1x?xf16>, %arg3: i64, %arg4: i64, %arg5: i64,
    %arg6: tensor<?x?x1xf16>) -> tensor<?x?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?x?xf16>
  %d1 = tensor.dim %arg0, %c1 : tensor<?x?x?xf16>
  %d2 = tensor.dim %arg0, %c2 : tensor<?x?x?xf16>
  %empty = tensor.empty(%d0, %d1, %d2) : tensor<?x?x?xf32>
  %input = hfusion.cast ins(%arg0 : tensor<?x?x?xf16>)
      outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  %exp = linalg.elemwise_unary {fun = #linalg.unary_fn<exp>}
      ins(%input : tensor<?x?x?xf32>) outs(%empty : tensor<?x?x?xf32>)
      -> tensor<?x?x?xf32>
  %relu = hfusion.elemwise_unary {fun = #hfusion.unary_fn<relu>}
      ins(%exp : tensor<?x?x?xf32>) outs(%empty : tensor<?x?x?xf32>)
      -> tensor<?x?x?xf32>
  return %relu : tensor<?x?x?xf32>
}
}

// -----

// CHECK-LABEL: func.func @case14_centered
// CHECK-SAME: hfusion.ascend910b4.case14_centered
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
func.func @case14_centered(
    %arg0: tensor<?x?x?xf32>, %arg1: tensor<?x1x?xf32>,
    %arg2: i64, %arg3: i64, %arg4: i64) -> tensor<?x?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c2_i64 = arith.constant 2 : i64
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?x?xf32>
  %d1 = tensor.dim %arg0, %c1 : tensor<?x?x?xf32>
  %d2 = tensor.dim %arg0, %c2 : tensor<?x?x?xf32>
  %empty = tensor.empty(%d0, %d1, %d2) : tensor<?x?x?xf32>
  %i64_empty = tensor.empty(%d0, %d1, %d2) : tensor<?x?x?xi64>
  %two_i64 = linalg.fill ins(%c2_i64 : i64)
      outs(%i64_empty : tensor<?x?x?xi64>) -> tensor<?x?x?xi64>
  %two = hfusion.cast ins(%two_i64 : tensor<?x?x?xi64>)
      outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  %square = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
      ins(%arg0, %two : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
      outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  return %square : tensor<?x?x?xf32>
}
}

// -----

// CHECK-LABEL: func.func @case14_reduction_finalize
// CHECK-SAME: hfusion.ascend910b4.case14_reduction
module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
func.func @case14_reduction_finalize(
    %arg0: tensor<?x?x?xf32>, %arg1: tensor<?x1x?xf32>,
    %arg2: i64, %arg3: i64, %arg4: i64,
    %arg5: tensor<?x1x?xf32>) -> tensor<?x?x?xf32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?x?x?xf32>
  %d1 = tensor.dim %arg0, %c1 : tensor<?x?x?xf32>
  %d2 = tensor.dim %arg0, %c2 : tensor<?x?x?xf32>
  %empty = tensor.empty(%d0, %d1, %d2) : tensor<?x?x?xf32>
  %d10 = tensor.dim %arg1, %c0 : tensor<?x1x?xf32>
  %d12 = tensor.dim %arg1, %c2 : tensor<?x1x?xf32>
  %small = tensor.empty(%d10, %d12) : tensor<?x1x?xf32>
  %inv_std = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>}
      ins(%arg1 : tensor<?x1x?xf32>) outs(%small : tensor<?x1x?xf32>)
      -> tensor<?x1x?xf32>
  %result = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
      ins(%arg0, %arg0 : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
      outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
  return %result : tensor<?x?x?xf32>
}
}
