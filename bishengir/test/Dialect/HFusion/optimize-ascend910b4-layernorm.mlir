// RUN: bishengir-opt %s --hfusion-optimize-ascend910b4-fixed-shapes --hfusion-compose-multi-reduce="aggressive=true" | FileCheck %s

// This is the generated case13 topology reduced to the operations needed by
// the structural matcher. The dimensions stay dynamic because the OJ module
// receives (32, 160, 512) through the HOST entry ABI.

// CHECK-LABEL: func.func @case13_layer_norm
// CHECK-SAME: hfusion.ascend910b4.case13_variance
// CHECK: %[[SQUARE:.*]] = linalg.elemwise_binary {{.*}}#linalg.binary_fn<mul>{{.*}}ins(%[[INPUT:.*]], %[[INPUT]] : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
// CHECK: %[[REDUCED:.*]]:2 = linalg.reduce
// CHECK-SAME: hfusion.reduce_composed
// CHECK: %[[ZERO:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: hfusion.elemwise_binary {{.*}}#hfusion.binary_fn<maxf>
// CHECK-SAME: %[[ZERO]]

module attributes {hacc.target = #hacc.target<"Ascend910B4">} {
  func.func @case13_layer_norm(
      %arg0: tensor<?x?x?xf16>, %arg1: tensor<?x?x?xf16>,
      %arg2: i64, %arg3: i64, %arg4: i64,
      %arg5: tensor<?xf16>, %arg6: tensor<?xf16>) -> tensor<?x?x?xf32>
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<HOST>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %zero = arith.constant 0.000000e+00 : f32
    %epsilon = arith.constant 1.000000e-04 : f32
    %dim0 = tensor.dim %arg0, %c0 : tensor<?x?x?xf16>
    %dim1 = tensor.dim %arg0, %c1 : tensor<?x?x?xf16>
    %dim2 = tensor.dim %arg0, %c2 : tensor<?x?x?xf16>
    %empty = tensor.empty(%dim0, %dim1, %dim2) : tensor<?x?x?xf32>
    %input = hfusion.cast ins(%arg0 : tensor<?x?x?xf16>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    %other = hfusion.cast ins(%arg1 : tensor<?x?x?xf16>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    %scaled = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
        ins(%input, %other : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>

    %reduce_empty = tensor.empty(%dim0, %dim1) : tensor<?x?xf32>
    %reduce_init = linalg.fill ins(%zero : f32)
        outs(%reduce_empty : tensor<?x?xf32>) -> tensor<?x?xf32>
    %sum = linalg.reduce ins(%scaled : tensor<?x?x?xf32>)
        outs(%reduce_init : tensor<?x?xf32>) dimensions = [2]
        (%in: f32, %init: f32) {
          %add = arith.addf %in, %init : f32
          linalg.yield %add : f32
        }
    %sum_expanded = tensor.expand_shape %sum [[0], [1, 2]]
        output_shape [%dim0, %dim1, 1] : tensor<?x?xf32> into tensor<?x?x1xf32>
    %one_shape = tensor.empty(%dim0, %dim1) : tensor<?x?x1xi64>
    %denominator_i64 = linalg.fill ins(%arg2 : i64)
        outs(%one_shape : tensor<?x?x1xi64>) -> tensor<?x?x1xi64>
    %one_empty = tensor.empty(%dim0, %dim1) : tensor<?x?x1xf32>
    %denominator = hfusion.cast ins(%denominator_i64 : tensor<?x?x1xi64>)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %mean = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
        ins(%sum_expanded, %denominator : tensor<?x?x1xf32>, tensor<?x?x1xf32>)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %collapsed_mean = tensor.collapse_shape %mean [[0], [1, 2]]
        : tensor<?x?x1xf32> into tensor<?x?xf32>
    %mean_broadcast = linalg.broadcast ins(%collapsed_mean : tensor<?x?xf32>)
        outs(%empty : tensor<?x?x?xf32>) dimensions = [2]
    %ones_i64 = linalg.fill ins(%c1_i64 : i64)
        outs(%one_shape : tensor<?x?x1xi64>) -> tensor<?x?x1xi64>
    %ones = hfusion.cast ins(%ones_i64 : tensor<?x?x1xi64>)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %broadcast_ones = linalg.broadcast ins(%ones : tensor<?x?x1xf32>)
        outs(%empty : tensor<?x?x?xf32>) dimensions = [2]
    %identity_mean = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%mean_broadcast, %broadcast_ones : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    %centered = linalg.elemwise_binary {fun = #linalg.binary_fn<sub>}
        ins(%scaled, %identity_mean : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    %full_i64 = tensor.empty(%dim0, %dim1, %dim2) : tensor<?x?x?xi64>
    %two_i64 = linalg.fill ins(%c2_i64 : i64)
        outs(%full_i64 : tensor<?x?x?xi64>) -> tensor<?x?x?xi64>
    %two = hfusion.cast ins(%two_i64 : tensor<?x?x?xi64>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    %centered_squared = hfusion.elemwise_binary {fun = #hfusion.binary_fn<powf>}
        ins(%centered, %two : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    %square_sum = linalg.reduce ins(%centered_squared : tensor<?x?x?xf32>)
        outs(%reduce_init : tensor<?x?xf32>) dimensions = [2]
        (%in: f32, %init: f32) {
          %add = arith.addf %in, %init : f32
          linalg.yield %add : f32
        }
    %square_sum_expanded = tensor.expand_shape %square_sum [[0], [1, 2]]
        output_shape [%dim0, %dim1, 1] : tensor<?x?xf32> into tensor<?x?x1xf32>
    %variance_mean = linalg.elemwise_binary {fun = #linalg.binary_fn<div>}
        ins(%square_sum_expanded, %denominator : tensor<?x?x1xf32>, tensor<?x?x1xf32>)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %epsilon_tensor = linalg.fill ins(%epsilon : f32)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %variance_epsilon = linalg.elemwise_binary {fun = #linalg.binary_fn<add>}
        ins(%variance_mean, %epsilon_tensor : tensor<?x?x1xf32>, tensor<?x?x1xf32>)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %inv_std = hfusion.elemwise_unary {fun = #hfusion.unary_fn<rsqrt>}
        ins(%variance_epsilon : tensor<?x?x1xf32>)
        outs(%one_empty : tensor<?x?x1xf32>) -> tensor<?x?x1xf32>
    %result = linalg.elemwise_binary {fun = #linalg.binary_fn<mul>}
        ins(%scaled, %scaled : tensor<?x?x?xf32>, tensor<?x?x?xf32>)
        outs(%empty : tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    return %result : tensor<?x?x?xf32>
  }
}
