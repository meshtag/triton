// RUN: triton-opt --split-input-file %s -im-linear-layouts | FileCheck %s

// A row sum over 16 banks: the #blocked encoding becomes the #ttg.linear of its tile, a
// slice keeps it as its parent, and no #blocked encoding is left.
#blocked = #ttg.blocked<{sizePerThread = [1, 64], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK: #[[$TILE:.*]] = #ttg.linear<{register = {{\[\[}}0, 1], [0, 2], [0, 4], [0, 8], [0, 16], [0, 32]], lane = {{\[\[}}1, 0], [2, 0], [4, 0], [8, 0]], warp = [], block = []}>
  // CHECK-LABEL: @row_sum
  // CHECK-NOT: blocked
  // CHECK: tt.load %{{.*}} : tensor<16x64x!tt.ptr<f16>, #[[$TILE]]>
  // CHECK: tt.store %{{.*}}, %{{.*}} : tensor<16x!tt.ptr<f16>, #ttg.slice<{dim = 1, parent = #[[$TILE]]}>>
  tt.func @row_sum(%p: tensor<16x64x!tt.ptr<f16>, #blocked>, %q: tensor<16x!tt.ptr<f16>, #ttg.slice<{dim = 1, parent = #blocked}>>) {
    %x = tt.load %p : tensor<16x64x!tt.ptr<f16>, #blocked>
    %s = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f16, %b: f16):
      %c = arith.addf %a, %b : f16
      tt.reduce.return %c : f16
    }) : (tensor<16x64xf16, #blocked>) -> tensor<16xf16, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.store %q, %s : tensor<16x!tt.ptr<f16>, #ttg.slice<{dim = 1, parent = #blocked}>>
    tt.return
  }
}
