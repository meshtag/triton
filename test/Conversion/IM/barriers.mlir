// RUN: triton-opt --split-input-file %s -convert-triton-im-to-llvm | FileCheck %s

// Under im_barriers the kernel's own barrier is a call of the runtime's __pim_barrier, and
// im_lane_banks is a table the runtime reads.
module attributes {im.barriers = 1 : i64, im.lane_banks = array<i64: 0, 1, 2>, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK: llvm.func @__pim_barrier()
  // CHECK: llvm.mlir.global external constant @__pim_lane_banks(dense<[0, 1, 2]> : tensor<3xi32>)
  // CHECK: llvm.mlir.global external constant @__pim_lane_banks_count(3 : i32)
  // CHECK-LABEL: llvm.func @kept
  // CHECK: llvm.call @__pim_barrier() : () -> ()
  // CHECK-NEXT: llvm.return
  tt.func @kept(%x: !tt.ptr<f16>) {
    ttg.barrier local
    tt.return
  }
}

// -----

// Without it every barrier is erased, as before.
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-NOT: __pim_barrier
  // CHECK-NOT: __pim_lane_banks
  // CHECK-LABEL: llvm.func @erased
  // CHECK-NEXT: llvm.return
  tt.func @erased(%x: !tt.ptr<f16>) {
    ttg.barrier local
    tt.return
  }
}
