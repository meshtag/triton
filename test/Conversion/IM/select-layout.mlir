// RUN: triton-opt --split-input-file %s -im-select-layout | FileCheck %s

// y arrives as the 2048x256 matvec stores it, 16 rows a lane in each 256-row block: element
// bits 0-3 are slot bits 0-3, bits 4-7 the lanes, bits 8-10 slot bits 4-6. A 2048-wide tile
// in chunks of 16 lays y out the same way and moves nothing. The default chunk of 128 moves
// all but 32 values, and chunks of 32 and 64 move the 1920 that change lane.
#blocked = #ttg.blocked<{sizePerThread = [128], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {im.dq_bits = 256 : i64, im.incoming = array<i64: 0, 11, 0, 1, 0, 2, 0, 4, 0, 8, 1, 0, 2, 0, 4, 0, 8, 0, 0, 16, 0, 32, 0, 64>, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK: im.lane_chunk = 16 : i64, im.select_layout = array<i64: 16, 0, 32, 1920, 64, 1920, 128, 2016>
  // CHECK-LABEL: @va
  tt.func @va(%y: !tt.ptr<f16>, %z: !tt.ptr<f16>) {
    %c2048 = arith.constant 2048 : i32
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c2048 : i32
    %r = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %bs = tt.splat %base : i32 -> tensor<2048xi32, #blocked>
    %idx = arith.addi %bs, %r : tensor<2048xi32, #blocked>
    %yp = tt.splat %y : !tt.ptr<f16> -> tensor<2048x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %yp, %idx : tensor<2048x!tt.ptr<f16>, #blocked>, tensor<2048xi32, #blocked>
    %v = tt.load %p : tensor<2048x!tt.ptr<f16>, #blocked>
    %zp = tt.splat %z : !tt.ptr<f16> -> tensor<2048x!tt.ptr<f16>, #blocked>
    %q = tt.addptr %zp, %idx : tensor<2048x!tt.ptr<f16>, #blocked>, tensor<2048xi32, #blocked>
    tt.store %q, %v : tensor<2048x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// A stated chunk is the user's, so the pass leaves the module as it is.
#blocked = #ttg.blocked<{sizePerThread = [128], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {im.dq_bits = 256 : i64, im.incoming = array<i64: 0, 11, 0, 1, 0, 2, 0, 4, 0, 8, 1, 0, 2, 0, 4, 0, 8, 0, 0, 16, 0, 32, 0, 64>, im.lane_chunk = 64 : i64, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-NOT: im.select_layout
  // CHECK: im.lane_chunk = 64 : i64
  // CHECK-LABEL: @stated
  tt.func @stated(%y: !tt.ptr<f16>) {
    %r = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32, #blocked>
    %yp = tt.splat %y : !tt.ptr<f16> -> tensor<2048x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %yp, %r : tensor<2048x!tt.ptr<f16>, #blocked>, tensor<2048xi32, #blocked>
    %v = tt.load %p : tensor<2048x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
