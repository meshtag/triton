// RUN: triton-opt --split-input-file %s -im-storage-layout | FileCheck %s

// A matvec tile over 16 lanes, two rows a lane. A's address is pid * 32 * K + row * K + k0 + k
// with K the scalar argument 2, so its stamp has the rows (stride K) and the 16 columns as
// tiles, the k0 loop (step 16, trip K / 16) and the program id (stride 32 * K). Row bit 0 is
// register bit 4 and row bits 1-4 the lanes, the columns registers 0-3. y keeps one register
// for row bit 0.
#blocked = #ttg.blocked<{sizePerThread = [2, 16], threadsPerWarp = [16, 1], warpsPerCTA = [1, 1], order = [1, 0]}>
#row = #ttg.slice<{dim = 1, parent = #blocked}>
#col = #ttg.slice<{dim = 0, parent = #blocked}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK: module attributes {im.storage_layout
  // CHECK-LABEL: @matvec
  // CHECK: tt.load {{.*}}im.storage = {base = 0 : i64, images = array<i64: 0, 16, 1, 0, 2, 0, 4, 0, 8, 0, 0, 1, 0, 2, 0, 4, 0, 8>, operand_arg = 0 : i64, reg_bits = 5 : i64, terms = array<i64: 0, 0, 32, 1, 2, -1, -1, 0, 0, -1, -1, -1, 0, 0, 1, 16, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 1, -1, 0, 16, -1, -1, -1, 0, 1, 2, -1, -1, 16, 2, 0, 0, 32, 2, -1, -1, 0, 0, -1, -1, -1, 0>, tiles = 2 : i64}
  // CHECK: tt.store {{.*}}im.storage = {base = 0 : i64, images = array<i64: 0, 1, 1, 0, 2, 0, 4, 0, 8, 0>, operand_arg = 1 : i64, reg_bits = 1 : i64, terms = array<i64: 0, 0, 32, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 0, 0, 32, -1, -1, -1, 0, 0, -1, -1, -1, 0>, tiles = 1 : i64}
  tt.func @matvec(%A: !tt.ptr<f16>, %y: !tt.ptr<f16>, %K: i32) {
    %c0 = arith.constant 0 : i32
    %c16 = arith.constant 16 : i32
    %c32 = arith.constant 32 : i32
    %pid = tt.get_program_id x : i32
    %base = arith.muli %pid, %c32 : i32
    %rows = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #row>
    %bs = tt.splat %base : i32 -> tensor<32xi32, #row>
    %offs = arith.addi %bs, %rows : tensor<32xi32, #row>
    %o2 = tt.expand_dims %offs {axis = 1 : i32} : tensor<32xi32, #row> -> tensor<32x1xi32, #blocked>
    %Ks = tt.splat %K : i32 -> tensor<32x1xi32, #blocked>
    %rk = arith.muli %o2, %Ks : tensor<32x1xi32, #blocked>
    %rkb = tt.broadcast %rk : tensor<32x1xi32, #blocked> -> tensor<32x16xi32, #blocked>
    %ks = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #col>
    %Ap = tt.splat %A : !tt.ptr<f16> -> tensor<32x16x!tt.ptr<f16>, #blocked>
    scf.for %k0 = %c0 to %K step %c16 : i32 {
      %kk = tt.splat %k0 : i32 -> tensor<16xi32, #col>
      %koff = arith.addi %kk, %ks : tensor<16xi32, #col>
      %k2 = tt.expand_dims %koff {axis = 0 : i32} : tensor<16xi32, #col> -> tensor<1x16xi32, #blocked>
      %k2b = tt.broadcast %k2 : tensor<1x16xi32, #blocked> -> tensor<32x16xi32, #blocked>
      %off = arith.addi %rkb, %k2b : tensor<32x16xi32, #blocked>
      %ptrs = tt.addptr %Ap, %off : tensor<32x16x!tt.ptr<f16>, #blocked>, tensor<32x16xi32, #blocked>
      %a = tt.load %ptrs : tensor<32x16x!tt.ptr<f16>, #blocked>
    }
    %yp = tt.splat %y : !tt.ptr<f16> -> tensor<32x!tt.ptr<f16>, #row>
    %yptrs = tt.addptr %yp, %offs : tensor<32x!tt.ptr<f16>, #row>, tensor<32xi32, #row>
    %zero = arith.constant dense<0.0> : tensor<32xf16, #row>
    tt.store %yptrs, %zero : tensor<32x!tt.ptr<f16>, #row>
    tt.return
  }
}

// -----

// A pointer offset by a scalar argument is outside the model, so the access only names its
// tensor.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @shifted
  // CHECK: tt.load {{.*}}im.storage = {operand_arg = 0 : i64, unmapped}
  tt.func @shifted(%x: !tt.ptr<f16>, %n: i32) {
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %ns = tt.splat %n : i32 -> tensor<16xi32, #blocked>
    %o = arith.addi %r, %ns : tensor<16xi32, #blocked>
    %xp = tt.splat %x : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %xp, %o : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.load %p : tensor<16x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
