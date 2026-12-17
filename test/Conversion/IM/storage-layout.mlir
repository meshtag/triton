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

// -----

// Program ids cut into digits by powers of two: pid z's high digit alone (a copy index, pid z %
// 4, the address ignores), both digits of pid z in swapped order, and a shifted and masked digit
// of pid y. A digit's words 9 and 10 are its shift and width, -1 the rest of the program id.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @digits
  // CHECK: tt.load {{.*}}terms = array<i64: 0, 0, 16, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 2, 0, 16, -1, -1, -1, 0, 0, 2, -1, -1, 0>
  // CHECK: tt.load {{.*}}terms = array<i64: 0, 0, 16, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 2, 0, 64, -1, -1, -1, 0, 0, 0, 2, -1, 0, 2, 2, 0, 16, -1, -1, -1, 0, 0, 2, -1, -1, 0>
  // CHECK: tt.load {{.*}}terms = array<i64: 0, 0, 16, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 1, 0, 16, -1, -1, -1, 0, 0, 1, 2, -1, 0>
  tt.func @digits(%x: !tt.ptr<f16>) {
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c16 = arith.constant 16 : i32
    %c64 = arith.constant 64 : i32
    %pz = tt.get_program_id z : i32
    %py = tt.get_program_id y : i32
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %xp = tt.splat %x : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>, #blocked>
    %hi = arith.divsi %pz, %c4 : i32
    %a0 = arith.muli %hi, %c16 : i32
    %a1 = tt.splat %a0 : i32 -> tensor<16xi32, #blocked>
    %a2 = arith.addi %a1, %r : tensor<16xi32, #blocked>
    %pa = tt.addptr %xp, %a2 : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %va = tt.load %pa : tensor<16x!tt.ptr<f16>, #blocked>
    %lo = arith.remsi %pz, %c4 : i32
    %b0 = arith.muli %lo, %c64 : i32
    %b1 = arith.addi %b0, %a0 : i32
    %b2 = tt.splat %b1 : i32 -> tensor<16xi32, #blocked>
    %b3 = arith.addi %b2, %r : tensor<16xi32, #blocked>
    %pb = tt.addptr %xp, %b3 : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %vb = tt.load %pb : tensor<16x!tt.ptr<f16>, #blocked>
    %sh = arith.shrui %py, %c1 : i32
    %mk = arith.andi %sh, %c3 : i32
    %d0 = arith.muli %mk, %c16 : i32
    %d1 = tt.splat %d0 : i32 -> tensor<16xi32, #blocked>
    %d2 = arith.addi %d1, %r : tensor<16xi32, #blocked>
    %pd = tt.addptr %xp, %d2 : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %vd = tt.load %pd : tensor<16x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// A KV head over 4 of 32 channels: the head is pid x / 4 and the channel's quarter of the head's
// dims pid x % 4. Both digits lie inside the 5 channel bits, so each states all 5 in word 7, and
// the runtime takes the low digit's 2 and the high digit's 3 from their shifts and widths.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {im.channels = 32 : i64, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @head_over_channels
  // CHECK: tt.load {{.*}}terms = array<i64: 0, 0, 16, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 0, 0, 16, -1, -1, -1, 5, 0, 0, 2, -1, 0, 2, 0, 0, 128, -1, -1, -1, 5, 0, 2, -1, -1, 0>
  tt.func @head_over_channels(%x: !tt.ptr<f16>) {
    %c4 = arith.constant 4 : i32
    %c16 = arith.constant 16 : i32
    %c128 = arith.constant 128 : i32
    %px = tt.get_program_id x : i32
    %h = arith.divsi %px, %c4 : i32
    %q = arith.remsi %px, %c4 : i32
    %h1 = arith.muli %h, %c128 : i32
    %q1 = arith.muli %q, %c16 : i32
    %o0 = arith.addi %h1, %q1 : i32
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %o1 = tt.splat %o0 : i32 -> tensor<16xi32, #blocked>
    %o2 = arith.addi %o1, %r : tensor<16xi32, #blocked>
    %xp = tt.splat %x : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %xp, %o2 : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.load %p : tensor<16x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// A tile's index cut into digits: r / 4 with stride 64 and r % 4 with stride 1. Each digit is a
// tile term of its own with the lane images of its bits, so the record keeps its form.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @tile_digits
  // CHECK: tt.load {{.*}}im.storage = {base = 0 : i64, images = array<i64: 1, 0, 2, 0, 4, 0, 8, 0>, operand_arg = 0 : i64, reg_bits = 0 : i64, terms = array<i64: 0, 0, 4, 1, -1, -1, -1, 0, 0, 0, 2, -1, 0, 0, 0, 4, 64, -1, -1, -1, 0, 0, 2, -1, -1, 0>, tiles = 2 : i64}
  tt.func @tile_digits(%x: !tt.ptr<f16>) {
    %c4 = arith.constant 4 : i32
    %c64 = arith.constant 64 : i32
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %c4s = tt.splat %c4 : i32 -> tensor<16xi32, #blocked>
    %c64s = tt.splat %c64 : i32 -> tensor<16xi32, #blocked>
    %hi = arith.divsi %r, %c4s : tensor<16xi32, #blocked>
    %lo = arith.remsi %r, %c4s : tensor<16xi32, #blocked>
    %h1 = arith.muli %hi, %c64s : tensor<16xi32, #blocked>
    %o = arith.addi %h1, %lo : tensor<16xi32, #blocked>
    %xp = tt.splat %x : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %xp, %o : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.load %p : tensor<16x!tt.ptr<f16>, #blocked>
    tt.return
  }
}

// -----

// Program ids y and z name the device (im_device_axes = "yz"): each of their terms, a digit or
// the whole program id, states 31 unit bits where the x program id states its channel bits.
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [16], warpsPerCTA = [1], order = [0]}>
module attributes {im.device_axes = 6 : i64, "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 16 : i32} {
  // CHECK-LABEL: @devices
  // CHECK: tt.load {{.*}}terms = array<i64: 0, 0, 16, 1, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 0, 0, 1024, -1, -1, -1, 0, 0, -1, -1, -1, 0, 2, 1, 0, 16, -1, -1, -1, 31, 0, -1, -1, -1, 0, 2, 2, 0, 64, -1, -1, -1, 31, 0, 2, -1, -1, 0>
  tt.func @devices(%x: !tt.ptr<f16>) {
    %c4 = arith.constant 4 : i32
    %c16 = arith.constant 16 : i32
    %c64 = arith.constant 64 : i32
    %c1024 = arith.constant 1024 : i32
    %px = tt.get_program_id x : i32
    %py = tt.get_program_id y : i32
    %pz = tt.get_program_id z : i32
    %hz = arith.divsi %pz, %c4 : i32
    %a = arith.muli %px, %c1024 : i32
    %b = arith.muli %py, %c16 : i32
    %c = arith.muli %hz, %c64 : i32
    %ab = arith.addi %a, %b : i32
    %abc = arith.addi %ab, %c : i32
    %r = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #blocked>
    %o1 = tt.splat %abc : i32 -> tensor<16xi32, #blocked>
    %o2 = arith.addi %o1, %r : tensor<16xi32, #blocked>
    %xp = tt.splat %x : !tt.ptr<f16> -> tensor<16x!tt.ptr<f16>, #blocked>
    %p = tt.addptr %xp, %o2 : tensor<16x!tt.ptr<f16>, #blocked>, tensor<16xi32, #blocked>
    %v = tt.load %p : tensor<16x!tt.ptr<f16>, #blocked>
    tt.return
  }
}
