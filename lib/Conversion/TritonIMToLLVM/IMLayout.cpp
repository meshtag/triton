/// IMLayout.cpp — reading IM tensor layouts through their linear layouts.
///
/// The IM passes reason about where a tensor's values sit in banks: the values a bank holds in
/// a row, the banks along each axis. A #blocked encoding states those numbers. A #ttg.linear one
/// carries the same placement as a linear map from register and lane bits to tensor indices.
/// blockedView recovers the blocked numbers from that map, and only when some blocked encoding
/// gives exactly that map, so a pass reads either encoding the same way.

#include "triton/Conversion/TritonIMToLLVM/IMLayout.h"

#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "triton/Tools/LinearLayout.h"
#include <algorithm>
#include <numeric>

using namespace mlir;
namespace ttg = mlir::triton::gpu;

namespace mlir::triton::im {

namespace {

/// Per tensor dim, how many register bases form the run 1, 2, 4, ... along that dim alone,
/// counted in the order the bases come. A blocked layout's first register bases are exactly
/// such runs, one dim after another, so 2^run is its sizePerThread.
SmallVector<unsigned> registerRuns(const LinearLayout &ll, int rank, MLIRContext *ctx) {
  SmallVector<unsigned> run(rank, 0);
  SmallVector<bool> broken(rank, false);
  StringAttr kReg = StringAttr::get(ctx, "register");
  if (!ll.hasInDim(kReg))
    return run;
  for (const std::vector<int32_t> &b : ll.getBases().lookup(kReg)) {
    int dim = -1;
    for (int d = 0; d < rank; ++d)
      if (b[d] != 0)
        dim = dim < 0 ? d : -2;
    if (dim < 0)
      continue;
    if (!broken[dim] && b[dim] == (1 << run[dim]))
      ++run[dim];
    else
      broken[dim] = true;
  }
  return run;
}

/// Every way to spread 2^bits lanes over `rank` dims as powers of two.
void laneSplits(int bits, int rank, SmallVector<unsigned> &cur,
                SmallVector<SmallVector<unsigned>> &out) {
  if ((int)cur.size() == rank - 1) {
    cur.push_back(1u << bits);
    out.push_back(cur);
    cur.pop_back();
    return;
  }
  for (int b = 0; b <= bits; ++b) {
    cur.push_back(1u << b);
    laneSplits(bits - b, rank, cur, out);
    cur.pop_back();
  }
}

} // namespace

std::optional<BlockedView> blockedView(RankedTensorType type) {
  Attribute enc = type.getEncoding();
  if (auto b = dyn_cast_or_null<ttg::BlockedEncodingAttr>(enc))
    return BlockedView{SmallVector<unsigned>(b.getSizePerThread()),
                       SmallVector<unsigned>(b.getThreadsPerWarp()),
                       SmallVector<unsigned>(b.getWarpsPerCTA()),
                       SmallVector<unsigned>(b.getOrder())};
  auto lin = dyn_cast_or_null<ttg::LinearEncodingAttr>(enc);
  if (!lin)
    return std::nullopt;

  MLIRContext *ctx = type.getContext();
  int rank = type.getRank();
  // The tile the encoding stores, which a blocked encoding's tile must equal, not the layout
  // Triton fits it to this tensor's shape.
  const LinearLayout &ll = lin.getLinearLayout();
  if ((int)ll.getNumOutDims() != rank)
    return std::nullopt;
  SmallVector<int64_t> tile;
  for (StringAttr d : ll.getOutDimNames())
    tile.push_back(ll.getOutDimSize(d));
  auto kLane = StringAttr::get(ctx, "lane"), kWarp = StringAttr::get(ctx, "warp"),
       kBlock = StringAttr::get(ctx, "block");
  // IM kernels run one warp of banks and one CTA.
  if ((ll.hasInDim(kWarp) && ll.getInDimSize(kWarp) != 1) ||
      (ll.hasInDim(kBlock) && ll.getInDimSize(kBlock) != 1))
    return std::nullopt;
  int laneBits = ll.hasInDim(kLane) ? ll.getInDimSizeLog2(kLane) : 0;

  SmallVector<unsigned> spt;
  for (unsigned r : registerRuns(ll, rank, ctx))
    spt.push_back(1u << r);
  SmallVector<unsigned> wpc(rank, 1);

  // Orders, the one the register runs suggest first: dims by their first register basis,
  // then the rest from the last dim down, as Triton's default order lists them.
  SmallVector<unsigned> natural;
  StringAttr kReg = StringAttr::get(ctx, "register");
  if (ll.hasInDim(kReg))
    for (const std::vector<int32_t> &b : ll.getBases().lookup(kReg))
      for (int d = 0; d < rank; ++d)
        if (b[d] != 0 && !llvm::is_contained(natural, (unsigned)d))
          natural.push_back(d);
  for (int d = rank - 1; d >= 0; --d)
    if (!llvm::is_contained(natural, (unsigned)d))
      natural.push_back(d);
  SmallVector<SmallVector<unsigned>> orders{natural};
  SmallVector<unsigned> perm(rank);
  std::iota(perm.begin(), perm.end(), 0u);
  do {
    if (perm != natural)
      orders.push_back(perm);
  } while (std::next_permutation(perm.begin(), perm.end()));

  SmallVector<SmallVector<unsigned>> splits;
  SmallVector<unsigned> cur;
  laneSplits(laneBits, rank, cur, splits);
  auto cga = ttg::CGAEncodingAttr::get1CTALayout(ctx, rank);
  for (const SmallVector<unsigned> &order : orders)
    for (const SmallVector<unsigned> &tpw : splits) {
      auto blocked = ttg::BlockedEncodingAttr::get(ctx, spt, tpw, wpc, order, cga);
      if (ttg::toLinearLayout(tile, blocked) == ll)
        return BlockedView{spt, tpw, wpc, order};
    }
  return std::nullopt;
}

Attribute linearTile(Attribute blocked) {
  auto b = cast<ttg::BlockedEncodingAttr>(blocked);
  SmallVector<int64_t> tile;
  for (auto [spt, tpw, wpc] :
       llvm::zip(b.getSizePerThread(), b.getThreadsPerWarp(), b.getWarpsPerCTA()))
    tile.push_back((int64_t)spt * tpw * wpc);
  return ttg::LinearEncodingAttr::get(b.getContext(), ttg::toLinearLayout(tile, b));
}

} // namespace mlir::triton::im
