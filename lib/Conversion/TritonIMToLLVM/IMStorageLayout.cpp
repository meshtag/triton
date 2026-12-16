/// IMStorageLayout.cpp. The slot each value of a kernel pointer argument takes in its lane.
///
/// The pass splits an access's address into terms, each a tile dimension of the access, an
/// enclosing loop's iteration or a program id, with an element stride that is a constant times
/// kernel scalar arguments. A tile dimension's bits reach lane and register bits through the
/// access's layout. The slot is the register rank plus the register count times the iteration
/// rank, loops inner first, then program ids x, y and z. A term the address does not depend on
/// drops out, since a value touched again keeps its slot. The stamp is `im.storage`, and the
/// lowering states it as @__pim_storage_table.

#include "triton/Conversion/TritonIMToLLVM/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/LinearLayoutConversions.h"
#include "llvm/Support/MathExtras.h"

namespace mlir {
namespace triton {
namespace im {
#define GEN_PASS_DEF_IMSTORAGELAYOUT
#include "triton/Conversion/TritonIMToLLVM/Passes.h.inc"
} // namespace im
} // namespace triton
} // namespace mlir

using namespace mlir;
namespace tt = mlir::triton;
namespace ttg = mlir::triton::gpu;

namespace {

constexpr int kMaxArgs = 3;

/// A constant times kernel scalar arguments.
struct Sym {
  int64_t factor = 1;
  SmallVector<int64_t, kMaxArgs> args;
  bool constant() const { return args.empty(); }
};

bool mulSym(Sym &a, const Sym &b) {
  if (a.args.size() + b.args.size() > kMaxArgs)
    return false;
  a.factor *= b.factor;
  a.args.append(b.args.begin(), b.args.end());
  return true;
}

std::optional<Sym> foldSym(Value v, int depth = 0) {
  if (!v || depth > 16)
    return std::nullopt;
  if (auto c = getConstantIntValue(v)) {
    Sym s;
    s.factor = *c;
    return s;
  }
  if (auto barg = dyn_cast<BlockArgument>(v)) {
    if (!isa<tt::FuncOp>(barg.getOwner()->getParentOp()) || !barg.getType().isIntOrIndex())
      return std::nullopt;
    Sym s;
    s.args.push_back(barg.getArgNumber());
    return s;
  }
  Operation *d = v.getDefiningOp();
  if (!d)
    return std::nullopt;
  if (isa<tt::SplatOp, ttg::ConvertLayoutOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp,
          arith::IndexCastOp>(d))
    return foldSym(d->getOperand(0), depth + 1);
  if (isa<arith::MulIOp>(d)) {
    auto a = foldSym(d->getOperand(0), depth + 1), b = foldSym(d->getOperand(1), depth + 1);
    if (!a || !b || !mulSym(*a, *b))
      return std::nullopt;
    return a;
  }
  return std::nullopt;
}

struct Term {
  enum Kind : int64_t { Tile = 0, Iv = 1, Pid = 2 };
  int64_t kind = Tile;
  int64_t dim = -1;            // Tile: the access's dim. Pid: the axis.
  Operation *source = nullptr; // Tile: the make_range. Iv: the scf.for.
  int64_t extent = 0;          // Tile: the range's size.
  Sym stride;                  // Elements per step of the term's coordinate.
};

struct Expr {
  SmallVector<Term> terms;
  int64_t base = 0;
};

bool addInto(Expr &a, const Expr &b) {
  a.base += b.base;
  for (const Term &t : b.terms) {
    auto it = llvm::find_if(a.terms, [&](const Term &u) {
      return u.kind == t.kind && u.dim == t.dim && u.source == t.source;
    });
    if (it == a.terms.end()) {
      a.terms.push_back(t);
      continue;
    }
    if (!it->stride.constant() || !t.stride.constant())
      return false;
    it->stride.factor += t.stride.factor;
  }
  return true;
}

bool scale(Expr &e, const Sym &s) {
  if (e.base != 0 && !s.constant())
    return false;
  e.base *= s.factor;
  for (Term &t : e.terms)
    if (!mulSym(t.stride, s))
      return false;
  return true;
}

void shiftDims(Expr &e, int64_t axis) {
  for (Term &t : e.terms)
    if (t.kind == Term::Tile && t.dim >= axis)
      ++t.dim;
}

/// An integer index as constant plus terms, or nullopt.
std::optional<Expr> linearize(Value v, int depth = 0) {
  if (!v || depth > 32)
    return std::nullopt;
  if (auto c = getConstantIntValue(v)) {
    Expr e;
    e.base = *c;
    return e;
  }
  if (auto barg = dyn_cast<BlockArgument>(v)) {
    // iv = lb + step * t, so t is the coordinate and step its stride.
    auto loop = dyn_cast<scf::ForOp>(barg.getOwner()->getParentOp());
    if (!loop || barg != loop.getInductionVar())
      return std::nullopt;
    auto lb = getConstantIntValue(loop.getLowerBound());
    auto step = getConstantIntValue(loop.getStep());
    if (!lb || !step || *step <= 0 || !foldSym(loop.getUpperBound()))
      return std::nullopt;
    Expr e;
    e.base = *lb;
    Term t;
    t.kind = Term::Iv;
    t.source = loop;
    t.stride.factor = *step;
    e.terms.push_back(t);
    return e;
  }
  Operation *d = v.getDefiningOp();
  if (!d)
    return std::nullopt;
  if (auto pid = dyn_cast<tt::GetProgramIdOp>(d)) {
    Expr e;
    Term t;
    t.kind = Term::Pid;
    t.dim = pid.getAxisAsInt();
    e.terms.push_back(t);
    return e;
  }
  if (auto mr = dyn_cast<tt::MakeRangeOp>(d)) {
    Expr e;
    e.base = mr.getStart();
    Term t;
    t.kind = Term::Tile;
    t.dim = 0;
    t.source = mr;
    t.extent = (int64_t)mr.getEnd() - (int64_t)mr.getStart();
    e.terms.push_back(t);
    return e;
  }
  if (auto ex = dyn_cast<tt::ExpandDimsOp>(d)) {
    auto e = linearize(ex.getSrc(), depth + 1);
    if (e)
      shiftDims(*e, ex.getAxis());
    return e;
  }
  if (isa<tt::SplatOp, tt::BroadcastOp, ttg::ConvertLayoutOp, arith::ExtSIOp, arith::ExtUIOp,
          arith::TruncIOp, arith::IndexCastOp>(d))
    return linearize(d->getOperand(0), depth + 1);
  if (isa<arith::AddIOp>(d)) {
    auto a = linearize(d->getOperand(0), depth + 1);
    auto b = linearize(d->getOperand(1), depth + 1);
    if (!a || !b || !addInto(*a, *b))
      return std::nullopt;
    return a;
  }
  if (isa<arith::MulIOp>(d)) {
    for (int side = 0; side < 2; ++side)
      if (auto s = foldSym(d->getOperand(side))) {
        auto e = linearize(d->getOperand(1 - side), depth + 1);
        if (!e || !scale(*e, *s))
          return std::nullopt;
        return e;
      }
    return std::nullopt;
  }
  if (auto sh = dyn_cast<arith::ShLIOp>(d)) {
    auto s = foldSym(sh.getRhs());
    auto e = linearize(sh.getLhs(), depth + 1);
    if (!s || !s->constant() || s->factor < 0 || s->factor > 40 || !e)
      return std::nullopt;
    Sym m;
    m.factor = int64_t(1) << s->factor;
    if (!scale(*e, m))
      return std::nullopt;
    return e;
  }
  return std::nullopt;
}

/// The kernel pointer argument a pointer derives from, and its element offset.
std::optional<std::pair<int64_t, Expr>> pointerExpr(Value p, int depth = 0) {
  if (!p || depth > 32)
    return std::nullopt;
  if (auto barg = dyn_cast<BlockArgument>(p)) {
    if (!isa<tt::FuncOp>(barg.getOwner()->getParentOp()) ||
        !isa<tt::PointerType>(barg.getType()))
      return std::nullopt;
    return std::make_pair((int64_t)barg.getArgNumber(), Expr{});
  }
  Operation *d = p.getDefiningOp();
  if (!d)
    return std::nullopt;
  if (auto ap = dyn_cast<tt::AddPtrOp>(d)) {
    auto r = pointerExpr(ap.getPtr(), depth + 1);
    auto off = linearize(ap.getOffset());
    if (!r || !off || !addInto(r->second, *off))
      return std::nullopt;
    return r;
  }
  if (auto ex = dyn_cast<tt::ExpandDimsOp>(d)) {
    auto r = pointerExpr(ex.getSrc(), depth + 1);
    if (r)
      shiftDims(r->second, ex.getAxis());
    return r;
  }
  if (isa<tt::SplatOp, tt::BroadcastOp, ttg::ConvertLayoutOp>(d))
    return pointerExpr(d->getOperand(0), depth + 1);
  return std::nullopt;
}

int loopDepth(Operation *loop) {
  int n = 0;
  for (Operation *p = loop; p; p = p->getParentOp())
    n += isa<scf::ForOp>(p);
  return n;
}

/// Each tile bit's lane and register image: the hardware bits whose layout bases sum to it.
/// Register bits whose bases miss every addressed tile bit hold copies, so they drop out of
/// the register rank. nullopt when the bits are dependent or do not span the tile.
struct Images {
  int64_t regBits = 0;
  SmallVector<int64_t> laneReg; // per addressed tile bit: lane image, register image
};

std::optional<Images> tileImages(RankedTensorType ty, ArrayRef<Term> tiles) {
  MLIRContext *ctx = ty.getContext();
  auto kReg = StringAttr::get(ctx, "register"), kLane = StringAttr::get(ctx, "lane");
  auto kWarp = StringAttr::get(ctx, "warp"), kBlock = StringAttr::get(ctx, "block");
  tt::LinearLayout ll = ttg::toLinearLayout(ty);
  if (!ll.hasInDim(kReg) || !ll.hasInDim(kLane) ||
      (ll.hasInDim(kWarp) && ll.getInDimSize(kWarp) != 1) ||
      (ll.hasInDim(kBlock) && ll.getInDimSize(kBlock) != 1))
    return std::nullopt;
  SmallVector<int> offset(ty.getRank(), -1);
  int nbits = 0;
  for (const Term &t : tiles) {
    offset[t.dim] = nbits;
    nbits += llvm::Log2_64(t.extent);
  }
  if (nbits > 60)
    return std::nullopt;
  auto project = [&](ArrayRef<int32_t> basis) {
    uint64_t v = 0;
    for (size_t d = 0; d < basis.size(); ++d)
      if (offset[d] >= 0)
        v |= (uint64_t)basis[d] << offset[d];
    return v;
  };
  struct Hw {
    bool lane;
    int bit;
    uint64_t vec;
  };
  SmallVector<Hw> hw;
  for (int i = 0; i < ll.getInDimSizeLog2(kReg); ++i)
    hw.push_back({false, i, project(ll.getBasis(kReg, i))});
  for (int i = 0; i < ll.getInDimSizeLog2(kLane); ++i)
    hw.push_back({true, i, project(ll.getBasis(kLane, i))});
  if (hw.size() > 63)
    return std::nullopt;

  Images out;
  SmallVector<int> regRank(hw.size(), -1);
  for (size_t h = 0; h < hw.size(); ++h)
    if (!hw[h].lane && hw[h].vec)
      regRank[h] = out.regBits++;
  // Echelon form over the hardware bits that address something: pivot bit -> (vec, combo).
  DenseMap<int, std::pair<uint64_t, uint64_t>> pivots;
  for (size_t h = 0; h < hw.size(); ++h) {
    if (!hw[h].vec)
      continue;
    uint64_t vec = hw[h].vec, combo = uint64_t(1) << h;
    while (vec) {
      int p = llvm::Log2_64(vec);
      auto it = pivots.find(p);
      if (it == pivots.end())
        break;
      vec ^= it->second.first;
      combo ^= it->second.second;
    }
    if (!vec)
      return std::nullopt; // two hardware bits reach the same tile bits
    pivots[llvm::Log2_64(vec)] = {vec, combo};
  }
  for (int t = 0; t < nbits; ++t) {
    uint64_t vec = uint64_t(1) << t, combo = 0;
    while (vec) {
      auto it = pivots.find(llvm::Log2_64(vec));
      if (it == pivots.end())
        return std::nullopt; // the layout does not cover this tile bit
      vec ^= it->second.first;
      combo ^= it->second.second;
    }
    int64_t lane = 0, reg = 0;
    for (size_t h = 0; h < hw.size(); ++h)
      if (combo >> h & 1) {
        if (hw[h].lane)
          lane |= int64_t(1) << hw[h].bit;
        else
          reg |= int64_t(1) << regRank[h];
      }
    out.laneReg.push_back(lane);
    out.laneReg.push_back(reg);
  }
  return out;
}

/// The kernel pointer argument behind a pointer, -1 when there is none.
int64_t baseArg(Value p) {
  for (int depth = 0; p && depth < 64; ++depth) {
    if (auto barg = dyn_cast<BlockArgument>(p))
      return isa<tt::FuncOp>(barg.getOwner()->getParentOp()) &&
                     isa<tt::PointerType>(barg.getType())
                 ? (int64_t)barg.getArgNumber()
                 : -1;
    Operation *d = p.getDefiningOp();
    if (auto ap = dyn_cast_or_null<tt::AddPtrOp>(d))
      p = ap.getPtr();
    else if (isa_and_nonnull<tt::SplatOp, tt::BroadcastOp, tt::ExpandDimsOp,
                             ttg::ConvertLayoutOp>(d))
      p = d->getOperand(0);
    else
      return -1;
  }
  return -1;
}

/// The access's stamp, or nullopt when its address is outside the model.
std::optional<DictionaryAttr> storageStamp(Operation *op, Value ptr) {
  auto pe = pointerExpr(ptr);
  if (!pe)
    return std::nullopt;
  int64_t arg = pe->first;
  Expr &e = pe->second;
  llvm::erase_if(e.terms,
                 [](const Term &t) { return t.stride.constant() && t.stride.factor == 0; });
  auto ty = dyn_cast<RankedTensorType>(ptr.getType());
  SmallVector<Term> tiles, iters;
  for (const Term &t : e.terms) {
    if (t.kind == Term::Tile) {
      if (!ty || t.dim >= ty.getRank() || ty.getShape()[t.dim] != t.extent ||
          !llvm::isPowerOf2_64(t.extent) ||
          llvm::any_of(tiles, [&](const Term &u) { return u.dim == t.dim; }))
        return std::nullopt;
      tiles.push_back(t);
    } else {
      if (t.kind == Term::Iv && !t.source->isProperAncestor(op))
        return std::nullopt;
      iters.push_back(t);
    }
  }
  llvm::sort(tiles, [](const Term &a, const Term &b) { return a.dim < b.dim; });
  // The replay runs program ids x fastest and a loop's body before its next iteration.
  llvm::stable_sort(iters, [](const Term &a, const Term &b) {
    if (a.kind != b.kind)
      return a.kind == Term::Iv;
    if (a.kind == Term::Iv)
      return loopDepth(a.source) > loopDepth(b.source);
    return a.dim < b.dim;
  });
  Images im;
  if (!tiles.empty()) {
    auto r = tileImages(ty, tiles);
    if (!r)
      return std::nullopt;
    im = *r;
  }

  SmallVector<int64_t> words;
  auto pushSym = [&](const Sym &s) {
    words.push_back(s.factor);
    for (int i = 0; i < kMaxArgs; ++i)
      words.push_back(i < (int)s.args.size() ? s.args[i] : -1);
  };
  for (const Term &t : llvm::concat<const Term>(tiles, iters)) {
    words.push_back(t.kind);
    words.push_back(t.dim);
    words.push_back(t.extent);
    pushSym(t.stride);
    if (t.kind == Term::Iv) {
      auto loop = cast<scf::ForOp>(t.source);
      words.push_back(*getConstantIntValue(loop.getLowerBound()));
      pushSym(*foldSym(loop.getUpperBound()));
      words.push_back(*getConstantIntValue(loop.getStep()));
    } else {
      words.append({0, 0, -1, -1, -1, 0});
    }
  }
  Builder b(op->getContext());
  return b.getDictionaryAttr({
      b.getNamedAttr("operand_arg", b.getI64IntegerAttr(arg)),
      b.getNamedAttr("base", b.getI64IntegerAttr(e.base)),
      b.getNamedAttr("reg_bits", b.getI64IntegerAttr(im.regBits)),
      b.getNamedAttr("tiles", b.getI64IntegerAttr((int64_t)tiles.size())),
      b.getNamedAttr("terms", b.getDenseI64ArrayAttr(words)),
      b.getNamedAttr("images", b.getDenseI64ArrayAttr(im.laneReg)),
  });
}

struct IMStorageLayoutPass
    : public triton::im::impl::IMStorageLayoutBase<IMStorageLayoutPass> {
  using IMStorageLayoutBase::IMStorageLayoutBase;

  void runOnOperation() override {
    // Tells the lowering to state a table even when no access names a pointer argument.
    getOperation()->setAttr("im.storage_layout", UnitAttr::get(&getContext()));
    getOperation().walk([&](Operation *op) {
      Value ptr;
      if (auto ld = dyn_cast<tt::LoadOp>(op))
        ptr = ld.getPtr();
      else if (auto st = dyn_cast<tt::StoreOp>(op))
        ptr = st.getPtr();
      else
        return;
      if (auto stamp = storageStamp(op, ptr)) {
        op->setAttr("im.storage", *stamp);
        return;
      }
      // An access outside the model still names its tensor, whose record then says so.
      if (int64_t arg = baseArg(ptr); arg >= 0) {
        Builder b(op->getContext());
        op->setAttr("im.storage",
                    b.getDictionaryAttr({b.getNamedAttr("operand_arg", b.getI64IntegerAttr(arg)),
                                         b.getNamedAttr("unmapped", b.getUnitAttr())}));
      }
    });
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace im {

std::unique_ptr<OperationPass<ModuleOp>> createIMStorageLayoutPass() {
  return std::make_unique<IMStorageLayoutPass>();
}

} // namespace im
} // namespace triton
} // namespace mlir
