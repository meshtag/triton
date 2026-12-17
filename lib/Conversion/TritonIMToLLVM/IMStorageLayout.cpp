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
#define GEN_PASS_DEF_IMSELECTLAYOUT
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
  // Pid and Tile: the bits [shift, shift + width) of the coordinate, a width of -1 the rest.
  int64_t shift = 0, width = -1;
};

/// The bits of its dim's index a tile term holds.
int64_t tileBits(const Term &t) {
  int64_t left = std::max<int64_t>((int64_t)llvm::Log2_64(t.extent) - t.shift, 0);
  return t.width < 0 ? left : std::min(t.width, left);
}

struct Expr {
  SmallVector<Term> terms;
  int64_t base = 0;
};

bool addInto(Expr &a, const Expr &b) {
  a.base += b.base;
  for (const Term &t : b.terms) {
    auto it = llvm::find_if(a.terms, [&](const Term &u) {
      return u.kind == t.kind && u.dim == t.dim && u.source == t.source &&
             u.shift == t.shift && u.width == t.width;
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
  // A program id or a tile's index divided or taken modulo a power of two is a range of its
  // bits, a digit.
  if (isa<arith::DivSIOp, arith::DivUIOp, arith::RemSIOp, arith::RemUIOp, arith::ShRSIOp,
          arith::ShRUIOp, arith::AndIOp>(d)) {
    auto c = foldSym(d->getOperand(1));
    auto e = linearize(d->getOperand(0), depth + 1);
    if (!c || !c->constant() || c->factor <= 0 || !e || e->base != 0 || e->terms.size() != 1)
      return std::nullopt;
    Term t = e->terms.front();
    if (t.kind == Term::Iv || !t.stride.constant() || t.stride.factor != 1)
      return std::nullopt;
    int64_t f = c->factor;
    bool shifts = isa<arith::ShRSIOp, arith::ShRUIOp>(d);
    bool masks = isa<arith::AndIOp>(d);
    if (masks ? !llvm::isPowerOf2_64(f + 1) : !shifts && !llvm::isPowerOf2_64(f))
      return std::nullopt;
    int64_t k = shifts ? f : (int64_t)llvm::Log2_64(masks ? f + 1 : f);
    if (isa<arith::DivSIOp, arith::DivUIOp, arith::ShRSIOp, arith::ShRUIOp>(d)) {
      t.shift += k;
      t.width = t.width < 0 ? -1 : std::max<int64_t>(t.width - k, 0);
    } else {
      t.width = t.width < 0 ? k : std::min(t.width, k);
    }
    Expr out;
    out.terms.push_back(t);
    return out;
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
  int nbits = 0;
  for (const Term &t : tiles)
    nbits += tileBits(t);
  if (nbits > 60)
    return std::nullopt;
  // A basis vector's bits that the terms address, each term's bits of its dim side by side.
  auto project = [&](ArrayRef<int32_t> basis) {
    uint64_t v = 0;
    int at = 0;
    for (const Term &t : tiles) {
      uint64_t mask = (uint64_t(1) << tileBits(t)) - 1;
      v |= (((uint64_t)basis[t.dim] >> t.shift) & mask) << at;
      at += tileBits(t);
    }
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
/// An access's address as its tiles, by dim, and its iteration terms, by significance.
struct Split {
  int64_t arg = -1;
  int64_t base = 0;
  SmallVector<Term> tiles, iters;
};

std::optional<Split> splitAddress(Operation *op, Value ptr) {
  auto pe = pointerExpr(ptr);
  if (!pe)
    return std::nullopt;
  Split s;
  s.arg = pe->first;
  s.base = pe->second.base;
  auto ty = dyn_cast<RankedTensorType>(ptr.getType());
  for (const Term &t : pe->second.terms) {
    if (t.stride.constant() && t.stride.factor == 0)
      continue;
    if (t.kind == Term::Tile) {
      if (!ty || t.dim >= ty.getRank() || ty.getShape()[t.dim] != t.extent ||
          !llvm::isPowerOf2_64(t.extent) ||
          llvm::any_of(s.tiles, [&](const Term &u) { // two terms on the same bits of a dim
            return u.dim == t.dim && u.shift < t.shift + tileBits(t) &&
                   t.shift < u.shift + tileBits(u);
          }))
        return std::nullopt;
      if (tileBits(t) > 0)
        s.tiles.push_back(t);
    } else {
      if (t.kind == Term::Iv && !t.source->isProperAncestor(op))
        return std::nullopt;
      s.iters.push_back(t);
    }
  }
  llvm::sort(s.tiles, [](const Term &a, const Term &b) {
    return a.dim != b.dim ? a.dim < b.dim : a.shift < b.shift;
  });
  // The replay runs program ids x fastest and a loop's body before its next iteration.
  llvm::stable_sort(s.iters, [](const Term &a, const Term &b) {
    if (a.kind != b.kind)
      return a.kind == Term::Iv;
    if (a.kind == Term::Iv)
      return loopDepth(a.source) > loopDepth(b.source);
    // A program id's low digit before its high one, as its value counts.
    return a.dim != b.dim ? a.dim < b.dim : a.shift < b.shift;
  });
  return s;
}

std::optional<DictionaryAttr> storageStamp(Operation *op, Value ptr) {
  auto s = splitAddress(op, ptr);
  if (!s)
    return std::nullopt;
  int64_t arg = s->arg;
  auto ty = dyn_cast<RankedTensorType>(ptr.getType());
  const SmallVector<Term> &tiles = s->tiles, &iters = s->iters;
  Images im;
  if (!tiles.empty()) {
    auto r = tileImages(ty, tiles);
    if (!r)
      return std::nullopt;
    im = *r;
  }

  // The low bits of the x program id that pick the channel, in the word a loop's lower bound
  // takes, since a program id has none.
  auto channels = op->getParentOfType<ModuleOp>()->getAttrOfType<IntegerAttr>("im.channels");
  int64_t channelBits = channels ? (int64_t)llvm::Log2_64(channels.getInt()) : 0;
  // The program id axes that name the device (im_device_axes): all 31 bits of such an axis
  // pick the unit, in the same word.
  auto devices = op->getParentOfType<ModuleOp>()->getAttrOfType<IntegerAttr>("im.device_axes");
  int64_t deviceAxes = devices ? devices.getInt() : 0;
  SmallVector<int64_t> words;
  auto pushSym = [&](const Sym &s) {
    words.push_back(s.factor);
    for (int i = 0; i < kMaxArgs; ++i)
      words.push_back(i < (int)s.args.size() ? s.args[i] : -1);
  };
  for (const Term &t : llvm::concat<const Term>(tiles, iters)) {
    words.push_back(t.kind);
    words.push_back(t.dim);
    words.push_back(t.kind == Term::Tile ? int64_t(1) << tileBits(t) : t.extent);
    pushSym(t.stride);
    if (t.kind == Term::Iv) {
      auto loop = cast<scf::ForOp>(t.source);
      words.push_back(*getConstantIntValue(loop.getLowerBound()));
      pushSym(*foldSym(loop.getUpperBound()));
      words.push_back(*getConstantIntValue(loop.getStep()));
    } else {
      // A program id's words: the bits of it that pick a unit (x's channel bits, of which a
      // digit holds those in its range, or all 31 of a device axis), then the digit's shift and
      // width where a loop keeps its bound's arguments, both -1 for the whole coordinate.
      int64_t unitBits = 0;
      if (t.kind == Term::Pid)
        unitBits = t.dim == 0 ? channelBits : (deviceAxes >> t.dim & 1) ? 31 : 0;
      bool whole = t.shift == 0 && t.width < 0;
      words.append({unitBits, 0, whole ? -1 : t.shift, t.width, -1, 0});
    }
  }
  Builder b(op->getContext());
  return b.getDictionaryAttr({
      b.getNamedAttr("operand_arg", b.getI64IntegerAttr(arg)),
      b.getNamedAttr("base", b.getI64IntegerAttr(s->base)),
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

// --------------------------------------------------------------------------
// Picking the lane chunk with the move in view
// --------------------------------------------------------------------------

using BitMap = SmallVector<std::pair<int64_t, int64_t>>; // per element bit: (lane, slot)

/// The access's map from its argument's element-index bits to (lane, slot) under the tile
/// layout of `ty`, for `nbits` bits. Each stride must be a constant power of two, as must the
/// trip of every loop below the outermost iteration term, which takes every bit above it, and
/// each bit must fall in exactly one term. nullopt otherwise.
std::optional<BitMap> elementBitMap(const Split &s, RankedTensorType ty, int nbits) {
  if (s.base != 0)
    return std::nullopt;
  BitMap map(nbits, {0, 0});
  SmallVector<bool> seen(nbits, false);
  auto claim = [&](int64_t bit, int64_t lane, int64_t slot) {
    if (bit >= nbits)
      return true; // past the argument's last element
    if (bit < 0 || seen[bit])
      return false;
    seen[bit] = true;
    map[bit] = {lane, slot};
    return true;
  };
  auto log2Of = [](const Sym &st) -> int64_t {
    return st.constant() && st.factor > 0 && llvm::isPowerOf2_64(st.factor)
               ? (int64_t)llvm::Log2_64(st.factor)
               : -1;
  };
  Images im;
  if (!s.tiles.empty()) {
    auto r = tileImages(ty, s.tiles);
    if (!r)
      return std::nullopt;
    im = *r;
  }
  size_t at = 0;
  for (const Term &t : s.tiles) {
    int64_t k = log2Of(t.stride);
    if (k < 0)
      return std::nullopt;
    for (int i = 0; i < (int)tileBits(t); ++i, at += 2)
      if (!claim(k + i, im.laneReg[at], im.laneReg[at + 1]))
        return std::nullopt;
  }
  int64_t multLog = im.regBits;
  for (size_t j = 0; j < s.iters.size(); ++j) {
    const Term &t = s.iters[j];
    int64_t k = log2Of(t.stride), ebits = nbits;
    if (k < 0)
      return std::nullopt;
    if (j + 1 < s.iters.size()) {
      // A program id below another term would need the grid, which a compile does not know,
      // unless it is a digit of known width.
      if (t.kind == Term::Pid && t.width >= 0) {
        ebits = t.width;
      } else {
        auto loop = dyn_cast_or_null<scf::ForOp>(t.source);
        auto lb = loop ? getConstantIntValue(loop.getLowerBound()) : std::nullopt;
        auto ub = loop ? getConstantIntValue(loop.getUpperBound()) : std::nullopt;
        auto step = loop ? getConstantIntValue(loop.getStep()) : std::nullopt;
        if (!lb || !ub || !step || *step <= 0 || *ub <= *lb)
          return std::nullopt;
        int64_t trip = (*ub - *lb + *step - 1) / *step;
        if (!llvm::isPowerOf2_64(trip))
          return std::nullopt;
        ebits = llvm::Log2_64(trip);
      }
    }
    for (int64_t i = 0; i < ebits && k + i < nbits; ++i)
      if (!claim(k + i, 0, int64_t(1) << (multLog + i)))
        return std::nullopt;
    multLog += ebits;
  }
  if (!llvm::all_of(seen, [](bool x) { return x; }))
    return std::nullopt;
  return map;
}

/// Values whose (lane, slot) differs between two maps of n element bits: N - 2^(n - rank).
int64_t movedValues(const BitMap &a, const BitMap &b) {
  DenseMap<int, uint64_t> pivots;
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t v = (uint64_t)(a[i].first ^ b[i].first) << 40 | (uint64_t)(a[i].second ^ b[i].second);
    while (v) {
      int p = llvm::Log2_64(v);
      auto it = pivots.find(p);
      if (it == pivots.end()) {
        pivots[p] = v;
        break;
      }
      v ^= it->second;
    }
  }
  int n = (int)a.size(), rank = (int)pivots.size();
  return (int64_t(1) << n) - (int64_t(1) << (n - rank));
}

struct IMSelectLayoutPass
    : public triton::im::impl::IMSelectLayoutBase<IMSelectLayoutPass> {
  using IMSelectLayoutBase::IMSelectLayoutBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    MLIRContext *ctx = &getContext();
    auto inc = mod->getAttrOfType<DenseI64ArrayAttr>("im.incoming");
    // A stated placement is the user's, never second-guessed.
    if (!inc || mod->hasAttr("im.lane_chunk") || mod->hasAttr("im.bank_split") ||
        mod->hasAttr("im.bank_axis"))
      return;
    DenseMap<int64_t, BitMap> incoming;
    ArrayRef<int64_t> w = inc.asArrayRef();
    for (size_t i = 0; i + 1 < w.size();) {
      int64_t arg = w[i], n = w[i + 1];
      if (n < 0 || n > 40 || i + 2 + 2 * n > w.size()) {
        mod.emitError() << "im.incoming is malformed at word " << i;
        return signalPassFailure();
      }
      BitMap m;
      for (int64_t b = 0; b < n; ++b)
        m.push_back({w[i + 2 + 2 * b], w[i + 3 + 2 * b]});
      incoming[arg] = m;
      i += 2 + 2 * n;
    }

    struct Access {
      Split split;
      RankedTensorType ty;
    };
    llvm::MapVector<int64_t, Access> accesses;
    bool outside = false;
    mod.walk([&](Operation *op) {
      Value ptr;
      if (auto ld = dyn_cast<tt::LoadOp>(op))
        ptr = ld.getPtr();
      else if (auto st = dyn_cast<tt::StoreOp>(op))
        ptr = st.getPtr();
      else
        return;
      auto s = splitAddress(op, ptr);
      if (!s || !incoming.count(s->arg))
        return;
      auto ty = dyn_cast<RankedTensorType>(ptr.getType());
      outside |= !ty || ty.getRank() != 1 ||
                 !isa_and_nonnull<ttg::BlockedEncodingAttr>(ty.getEncoding());
      if (!outside && !accesses.count(s->arg))
        accesses.insert({s->arg, {*s, ty}});
    });
    // The chunk family covers 1-D tiles here, the lanes on their one axis.
    if (outside || accesses.empty())
      return;

    int lanes = ttg::TritonGPUDialect::getThreadsPerWarp(mod);
    int numWarps = ttg::lookupNumWarps(mod.getOperation());
    auto dq = mod->getAttrOfType<IntegerAttr>("im.dq_bits");
    int64_t tile = accesses.front().second.ty.getShape()[0];
    auto ptrTy = cast<tt::PointerType>(accesses.front().second.ty.getElementType());
    int64_t elemBits = ptrTy.getPointeeType().getIntOrFloatBitWidth();
    if (!dq || elemBits <= 0 ||
        llvm::any_of(accesses, [&](auto &kv) { return kv.second.ty.getShape()[0] != tile; }))
      return;
    // A lane keeps whole column words, so the kernel issues the same commands at every
    // candidate and only the move tells them apart.
    int64_t word = std::max<int64_t>(1, dq.getInt() / elemBits);
    int64_t dflt = (int64_t)llvm::bit_floor((uint64_t)std::max<int64_t>(1, tile / lanes));
    SmallVector<int64_t> report;
    int64_t best = dflt, bestMoved = -1;
    for (int64_t c = std::min(word, dflt); c <= dflt; c *= 2) {
      int64_t moved = 0;
      for (auto &[arg, a] : accesses) {
        auto be = cast<ttg::BlockedEncodingAttr>(a.ty.getEncoding());
        auto enc = ttg::BlockedEncodingAttr::get(ctx, a.ty.getShape(), SmallVector<unsigned>{(unsigned)c},
                                                 SmallVector<unsigned>{0}, numWarps, lanes,
                                                 be.getCGALayout());
        auto cand = RankedTensorType::get(a.ty.getShape(), a.ty.getElementType(), enc);
        auto m = elementBitMap(a.split, cand, (int)incoming[arg].size());
        if (!m)
          return; // this access is outside the model, so the pass states nothing
        moved += movedValues(incoming[arg], *m);
      }
      report.append({c, moved});
      // Fewest values moved, and among equals the largest chunk, the default.
      if (bestMoved < 0 || moved <= bestMoved) {
        best = c;
        bestMoved = moved;
      }
    }
    Builder b(ctx);
    mod->setAttr("im.select_layout", b.getDenseI64ArrayAttr(report));
    if (best != dflt)
      mod->setAttr("im.lane_chunk", b.getI64IntegerAttr(best));
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace im {

std::unique_ptr<OperationPass<ModuleOp>> createIMStorageLayoutPass() {
  return std::make_unique<IMStorageLayoutPass>();
}

std::unique_ptr<OperationPass<ModuleOp>> createIMSelectLayoutPass() {
  return std::make_unique<IMSelectLayoutPass>();
}

} // namespace im
} // namespace triton
} // namespace mlir
