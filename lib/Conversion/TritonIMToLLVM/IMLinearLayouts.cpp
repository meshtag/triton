/// IMLinearLayouts.cpp — restate every tensor layout as #ttg.linear.
///
/// A #blocked encoding is a linear map from register and lane bits to the indices of one tile,
/// which Triton fits to each tensor's shape. This pass replaces each #blocked with the
/// #ttg.linear encoding of its tile, which Triton fits the same way, so a #slice keeps its
/// parent and every value keeps the placement it had. The passes after it and the lowering
/// then read layouts only as linear maps.

#include "triton/Conversion/TritonIMToLLVM/Passes.h"
#include "triton/Conversion/TritonIMToLLVM/IMLayout.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "triton/Dialect/TritonGPU/IR/Attributes.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace im {
#define GEN_PASS_DEF_IMLINEARLAYOUTS
#include "triton/Conversion/TritonIMToLLVM/Passes.h.inc"
} // namespace im
} // namespace triton
} // namespace mlir

using namespace mlir;
namespace ttg = mlir::triton::gpu;

namespace {

struct IMLinearLayoutsPass
    : public triton::im::impl::IMLinearLayoutsBase<IMLinearLayoutsPass> {
  using IMLinearLayoutsBase::IMLinearLayoutsBase;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    // One #ttg.linear per #blocked, its tile, so a slice keeps its parent and every op that
    // relates two encodings (reduce, expand_dims, broadcast) still relates the same two.
    AttrTypeReplacer replacer;
    replacer.addReplacement([](ttg::BlockedEncodingAttr b) -> std::optional<Attribute> {
      return triton::im::linearTile(b);
    });
    replacer.recursivelyReplaceElementsIn(mod, /*replaceAttrs=*/true,
                                          /*replaceLocs=*/false,
                                          /*replaceTypes=*/true);
    // A dense constant carries its own shaped type, which the replacer leaves alone, so
    // rebuild a splat against its result type (as rewrite-im-layout does).
    WalkResult r = mod.walk([&](arith::ConstantOp k) {
      auto rt = dyn_cast<RankedTensorType>(k.getType());
      auto de = dyn_cast<DenseElementsAttr>(k.getValue());
      if (!rt || !de || de.getType() == rt)
        return WalkResult::advance();
      if (!de.isSplat()) {
        k.emitError() << "im-linear-layouts: a non-splat constant would need its "
                         "elements reordered";
        return WalkResult::interrupt();
      }
      k.setValueAttr(DenseElementsAttr::get(rt, de.getSplatValue<Attribute>()));
      return WalkResult::advance();
    });
    if (r.wasInterrupted())
      signalPassFailure();
  }
};

} // namespace

namespace mlir {
namespace triton {
namespace im {

std::unique_ptr<OperationPass<ModuleOp>> createIMLinearLayoutsPass() {
  return std::make_unique<IMLinearLayoutsPass>();
}

} // namespace im
} // namespace triton
} // namespace mlir
