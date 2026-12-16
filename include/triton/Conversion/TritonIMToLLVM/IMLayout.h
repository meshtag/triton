#ifndef TRITON_CONVERSION_TRITONIMTOLLVM_IMLAYOUT_H
#define TRITON_CONVERSION_TRITONIMTOLLVM_IMLAYOUT_H

#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/SmallVector.h"
#include <optional>

namespace mlir::triton::im {

/// A distributed layout read as the blocked one it is: per tensor dim the values a lane holds
/// contiguously, the lanes and warps along it, and the dims fastest first. A #ttg.linear
/// encoding qualifies when its tile (the layout it stores, before Triton fits it to a tensor's
/// shape) is that of such a blocked encoding, so the IM passes read both alike.
struct BlockedView {
  SmallVector<unsigned> sizePerThread, threadsPerWarp, warpsPerCTA, order;
};

/// The view of `type`'s encoding, or nothing when its layout is not a blocked one.
std::optional<BlockedView> blockedView(RankedTensorType type);

/// The #ttg.linear encoding whose tile is the blocked encoding's: the same map from register,
/// lane and warp bits to indices, for any tensor the encoding is used with.
Attribute linearTile(Attribute blocked);

} // namespace mlir::triton::im

#endif // TRITON_CONVERSION_TRITONIMTOLLVM_IMLAYOUT_H
