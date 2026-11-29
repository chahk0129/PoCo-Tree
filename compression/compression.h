#pragma once

// Umbrella header: re-exports every codec and the shared primitives under the Compression
// namespace -- primitives.h, delta.h, delta_of_delta.h, delta_of_delta_rle.h, delta_bitpack.h,
// frame_of_reference.h. Code may include only the specific header(s) it needs instead.

#include "compression/primitives.h"
#include "compression/delta.h"
#include "compression/delta_of_delta.h"
#include "compression/delta_of_delta_rle.h"
#include "compression/delta_bitpack.h"
#include "compression/frame_of_reference.h"
