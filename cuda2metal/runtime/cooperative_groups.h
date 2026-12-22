/* cooperative_groups.h for macOS. Part of cuda2metal (MIT License).
 * Blocks, tiles of up to 32 threads, reductions and scans. Inside kernels, cuda2metal_device.h includes the same c2m_groups.h. */
#pragma once
#include "cuda_runtime.h"
#if defined(C2M_PARSE) || defined(C2M_CHECK)
#include "c2m_groups.h"
#else
namespace cooperative_groups {}
#endif
