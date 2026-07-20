#pragma once
#include <cuda_runtime.h>
#include "BuildState.h"

namespace NXB
{
	__global__ void BuildBVH8Kernel(BVH8BuildState buildState);
}