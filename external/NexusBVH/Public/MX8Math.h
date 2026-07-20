#pragma once

#include <cstdint>
#include <iostream>

namespace NXB {
	inline uint32_t DivideRoundUp(uint32_t x, uint32_t y) {
		return 1 + ((x - 1) / y);
	}
}