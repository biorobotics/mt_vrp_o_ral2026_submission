#pragma once
#include <utility>

struct IntPairHash
{
  std::size_t operator()(const std::pair<int, int>& k) const
  {
    return (((size_t)k.first) << 32) + (size_t)k.second;
  }
};
