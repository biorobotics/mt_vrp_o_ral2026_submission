#pragma once

class double_pair_hash {
  public:
    std::size_t operator()(const std::pair<double, double> &pair) const {
        return std::hash<double>()(pair.first) ^ std::hash<double>()(pair.second);
    }
};
