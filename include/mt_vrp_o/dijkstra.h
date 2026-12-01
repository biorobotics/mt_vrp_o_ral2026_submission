#pragma once
#include <Eigen/Dense>
#include <random>
#include <memory>
#include <chrono>
#include <limits>
#include <iostream>
#include "mt_vrp_o/arastar_data.h"

using namespace Eigen;
using namespace std::chrono;

// Get g-values for provided goals
bool dijkstra(std::shared_ptr<ARAStarData> data, double timeout_millis) {
  auto start_time = std::chrono::high_resolution_clock::now();

  data->reset(1.);
  while (!data->open_list_empty()) {
    AStarNodePtr pop = data->expand_next();
    double g = pop->get_g();

    std::vector<AStarCell> succ;
    std::vector<double> transition_costs;
    data->generate_successors(succ, transition_costs, pop);
    for (int i = 0; i < succ.size(); ++i) {
      data->update_path_to_node(pop, succ[i], transition_costs[i]);
    }

    auto stop_time = std::chrono::high_resolution_clock::now();
    auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(stop_time - start_time).count();

    if ((double)millis >= timeout_millis) {
      return false;
    }
  }

  return true;
}
