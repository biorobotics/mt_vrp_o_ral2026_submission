#include "mt_vrp_o/moving_target_polyanya_wrapper.h"

#include "MTscenario.h"
#include "target.h"
#include "point.h"
#include "cfg.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <iomanip>
#include <algorithm>

#include <cstdio>
#include <memory>
#include <stdexcept>
#include <array>
#include <fstream>
MTPolyanyaWrapper::MTPolyanyaWrapper(const std::string &polyanya_path, 
                                     const std::string &map_save_path) {
    std::string mesh_path = map_save_path + "/grid.mesh";
    std::ifstream mesh_file_in(mesh_path);
    if (!mesh_file_in.is_open()) {
        throw std::runtime_error("C++ Wrapper: Unable to open mesh file at " + mesh_path);
    }
    
    mesh = std::make_shared<polyanya::Mesh>(mesh_file_in);
    mesh_file_in.close();
  
}

MatrixXd MTPolyanyaWrapper::shortest_path(const Ref<const Vector2d>& start, const Ref<const Vector2d>& target_p0,
    const Ref<const Vector2d>& target_velocity, double time_window_start, double time_window_end, double vmax) {
    
    polyanya::Point start_point = {start(0), start(1)};
    polyanya::Point p0 = {target_p0(0), target_p0(1)};
    polyanya::Point velocity = {target_velocity(0), target_velocity(1)};
    auto si = std::make_unique<polyanya::MTSearchInstance>(mesh.get());

    // 2. Setup Trajectory
    //std::cerr << "set_trajectory" << std::endl;
    polyanya::target trajectory(p0, velocity, time_window_start, time_window_end);
    si->set_start_trajectory_vmax(start_point, trajectory, vmax);

    // 3. Search
    si->search();

    // 4. Extract Path
    std::vector<polyanya::Point> path;
    si->get_path_points(path);
    
    MatrixXd ret(path.size(), 2);
    for (int i = 0; i < (int)path.size(); ++i) {
        ret(i, 0) = path[i].x;
        ret(i, 1) = path[i].y;
    }

    return ret; 
}
