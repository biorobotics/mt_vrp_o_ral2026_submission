#pragma once

#include <Eigen/Dense>
#include <memory>
#include "MTsearchinstance.h"
#include "mesh.h"

using namespace Eigen;

class MTPolyanyaWrapper {
  public:
    MTPolyanyaWrapper(const std::string &polyanya_path, const std::string &map_save_path);

    MatrixXd shortest_path(const Ref<const Vector2d>& start, const Ref<const Vector2d>& target_p0,
                const Ref<const Vector2d>& target_velocity, double time_window_start, double time_window_end, double vmax);    
  private:
    std::shared_ptr<polyanya::Mesh> mesh;
    //std::shared_ptr<polyanya::MTSearchInstance> si;
};

