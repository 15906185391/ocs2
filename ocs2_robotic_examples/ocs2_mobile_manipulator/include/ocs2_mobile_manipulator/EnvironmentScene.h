#pragma once

#include <string>
#include <vector>

#include <ocs2_self_collision/PinocchioGeometryInterface.h>

namespace ocs2::mobile_manipulator {

// Box centers and full side lengths are in meters in the MPC world frame.
struct WorldBox {
  std::string name;
  Eigen::Vector3d center;
  Eigen::Vector3d size;
};

struct EnvironmentScene {
  std::vector<WorldBox> boxes;
  double clearance = 0.08;
  double weight = 1500.0;
};

EnvironmentScene loadEnvironmentScene(const std::string& filename);
PinocchioGeometryInterface createEnvironmentGeometry(const PinocchioInterface& robot, const EnvironmentScene& scene);

}  // namespace ocs2::mobile_manipulator
