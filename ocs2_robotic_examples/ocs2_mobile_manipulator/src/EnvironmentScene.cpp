#include <pinocchio/fwd.hpp>
#include <pinocchio/multibody/geometry.hpp>
#include <hpp/fcl/shape/geometric_shapes.h>

#include <boost/property_tree/info_parser.hpp>
#include <cmath>
#include <set>
#include <stdexcept>

#include "ocs2_mobile_manipulator/EnvironmentScene.h"

namespace ocs2::mobile_manipulator {

EnvironmentScene loadEnvironmentScene(const std::string& filename) {
  EnvironmentScene scene;
  if (filename.empty()) {
    return scene;
  }

  boost::property_tree::ptree tree;
  boost::property_tree::read_info(filename, tree);
  scene.clearance = tree.get<double>("clearance");
  scene.weight = tree.get<double>("weight");
  for (const auto& entry : tree.get_child("boxes")) {
    const auto& box = entry.second;
    scene.boxes.push_back({entry.first, {box.get<double>("x"), box.get<double>("y"), box.get<double>("z")},
                           {box.get<double>("sizeX"), box.get<double>("sizeY"), box.get<double>("sizeZ")}});
  }
  if (scene.boxes.empty()) {
    throw std::invalid_argument("Environment scene contains no boxes: " + filename);
  }
  return scene;
}

PinocchioGeometryInterface createEnvironmentGeometry(const PinocchioInterface& robot, const EnvironmentScene& scene) {
  if (!std::isfinite(scene.clearance) || scene.clearance < 0.0 || !std::isfinite(scene.weight) || scene.weight <= 0.0) {
    throw std::invalid_argument("Environment clearance must be nonnegative and weight must be positive and finite.");
  }

  PinocchioGeometryInterface geometry(robot, std::vector<std::pair<size_t, size_t>>{});
  auto& model = geometry.getGeometryModel();
  const auto robotObjectCount = model.geometryObjects.size();
  if (!robotObjectCount) {
    throw std::invalid_argument("Environment avoidance requires URDF collision geometry.");
  }

  std::set<std::string> names;
  for (const auto& box : scene.boxes) {
    if (!box.center.allFinite() || !box.size.allFinite() || (box.size.array() <= 0.0).any() || !names.insert(box.name).second) {
      throw std::invalid_argument("Invalid environment box: " + box.name);
    }
    const pinocchio::SE3 placement(Eigen::Matrix3d::Identity(), box.center);
    const auto shape = std::make_shared<hpp::fcl::Box>(box.size.x(), box.size.y(), box.size.z());
    // Joint zero is the universe. The obstacle stays fixed as the mobile base moves.
    const auto obstacle = model.addGeometryObject(pinocchio::GeometryObject("world/" + box.name, 0, placement, shape));
    for (size_t i = 0; i < robotObjectCount; ++i) {
      model.addCollisionPair(pinocchio::CollisionPair(i, obstacle));
    }
  }
  return geometry;
}

}  // namespace ocs2::mobile_manipulator
