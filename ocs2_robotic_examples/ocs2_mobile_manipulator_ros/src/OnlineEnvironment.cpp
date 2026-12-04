#include <hpp/fcl/shape/geometric_shapes.h>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/fwd.hpp>
#include <pinocchio/multibody/geometry.hpp>

#include "OnlineEnvironment.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <ocs2_mobile_manipulator/MobileManipulatorPreComputation.h>
#include <ocs2_self_collision/PinocchioGeometryInterface.h>

namespace ocs2::mobile_manipulator {
namespace {
using Vec = Eigen::Vector3d;
template <typename Point> Vec xyz(const Point &v) { return {v.x, v.y, v.z}; }

bool valid(const OnlineEnvironment::Map &m) {
  size_t count = 1;
  for (auto n : m.size) {
    if (n < 2 || n > 4000000 / count)
      return false;
    count *= n;
  }
  if (m.header.frame_id != "world" || !xyz(m.origin).allFinite() ||
      !std::isfinite(m.resolution) || m.resolution <= 0 ||
      m.distances.size() != count || m.moving_obstacles.size() > 256)
    return false;
  for (const auto &o : m.moving_obstacles) {
    if (!xyz(o.center).allFinite() || !xyz(o.velocity).allFinite() ||
        !std::isfinite(o.radius) || o.radius <= 0)
      return false;
  }
  return std::all_of(m.distances.begin(), m.distances.end(),
                     [](float d) { return std::isfinite(d); });
}

struct Distance {
  double value;
  Vec gradient;
};

// Trilinear interpolation and its analytic derivative on the same cell.
// Treat the edge of the mapped volume as a wall.
Distance distanceAt(const OnlineEnvironment::Map &m, const Vec &p,
                    double ahead) {
  const Vec u = (p - xyz(m.origin)) / m.resolution;
  const Vec last(m.size[0] - 1, m.size[1] - 1, m.size[2] - 1);
  Eigen::Index lo, hi;
  const double lower = u.minCoeff(&lo), upper = (last - u).minCoeff(&hi);
  Distance result{m.resolution * std::min(lower, upper), Vec::Zero()};
  result.gradient[lower <= upper ? lo : hi] = lower <= upper ? 1.0 : -1.0;
  if (result.value < 0)
    return result;
  const Eigen::Vector3i cell = u.cwiseMin(last - Vec::Ones()).cast<int>();
  const Vec fraction = u - cell.cast<double>();
  Distance field{0.0, Vec::Zero()};
  for (int x = 0; x < 2; ++x)
    for (int y = 0; y < 2; ++y)
      for (int z = 0; z < 2; ++z) {
        const size_t index =
            ((cell.x() + x) * m.size[1] + cell.y() + y) * m.size[2] + cell.z() +
            z;
        const double d = m.distances[index];
        const double wx = x ? fraction.x() : 1 - fraction.x(),
                     wy = y ? fraction.y() : 1 - fraction.y(),
                     wz = z ? fraction.z() : 1 - fraction.z();
        field.value += d * wx * wy * wz;
        field.gradient += d * Vec((2 * x - 1) * wy * wz, (2 * y - 1) * wx * wz,
                                  (2 * z - 1) * wx * wy);
      }
  field.gradient /= m.resolution;
  if (field.value < result.value)
    result = field;
  for (const auto &o : m.moving_obstacles) {
    const Vec delta = p - (xyz(o.center) + ahead * xyz(o.velocity));
    const double norm = delta.norm();
    if (norm - o.radius < result.value) {
      result.value = norm - o.radius;
      result.gradient = norm > 1e-10 ? Vec(delta / norm) : Vec::UnitX();
    }
  }
  return result;
}

struct Cover {
  size_t joint;
  std::vector<Vec> centers;
  double radius;
};

std::vector<Cover> coverRobot(const PinocchioInterface &robot) {
  PinocchioGeometryInterface geometry(robot,
                                      std::vector<std::pair<size_t, size_t>>{});
  std::vector<Cover> covers;
  for (const auto &object : geometry.getGeometryModel().geometryObjects) {
    Cover c{object.parentJoint, {}, 0.0};
    if (const auto *cylinder =
            dynamic_cast<const hpp::fcl::Cylinder *>(object.geometry.get())) {
      const int n =
          std::max(1, int(std::ceil(2 * cylinder->halfLength / 0.12)));
      const double half = cylinder->halfLength / n;
      c.radius = std::hypot(cylinder->radius, half);
      for (int i = 0; i < n; ++i)
        c.centers.push_back(object.placement.act(
            Vec(0, 0, (2 * i + 1) * half - cylinder->halfLength)));
    } else {
      // Circumscribe each subdivision of the collision object's local bounding
      // box.
      object.geometry->computeLocalAABB();
      const auto &box = object.geometry->aabb_local;
      const Vec extent = box.max_ - box.min_;
      const Eigen::Vector3i n =
          (extent / 0.18).array().ceil().cast<int>().max(1);
      if ((n.cast<double>().array().prod()) > 4096)
        throw std::invalid_argument("Online collision geometry too large: " +
                                    object.name);
      const Vec step = extent.cwiseQuotient(n.cast<double>());
      c.radius = 0.5 * step.norm();
      for (int x = 0; x < n.x(); ++x)
        for (int y = 0; y < n.y(); ++y)
          for (int z = 0; z < n.z(); ++z)
            c.centers.push_back(object.placement.act(Vec(
                box.min_ + step.cwiseProduct(Vec(x + .5, y + .5, z + .5)))));
    }
    covers.push_back(std::move(c));
  }
  if (covers.empty())
    throw std::invalid_argument(
        "Online avoidance requires URDF collision geometry");
  return covers;
}

class OnlineCost final : public StateCost {
public:
  OnlineCost(const PinocchioInterface &robot,
             std::shared_ptr<OnlineEnvironment> environment, double clearance,
             double weight)
      : covers_(coverRobot(robot)), environment_(std::move(environment)),
        clearance_(clearance), weight_(weight) {
    if (!(clearance >= 0 && std::isfinite(clearance) && weight > 0 &&
          std::isfinite(weight)))
      throw std::invalid_argument("Invalid online cost settings");
  }
  OnlineCost *clone() const override { return new OnlineCost(*this); }
  scalar_t getValue(scalar_t t, const vector_t &, const TargetTrajectories &,
                    const PreComputation &pc) const override {
    return evaluate(t, pc, nullptr);
  }
  ScalarFunctionQuadraticApproximation
  getQuadraticApproximation(scalar_t t, const vector_t &x,
                            const TargetTrajectories &,
                            const PreComputation &pc) const override {
    auto a = ScalarFunctionQuadraticApproximation::Zero(x.size());
    a.f = evaluate(t, pc, &a);
    return a;
  }

private:
  double evaluate(double t, const PreComputation &pc,
                  ScalarFunctionQuadraticApproximation *a) const {
    const auto *map = environment_->map();
    if (!map)
      return 0.0;
    const double ahead = environment_->predictionTime(t);
    const auto &robot =
        cast<MobileManipulatorPreComputation>(pc).getPinocchioInterface();
    const auto &data = robot.getData();
    double cost = 0.0;
    for (const auto &c : covers_) {
      const auto &joint = data.oMi[c.joint];
      Distance worst{std::numeric_limits<double>::infinity(), Vec::Zero()};
      Vec point;
      for (const auto &center : c.centers) {
        const Vec p = joint.act(center);
        const auto d = distanceAt(*map, p, ahead);
        if (d.value < worst.value) {
          worst = d;
          point = p;
        }
      }
      const double residual = worst.value - c.radius - clearance_;
      if (residual >= 0)
        continue;
      cost += 0.5 * weight_ * residual * residual;
      if (a) {
        matrix_t J = matrix_t::Zero(6, robot.getModel().nv);
        pinocchio::getJointJacobian(robot.getModel(), data, c.joint,
                                    pinocchio::LOCAL_WORLD_ALIGNED, J);
        const vector_t g =
            J.topRows(3).transpose() * worst.gradient +
            J.bottomRows(3).transpose() *
                (point - joint.translation()).cross(worst.gradient);
        a->dfdx.noalias() += (weight_ * residual) * g;
        a->dfdxx.noalias() += weight_ * g * g.transpose();
      }
    }
    return cost;
  }
  std::vector<Cover> covers_;
  std::shared_ptr<OnlineEnvironment> environment_;
  double clearance_, weight_;
};
} // namespace

OnlineEnvironment::OnlineEnvironment(const rclcpp::Node::SharedPtr &node)
    : node_(node) {
  predictionHorizon_ =
      node->declare_parameter<double>("obstaclePredictionHorizon", 1.0);
  maxAge_ = node->declare_parameter<double>("mapMaxAge", 1.0);
  if (!(predictionHorizon_ > 0 && maxAge_ > 0 &&
        std::isfinite(predictionHorizon_) && std::isfinite(maxAge_)))
    throw std::invalid_argument("Invalid online map timing parameters");
  applied_ = node->create_publisher<std_msgs::msg::Header>(
      "mobile_manipulator/esdf_applied", rclcpp::QoS(1).transient_local());
  subscription_ = node->create_subscription<Map>(
      "mobile_manipulator/esdf", rclcpp::QoS(1).transient_local(),
      [this](Map::ConstSharedPtr map) {
        if (map->header.stamp.sec < 0 ||
            map->header.stamp.nanosec >= 1000000000U)
          return;
        const auto stamp = rclcpp::Time(map->header.stamp);
        const auto now = node_->now();
        const double age = (now - stamp).seconds();
        if (!valid(*map) || age > maxAge_ || age < -0.05) {
          RCLCPP_WARN_THROTTLE(node_->get_logger(), *node_->get_clock(), 2000,
                               "Ignoring invalid or stale ESDF");
          return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        // On a ROS clock rewind (e.g. bag replay), start a new sequence.
        if (!pending_ || stamp > rclcpp::Time(pending_->header.stamp) ||
            (rclcpp::Time(pending_->header.stamp) - now).seconds() > 0.05)
          pending_ = std::move(map);
      });
}
double OnlineEnvironment::predictionTime(double queryTime) const {
  return std::clamp(queryTime - measurementTime_, 0.0, predictionHorizon_);
}
bool OnlineEnvironment::ready() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return pending_ &&
         (node_->now() - rclcpp::Time(pending_->header.stamp)).seconds() <=
             maxAge_;
}
void OnlineEnvironment::preSolverRun(scalar_t init, scalar_t, const vector_t &,
                                     const ReferenceManagerInterface &) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!pending_)
    return;
  const bool changed = active_ != pending_;
  active_ = pending_;
  const double age =
      (node_->now() - rclcpp::Time(active_->header.stamp)).seconds();
  measurementTime_ = init - std::max(0.0, age);
  if (age > maxAge_)
    RCLCPP_WARN_THROTTLE(
        node_->get_logger(), *node_->get_clock(), 2000,
        "ESDF stale; retaining last occupancy and capped prediction");
  if (changed)
    applied_->publish(active_->header);
}
std::unique_ptr<StateCost>
makeOnlineCollisionCost(const PinocchioInterface &robot,
                        std::shared_ptr<OnlineEnvironment> env,
                        double clearance, double weight) {
  return std::make_unique<OnlineCost>(robot, std::move(env), clearance, weight);
}
} // namespace ocs2::mobile_manipulator
