#pragma once

#include <mutex>
#include <ocs2_core/cost/StateCost.h>
#include <ocs2_msgs/msg/local_esdf.hpp>
#include <ocs2_oc/synchronized_module/SolverSynchronizedModule.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>
#include <rclcpp/rclcpp.hpp>

namespace ocs2::mobile_manipulator {

class OnlineEnvironment final : public SolverSynchronizedModule {
public:
  using Map = ocs2_msgs::msg::LocalEsdf;
  explicit OnlineEnvironment(const rclcpp::Node::SharedPtr &node);
  bool ready() const;
  void preSolverRun(scalar_t init, scalar_t, const vector_t &,
                    const ReferenceManagerInterface &) override;
  void postSolverRun(const PrimalSolution &) override {}

  // Read only by the solver workers between preSolverRun and postSolverRun.
  const Map *map() const { return active_.get(); }
  double predictionTime(double queryTime) const;

private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Subscription<Map>::SharedPtr subscription_;
  rclcpp::Publisher<std_msgs::msg::Header>::SharedPtr applied_;
  mutable std::mutex mutex_;
  Map::ConstSharedPtr pending_;
  Map::ConstSharedPtr active_;
  double measurementTime_ = 0.0;
  double predictionHorizon_;
  double maxAge_;
};

std::unique_ptr<StateCost>
makeOnlineCollisionCost(const PinocchioInterface &robot,
                        std::shared_ptr<OnlineEnvironment> environment,
                        double clearance, double weight);
} // namespace ocs2::mobile_manipulator
