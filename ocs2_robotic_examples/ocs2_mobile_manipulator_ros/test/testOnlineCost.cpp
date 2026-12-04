#include "../src/OnlineEnvironment.h"
#include <ament_index_cpp/get_package_share_directory.hpp>
#include <gtest/gtest.h>
#include <ocs2_mobile_manipulator/MobileManipulatorInterface.h>
#include <ocs2_mobile_manipulator/MobileManipulatorPreComputation.h>
#include <ocs2_oc/synchronized_module/ReferenceManager.h>

namespace ocs2::mobile_manipulator {
TEST(OnlineCost, MapSwapGradientAndPrediction) {
  rclcpp::init(0, nullptr);
  auto node =
      rclcpp::Node::make_shared("online_cost_test", "/online_cost_regression");
  auto world = std::make_shared<OnlineEnvironment>(node);
  auto pub = node->create_publisher<OnlineEnvironment::Map>(
      "mobile_manipulator/esdf", rclcpp::QoS(1).transient_local());
  MobileManipulatorInterface robot(
      ament_index_cpp::get_package_share_directory("ocs2_mobile_manipulator") +
          "/config/mabi_mobile/task_environment.info",
      "/tmp/ocs2_online_cost_test",
      ament_index_cpp::get_package_share_directory("ocs2_robotic_assets") +
          "/resources/mobile_manipulator/mabi_mobile/urdf/mabi_mobile.urdf");
  MobileManipulatorPreComputation pc(robot.getPinocchioInterface(),
                                     robot.getManipulatorModelInfo());
  auto cost =
      makeOnlineCollisionCost(robot.getPinocchioInterface(), world, 0.08, 10.);
  OnlineEnvironment::Map map;
  map.header.frame_id = "world";
  map.resolution = .1;
  map.size = {40, 40, 40};
  map.origin.x = map.origin.y = map.origin.z = -2;
  for (int i = 0; i < 40; ++i)
    for (int j = 0; j < 40; ++j)
      for (int k = 0; k < 40; ++k)
        map.distances.push_back((i * .1 - 2) + .37 * (j * .1 - 2) +
                                .17 * (k * .1 - 2) - .05);
  const auto deliver = [&] {
    map.header.stamp = node->now();
    pub->publish(map);
    for (int i = 0; i < 20; ++i) {
      rclcpp::spin_some(node);
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  };
  ReferenceManager reference;
  const vector_t x = robot.getInitialState();
  deliver();
  ASSERT_TRUE(world->ready());
  EXPECT_EQ(world->map(), nullptr);
  world->preSolverRun(10., 11., x, reference);
  ASSERT_NE(world->map(), nullptr);
  const auto stamp = world->map()->header.stamp;
  pc.requestFinal(Request::Cost + Request::Approximation, 10., x);
  const TargetTrajectories target;
  auto a = cost->getQuadraticApproximation(10., x, target, pc);
  const auto value = [&](double t, const vector_t &state) {
    pc.requestFinal(Request::Cost, t, state);
    return cost->getValue(t, state, target, pc);
  };
  ASSERT_GT(a.f, 0.);
  EXPECT_NEAR(a.f, value(10., x), 1e-8);
  for (int i = 0; i < x.size(); ++i) {
    vector_t step = vector_t::Zero(x.size());
    step[i] = 1e-5;
    EXPECT_NEAR(a.dfdx[i], (value(10., x + step) - value(10., x - step)) / 2e-5,
                2e-4);
  }
  std::fill(map.distances.begin(), map.distances.end(), 10.f);
  ocs2_msgs::msg::MovingObstacle sphere;
  sphere.center.x = 2.5;
  sphere.velocity.x = -2.5;
  sphere.center.z = .25;
  sphere.radius = .23;
  map.moving_obstacles = {sphere};
  deliver();
  EXPECT_EQ(world->map()->header.stamp, stamp);
  EXPECT_NEAR(value(10., x), a.f, 1e-8);
  world->preSolverRun(12., 13., x, reference);
  EXPECT_GT(value(13., x), value(12., x) + .01);
  EXPECT_NEAR(value(15., x), value(13., x), 1e-10);
  const auto accepted = world->map()->header.stamp;
  map.header.stamp = node->now() - rclcpp::Duration::from_seconds(3.);
  pub->publish(map);
  rclcpp::spin_some(node);
  map.distances.pop_back();
  deliver();
  world->preSolverRun(14., 15., x, reference);
  EXPECT_EQ(world->map()->header.stamp, accepted);
  rclcpp::shutdown();
}
} // namespace ocs2::mobile_manipulator
