/******************************************************************************
Copyright (c) 2020, Farbod Farshidian. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

 * Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

 * Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ******************************************************************************/

#include "OnlineEnvironment.h"
#include <ocs2_mobile_manipulator/MobileManipulatorPreComputation.h>
#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <ocs2_mobile_manipulator/EnvironmentScene.h>
#include <ocs2_mobile_manipulator/MobileManipulatorInterface.h>
#include <ocs2_ros_interfaces/mpc/MPC_ROS_Interface.h>
#include <ocs2_ros_interfaces/synchronized_module/RosReferenceManager.h>

#include <chrono>
#include <stdexcept>
#include <thread>
#include <visualization_msgs/msg/marker_array.hpp>

#include "rclcpp/rclcpp.hpp"

using namespace ocs2;
using namespace mobile_manipulator;

int main(int argc, char** argv) {
  const std::string robotName = "mobile_manipulator";

  // Initialize ros node
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node =
      rclcpp::Node::make_shared(robotName + "_mpc");

  const std::string taskFile =
      node->declare_parameter<std::string>("taskFile", "");
  const std::string libFolder =
      node->declare_parameter<std::string>("libFolder", "");
  const std::string urdfFile =
      node->declare_parameter<std::string>("urdfFile", "");
  if (taskFile.empty() || libFolder.empty() || urdfFile.empty()) {
    throw std::runtime_error(
        "[MobileManipulatorMpcNode] Parameters 'taskFile', 'libFolder', and "
        "'urdfFile' are required.");
  }
  std::cerr << "Loading task file: " << taskFile << std::endl;
  std::cerr << "Loading library folder: " << libFolder << std::endl;
  std::cerr << "Loading urdf file: " << urdfFile << std::endl;
  // Robot interface
  const auto scene = loadEnvironmentScene(node->declare_parameter<std::string>("environmentFile", ""));
  MobileManipulatorInterface interface(taskFile, libFolder, urdfFile, scene);

  using MarkerArray = visualization_msgs::msg::MarkerArray;
  auto scenePublisher = node->create_publisher<MarkerArray>(robotName + "/environment", rclcpp::QoS(1).transient_local());
  MarkerArray obstacles;
  for (const auto& box : scene.boxes) {
    visualization_msgs::msg::Marker marker;
    marker.header.frame_id = "world";
    marker.ns = "environment";
    marker.id = static_cast<int>(obstacles.markers.size());
    marker.type = marker.CUBE;
    marker.pose.position.x = box.center.x();
    marker.pose.position.y = box.center.y();
    marker.pose.position.z = box.center.z();
    marker.pose.orientation.w = 1.0;
    marker.scale.x = box.size.x();
    marker.scale.y = box.size.y();
    marker.scale.z = box.size.z();
    marker.color.r = 0.95;
    marker.color.g = 0.40;
    marker.color.a = 0.8;
    obstacles.markers.push_back(marker);
  }
  scenePublisher->publish(obstacles);

  // ROS ReferenceManager
  auto rosReferenceManagerPtr = std::make_shared<ocs2::RosReferenceManager>(
      robotName, interface.getReferenceManagerPtr());
  rosReferenceManagerPtr->subscribe(node);

  auto problem = interface.getOptimalControlProblem();
  std::shared_ptr<OnlineEnvironment> online;
  if (node->declare_parameter<bool>("onlineEnvironment", false)) {
    online = std::make_shared<OnlineEnvironment>(node);
    problem.preComputationPtr = std::make_unique<MobileManipulatorPreComputation>(
        interface.getPinocchioInterface(), interface.getManipulatorModelInfo());
    auto cost = makeOnlineCollisionCost(interface.getPinocchioInterface(), online,
        node->declare_parameter<double>("onlineClearance", scene.clearance),
        node->declare_parameter<double>("onlineWeight", scene.weight));
    problem.finalSoftConstraintPtr->add("onlineEnvironment", std::unique_ptr<StateCost>(cost->clone()));
    problem.stateSoftConstraintPtr->add("onlineEnvironment", std::move(cost));
    RCLCPP_INFO(node->get_logger(), "Waiting for the first fresh world-frame ESDF");
    while (rclcpp::ok() && !online->ready()) {
      rclcpp::spin_some(node);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!rclcpp::ok()) return 0;
  }

  // MPC
  ocs2::GaussNewtonDDP_MPC mpc(
      interface.mpcSettings(), interface.ddpSettings(), interface.getRollout(),
      problem, interface.getInitializer());
  mpc.getSolverPtr()->setReferenceManager(rosReferenceManagerPtr);

  if (online) mpc.getSolverPtr()->addSynchronizedModule(online);

  // Launch MPC ROS node
  MPC_ROS_Interface mpcNode(mpc, robotName);
  mpcNode.launchNodes(node);

  // Successful exit
  return 0;
}
