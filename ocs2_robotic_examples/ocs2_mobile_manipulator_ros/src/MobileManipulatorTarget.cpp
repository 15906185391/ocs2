/******************************************************************************
Copyright (c) 2017, Farbod Farshidian. All rights reserved.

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

#include <boost/property_tree/info_parser.hpp>
#include <rclcpp/wait_for_message.hpp>
#include <ocs2_msgs/msg/mpc_flattened_controller.hpp>
#include <tf2_ros/buffer.hpp>
#include <tf2_ros/transform_listener.hpp>

#include <ocs2_ros_interfaces/command/TargetTrajectoriesInteractiveMarker.h>

using namespace ocs2;

int main(int argc, char* argv[]) {
  const std::string robotName = "mobile_manipulator";
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node =
      rclcpp::Node::make_shared(robotName + "_target");

  const auto initialFrame = node->declare_parameter<std::string>("initialGoalFrame", "");
  vector_t accepted(7);
  accepted << 0, 0, 1, 0, 0, 0, 1;
  const auto taskFile = node->declare_parameter<std::string>("taskFile", "");
  boost::property_tree::ptree config;
  if (!taskFile.empty()) boost::property_tree::read_info(taskFile, config);
  if (!config.get<std::string>("model_information.secondEeFrame", "").empty()) {
    // Seed from the committed reference, including when RViz targets are restarted mid-motion.
    // Measured TF can differ from this reference under collision costs.
    ocs2_msgs::msg::MpcFlattenedController policy;
    if (!rclcpp::wait_for_message(policy, node, robotName + "_mpc_policy")) return 0;
    const auto& waypoints = policy.plan_target_trajectories.state_trajectory;
    if (waypoints.empty() || (waypoints.back().value.size() != 7 && waypoints.back().value.size() != 14)) {
      throw std::runtime_error("Expected one or two palm poses from MPC");
    }
    const auto& values = waypoints.back().value;
    accepted = Eigen::Map<const Eigen::VectorXf>(values.data(), values.size()).cast<double>();
  } else if (!initialFrame.empty()) {
    tf2_ros::Buffer buffer(node->get_clock());
    tf2_ros::TransformListener listener(buffer, node, true);
    while (rclcpp::ok() && !buffer.canTransform("world", initialFrame, tf2::TimePointZero, tf2::durationFromSec(0.25))) {
      RCLCPP_INFO_THROTTLE(node->get_logger(), *node->get_clock(), 5000, "Waiting for %s", initialFrame.c_str());
    }
    if (!rclcpp::ok()) return 0;
    const auto tf = buffer.lookupTransform("world", initialFrame, tf2::TimePointZero).transform;
    accepted << tf.translation.x, tf.translation.y, tf.translation.z,
        tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w;
  }

  // One server serializes menu selections. The other palm keeps its last committed target.
  TargetTrajectoriesInteractiveMarker markers(node, robotName,
      [&](const std::string& name, const Eigen::Vector3d& position, const Eigen::Quaterniond& orientation,
          const SystemObservation& observation) {
        accepted.segment<7>(name == "Goal" ? 0 : 7) << position, orientation.coeffs();
        return TargetTrajectories({observation.time}, {accepted}, {vector_t::Zero(observation.input.size())});
      });
  for (int offset = 0; offset < accepted.size(); offset += 7) {
    geometry_msgs::msg::Pose pose;
    pose.position.x = accepted[offset];
    pose.position.y = accepted[offset + 1];
    pose.position.z = accepted[offset + 2];
    pose.orientation.x = accepted[offset + 3];
    pose.orientation.y = accepted[offset + 4];
    pose.orientation.z = accepted[offset + 5];
    pose.orientation.w = accepted[offset + 6];
    const auto description = accepted.size() == 7 ? "Right click to send command" : (offset == 0 ? "Right palm" : "Left palm");
    markers.addGoal(offset == 0 ? "Goal" : "LeftGoal", description, pose);
  }
  markers.publishInteractiveMarker();

  // Successful exit
  return 0;
}
