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

#include <ocs2_mobile_manipulator/MobileManipulatorInterface.h>
#include <ocs2_mobile_manipulator/constraint/ZmpConstraint.h>
#include <ocs2_core/soft_constraint/StateInputSoftConstraint.h>
#include <ocs2_mobile_manipulator_ros/MobileManipulatorDummyVisualization.h>
#include <ocs2_mpc/SystemObservation.h>
#include <ocs2_ros_interfaces/mrt/MRT_ROS_Dummy_Loop.h>
#include <ocs2_ros_interfaces/mrt/MRT_ROS_Interface.h>

#include <stdexcept>
#include <pinocchio/algorithm/frames.hpp>

#include "rclcpp/rclcpp.hpp"

using namespace ocs2;
using namespace mobile_manipulator;

namespace {
class ZmpDummyLoop final : public MRT_ROS_Dummy_Loop {
 public:
  ZmpDummyLoop(MRT_ROS_Interface& mrt, MobileManipulatorInterface& interface, const ZmpConstraint& zmp)
      : MRT_ROS_Dummy_Loop(mrt, interface.mpcSettings().mrtDesiredFrequency_, interface.mpcSettings().mpcDesiredFrequency_),
        zmp_(zmp), lastState_(interface.getInitialState()), lastInput_(vector_t::Zero(lastState_.size())) {}
 private:
  void modifyObservation(SystemObservation& observation) override {
    // The policy supplies the requested end velocity. Integrate the accepted ramp from the last executed state.
    if (observation.time > lastTime_) {
      const vector_t desired = observation.input;
      zmp_.advance(lastState_, lastInput_, desired, observation.time - lastTime_, observation.state, observation.input);
      lastState_ = observation.state;
      lastInput_ = observation.input;
      lastTime_ = observation.time;
    }
  }
  ZmpConstraint zmp_;
  vector_t lastState_, lastInput_;
  double lastTime_ = 0.0;
};
}  // namespace

int main(int argc, char** argv) {
  const std::string robotName = "mobile_manipulator";

  // Initialize ros node
  rclcpp::init(argc, argv);
  rclcpp::Node::SharedPtr node =
      rclcpp::Node::make_shared(robotName + "_mrt");

  const std::string taskFile =
      node->declare_parameter<std::string>("taskFile", "");
  const std::string libFolder =
      node->declare_parameter<std::string>("libFolder", "");
  const std::string urdfFile =
      node->declare_parameter<std::string>("urdfFile", "");
  if (taskFile.empty() || libFolder.empty() || urdfFile.empty()) {
    throw std::runtime_error(
        "[MobileManipulatorDummyMRT] Parameters 'taskFile', 'libFolder', and "
        "'urdfFile' are required.");
  }
  std::cerr << "Loading task file: " << taskFile << std::endl;
  std::cerr << "Loading library folder: " << libFolder << std::endl;
  std::cerr << "Loading urdf file: " << urdfFile << std::endl;
  // Robot Interface
  mobile_manipulator::MobileManipulatorInterface interface(taskFile, libFolder,
                                                           urdfFile);

  // MRT
  MRT_ROS_Interface mrt(robotName);
  mrt.initRollout(&interface.getRollout());
  mrt.launchNodes(node);

  // Visualization
  auto dummyVisualization =
      std::make_shared<mobile_manipulator::MobileManipulatorDummyVisualization>(
          node, interface);

  // Dummy MRT
  std::unique_ptr<MRT_ROS_Dummy_Loop> dummy;
  auto& costs = *interface.getOptimalControlProblem().softConstraintPtr;
  size_t index;
  if (costs.getTermIndex("zmp", index)) {
    dummy = std::make_unique<ZmpDummyLoop>(mrt, interface, costs.get<StateInputSoftConstraint>("zmp").get<ZmpConstraint>());
  } else {
    dummy = std::make_unique<MRT_ROS_Dummy_Loop>(mrt, interface.mpcSettings().mrtDesiredFrequency_,
                                                interface.mpcSettings().mpcDesiredFrequency_);
  }
  dummy->subscribeObservers({dummyVisualization});

  // initial state
  SystemObservation initObservation;
  initObservation.state = interface.getInitialState();
  initObservation.input.setZero(interface.getManipulatorModelInfo().inputDim);
  initObservation.time = 0.0;

  // initial command
  const auto& info = interface.getManipulatorModelInfo();
  vector_t initTarget(7);
  initTarget.head(3) << 1, 0, 1;
  initTarget.tail(4) << Eigen::Quaternion<scalar_t>(1, 0, 0, 0).coeffs();
  const bool online = node->declare_parameter<bool>("onlineEnvironment", false);
  if (!node->declare_parameter<std::string>("environmentFile", "").empty() || online || !info.secondEeFrame.empty()) {
    // Wait for a user goal at the actual tool pose in the obstacle scene.
    auto kinematics = interface.getPinocchioInterface();
    const auto& model = kinematics.getModel();
    auto& data = kinematics.getData();
    pinocchio::framesForwardKinematics(model, data, initObservation.state);
    std::vector<std::string> frames{info.eeFrame};
    if (!info.secondEeFrame.empty()) frames.push_back(info.secondEeFrame);
    initTarget.resize(7 * frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
      const auto& tool = data.oMf[model.getFrameId(frames[i])];
      initTarget.segment<7>(7 * i) << tool.translation(), Eigen::Quaterniond(tool.rotation()).coeffs();
    }
  }
  const vector_t zeroInput =
      vector_t::Zero(interface.getManipulatorModelInfo().inputDim);
  const TargetTrajectories initTargetTrajectories({initObservation.time},
                                                  {initTarget}, {zeroInput});

  // Run dummy (loops while ros is ok)
  try {
    dummy->run(initObservation, initTargetTrajectories);
  } catch (const std::runtime_error&) {
    // SIGINT can invalidate the context while the dummy loop is spinning or sleeping.
    if (rclcpp::ok(node->get_node_base_interface()->get_context())) {
      throw;
    }
  }

  // Successful exit
  return 0;
}
