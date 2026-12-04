#include <pinocchio/fwd.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/multibody/geometry.hpp>

#include <gtest/gtest.h>
#include <ocs2_ddp/GaussNewtonDDP_MPC.h>
#include <ocs2_mpc/MPC_MRT_Interface.h>
#include <ocs2_robotic_assets/package_path.h>
#include <ocs2_mobile_manipulator/EnvironmentScene.h>
#include <ocs2_mobile_manipulator/MobileManipulatorInterface.h>
#include <ocs2_mobile_manipulator/package_path.h>

#include <algorithm>
#include <limits>

namespace {
using namespace ocs2;
using namespace ocs2::mobile_manipulator;

struct Result {
  double minimumGap = std::numeric_limits<double>::infinity();
  std::string closestObject;
  double positionError;
  double angleError;
};

Result runScenario(const EnvironmentScene& world, bool avoidance) {
  const auto directory = mobile_manipulator::getPath() + "/config/mabi_mobile/";
  const auto urdf = robotic_assets::getPath() + "/resources/mobile_manipulator/mabi_mobile/urdf/mabi_mobile.urdf";
  MobileManipulatorInterface robot(directory + "task_environment.info", "/tmp/ocs2_mabi_environment_test", urdf,
                                    avoidance ? world : EnvironmentScene{});
  auto checkerRobot = robot.getPinocchioInterface();
  const auto checker = createEnvironmentGeometry(checkerRobot, world);
  const auto& model = checkerRobot.getModel();
  auto& data = checkerRobot.getData();
  const auto tool = model.getFrameId(robot.getManipulatorModelInfo().eeFrame);
  pinocchio::forwardKinematics(model, data, robot.getInitialState());
  pinocchio::updateFramePlacements(model, data);
  const Eigen::Vector3d goal = data.oMf[tool].translation() + Eigen::Vector3d(1.8, 0.25, 0.0);
  const Eigen::Quaterniond rotation(data.oMf[tool].rotation());
  const vector_t reference = (vector_t(7) << goal, rotation.coeffs()).finished();

  SystemObservation observation;
  observation.time = 0.0;
  observation.state = robot.getInitialState();
  observation.input.setZero(robot.getManipulatorModelInfo().inputDim);
  robot.getReferenceManagerPtr()->setTargetTrajectories({{0.0}, {reference}, {observation.input}});
  GaussNewtonDDP_MPC mpc(robot.mpcSettings(), robot.ddpSettings(), robot.getRollout(), robot.getOptimalControlProblem(),
                         robot.getInitializer());
  mpc.getSolverPtr()->setReferenceManager(robot.getReferenceManagerPtr());
  MPC_MRT_Interface loop(mpc);
  loop.initRollout(&robot.getRollout());

  Result result;
  // Same target, dynamics and time steps in both trials. Measure *all* collision
  // objects against the same world, including when the solver is blind to it.
  for (int i = 0; i <= 1400; ++i) {
    pinocchio::forwardKinematics(model, data, observation.state);
    pinocchio::updateFramePlacements(model, data);
    const auto distances = checker.computeDistances(checkerRobot);
    for (size_t j = 0; j < distances.size(); ++j) {
      const auto gap = distances[j].min_distance;
      EXPECT_TRUE(std::isfinite(gap));
      if (gap < result.minimumGap) {
        result.minimumGap = gap;
        const auto& geometry = checker.getGeometryModel();
        result.closestObject = geometry.geometryObjects[geometry.collisionPairs[j].first].name;
      }
    }
    if (i == 1400) break;
    if (i % 10 == 0) {
      loop.setCurrentObservation(observation);
      loop.advanceMpc();
      loop.updatePolicy();
    }
    vector_t next;
    loop.rolloutPolicy(observation.time, observation.state, 0.01, next, observation.input, observation.mode);
    observation.state = std::move(next);
    observation.time = (i + 1) * 0.01;
  }
  result.positionError = (data.oMf[tool].translation() - goal).norm();
  result.angleError = rotation.angularDistance(Eigen::Quaterniond(data.oMf[tool].rotation()));
  std::cout << "avoidance=" << avoidance << " minimum_gap_m=" << result.minimumGap
            << " tool_error_m=" << result.positionError << " tool_error_rad=" << result.angleError
            << " closest_object=" << result.closestObject << std::endl;
  return result;
}

TEST(EnvironmentCollision, MabiTracksGoalAroundPost) {
  const auto world = loadEnvironmentScene(mobile_manipulator::getPath() + "/config/mabi_mobile/environment.info");
  const auto blind = runScenario(world, false);
  const auto aware = runScenario(world, true);
  EXPECT_LT(blind.minimumGap, 0.0);
  EXPECT_LT(blind.positionError, 0.015);
  EXPECT_GE(aware.minimumGap, 0.075);
  EXPECT_LT(aware.positionError, 0.015);
  EXPECT_LT(aware.angleError, 0.02);
}
}  // namespace
