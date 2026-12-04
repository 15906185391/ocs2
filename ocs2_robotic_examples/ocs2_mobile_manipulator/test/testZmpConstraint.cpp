#include <pinocchio/multibody/model.hpp>
#include <gtest/gtest.h>
#include <ocs2_mobile_manipulator/constraint/ZmpConstraint.h>

namespace ocs2::mobile_manipulator {
namespace {
// A planar trolley with a massive tilting body, using the same base joint convention as R1.
PinocchioInterface trolley() {
  pinocchio::Model model;
  pinocchio::JointModelComposite base;
  base.addJoint(pinocchio::JointModelPX()).addJoint(pinocchio::JointModelPY()).addJoint(pinocchio::JointModelRZ());
  const auto root = model.addJoint(0, base, pinocchio::SE3::Identity(), "base");
  const auto torso = model.addJoint(root, pinocchio::JointModelRY(), pinocchio::SE3::Identity(), "torso");
  model.appendBodyToJoint(root, pinocchio::Inertia(10, Eigen::Vector3d(0, 0, 0.2), Eigen::Matrix3d::Identity()));
  model.appendBodyToJoint(torso, pinocchio::Inertia(10, Eigen::Vector3d(0, 0, 0.8), Eigen::Matrix3d::Identity()));
  return PinocchioInterface(model);
}

TEST(Zmp, StaticLeanAndBrakingHaveExpectedEdgeAndSign) {
  ZmpConstraint zmp(trolley(), 0.23, 0.20, 0.03, 0.1);
  vector_t q = vector_t::Zero(4), u = q;
  PreComputation pc;
  auto h = zmp.getValue(0, q, u, pc);
  EXPECT_NEAR(h[0], 0.20, 1e-12);
  EXPECT_NEAR(h[2], 0.17, 1e-12);
  u[0] = 0.5;
  h = zmp.getValue(0, q, u, pc);
  EXPECT_NEAR(h[0], 0.20 - 0.5 * 5.0 / 9.81, 1e-12);
  EXPECT_LT(h[0], 0.0);
  EXPECT_NEAR(h[6], h[0], 1e-12);
  q[3] = 1.0;
  u.setZero();
  EXPECT_NEAR(zmp.getValue(0, q, u, pc)[0], 0.20 - 0.4 * std::sin(1.0), 1e-12);
  EXPECT_THROW(ZmpConstraint(trolley(), 0.2, 0.1, 0.11, 0.1), std::invalid_argument);
}

TEST(Zmp, AppliedVelocityReversalRespectsSupportOnTheMrtStep) {
  ZmpConstraint zmp(trolley(), 0.23, 0.20, 0.03, 0.1);
  vector_t q = vector_t::Zero(4), old = q, desired = q, next, applied;
  old[0] = 0.2;
  desired[0] = -0.2;
  zmp.advance(q, old, desired, 0.01, next, applied);
  const double braking = (old[0] - applied[0]) / 0.01;
  EXPECT_NEAR(braking * 0.5 / 9.81, 0.20, 2e-4);
  EXPECT_NEAR(next[0], 0.005 * (old[0] + applied[0]), 1e-12);
  EXPECT_THROW(zmp.advance(q, old, desired, 0.0, next, applied), std::invalid_argument);
  q[3] = 1.0;
  old.setZero();
  EXPECT_THROW(zmp.advance(q, old, old, 0.01, next, applied), std::runtime_error);
}

TEST(Zmp, AnalyticJacobiansMatchPerturbationsIncludingYawAndTorsoVelocity) {
  ZmpConstraint zmp(trolley(), 0.23, 0.20, 0.03, 0.12);
  vector_t q(4), u(4);
  q << -1.5, 0.7, 1.3, -0.24;
  u << 0.2, -0.1, 0.4, 0.6;
  PreComputation pc;
  const auto approx = zmp.getLinearApproximation(0, q, u, pc);
  EXPECT_LT((approx.f - zmp.getValue(0, q, u, pc)).norm(), 1e-10);
  for (int i = 0; i < 4; ++i) {
    const vector_t d = 1e-6 * vector_t::Unit(4, i);
    vector_t dx = (zmp.getValue(0, q + d, u, pc) - zmp.getValue(0, q - d, u, pc)) / 2e-6;
    vector_t du = (zmp.getValue(0, q, u + d, pc) - zmp.getValue(0, q, u - d, pc)) / 2e-6;
    EXPECT_LT((approx.dfdx.col(i) - dx).norm(), 1e-7);
    EXPECT_LT((approx.dfdu.col(i) - du).norm(), 1e-7);
  }
}
}  // namespace
}  // namespace ocs2::mobile_manipulator
