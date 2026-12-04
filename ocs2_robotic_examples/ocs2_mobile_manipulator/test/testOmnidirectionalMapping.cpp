#include <gtest/gtest.h>
#include <ocs2_mobile_manipulator/MobileManipulatorPinocchioMapping.h>
#include <cmath>

namespace ocs2::mobile_manipulator {
TEST(OmnidirectionalMapping, BodyTwistAndJointRatesInWorldCoordinates) {
  ManipulatorModelInfo info{};
  info.manipulatorModelType = ManipulatorModelType::OmnidirectionalMobileManipulator;
  info.stateDim = info.inputDim = 10;
  info.armDim = 7;
  MobileManipulatorPinocchioMappingTpl<scalar_t> mapping(info);
  vector_t x = vector_t::Zero(10);
  x(2) = std::acos(-1.0) / 2.0;
  vector_t u = vector_t::LinSpaced(10, 1., 10.);
  vector_t expected = u;
  expected.head<2>() << -u(1), u(0);
  EXPECT_TRUE(mapping.getPinocchioJointVelocity(x, u).isApprox(expected));
  const auto jac = mapping.getOcs2Jacobian(x, matrix_t::Zero(10, 10), matrix_t::Identity(10, 10));
  EXPECT_TRUE((jac.second * u).isApprox(expected));
}
}  // namespace ocs2::mobile_manipulator
