#pragma once

#include <ocs2_core/constraint/StateConstraint.h>
#include <ocs2_core/constraint/StateInputConstraint.h>
#include <ocs2_pinocchio_interface/PinocchioInterface.h>

namespace ocs2 {
namespace mobile_manipulator {

// Flat-floor, unloaded omni base. The support wrench is about the base origin on the floor.
class ZmpConstraint final : public StateInputConstraint {
 public:
  ZmpConstraint(const PinocchioInterface& robot, double halfLength, double halfWidth, double inset, double rampTime);
  ZmpConstraint* clone() const override { return new ZmpConstraint(*this); }
  size_t getNumConstraints(scalar_t) const override { return 10; }
  vector_t getValue(scalar_t, const vector_t& state, const vector_t& input, const PreComputation&) const override;
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t, const vector_t& state, const vector_t& input,
                                                            const PreComputation&) const override;

  std::unique_ptr<StateConstraint> atRest() const;
  // Integrate one linear velocity ramp, limiting its amplitude using the previous applied velocity.
  void advance(const vector_t& state, const vector_t& previous, const vector_t& desired, double dt,
               vector_t& nextState, vector_t& nextInput) const;

 private:
  vector_t supportMargins(const vector_t& state, const vector_t& velocity, const vector_t& bodyAcceleration) const;
  vector_t evaluate(const vector_t& state, const vector_t& input, VectorFunctionLinearApproximation* linearization) const;
  mutable PinocchioInterface robot_;  // Each solver clone owns its own Pinocchio data.
  Eigen::Matrix<double, 5, 6> faces_;
  double loadFloor_;
  double rampTime_;
};

}  // namespace mobile_manipulator
}  // namespace ocs2
