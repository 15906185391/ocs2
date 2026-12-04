#include <ocs2_mobile_manipulator/constraint/ZmpConstraint.h>

#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/rnea-derivatives.hpp>
#include <pinocchio/algorithm/rnea.hpp>

namespace ocs2 {
namespace mobile_manipulator {

namespace {
class RestingZmp final : public StateConstraint {
 public:
  explicit RestingZmp(const ZmpConstraint& zmp) : StateConstraint(ConstraintOrder::Linear), zmp_(zmp) {}
  RestingZmp* clone() const override { return new RestingZmp(*this); }
  size_t getNumConstraints(scalar_t) const override { return 4; }
  vector_t getValue(scalar_t t, const vector_t& x, const PreComputation& pc) const override {
    return zmp_.getValue(t, x, vector_t::Zero(x.size()), pc).head<4>();
  }
  VectorFunctionLinearApproximation getLinearApproximation(scalar_t t, const vector_t& x, const PreComputation& pc) const override {
    auto full = zmp_.getLinearApproximation(t, x, vector_t::Zero(x.size()), pc);
    VectorFunctionLinearApproximation result(4, x.size(), 0);
    result.f = full.f.head<4>();
    result.dfdx = full.dfdx.topRows<4>();
    return result;
  }
 private:
  ZmpConstraint zmp_;
};

Eigen::Vector2d worldVelocity(double yaw, const vector_t& u) {
  return Eigen::Rotation2Dd(yaw) * u.head<2>();
}

// For linearly varying body velocities, yaw and joint displacement integrate exactly.
// Simpson quadrature integrates the rotating XY translation over this short MRT step.
vector_t rampState(const vector_t& x, const vector_t& u0, const vector_t& u1, double dt) {
  const vector_t mid = 0.5 * (u0 + u1);
  vector_t next = x + dt * mid;
  const double midYaw = x[2] + dt * (3.0 * u0[2] + u1[2]) / 8.0;
  next.head<2>() = x.head<2>() + dt / 6.0 *
      (worldVelocity(x[2], u0) + 4.0 * worldVelocity(midYaw, mid) + worldVelocity(next[2], u1));
  return next;
}
}  // namespace

std::unique_ptr<StateConstraint> ZmpConstraint::atRest() const {
  return std::make_unique<RestingZmp>(*this);
}

ZmpConstraint::ZmpConstraint(const PinocchioInterface& robot, double halfLength, double halfWidth, double inset, double rampTime)
    : StateInputConstraint(ConstraintOrder::Linear), robot_(robot), rampTime_(rampTime) {
  const double x = halfLength - inset;
  const double y = halfWidth - inset;
  const double weight = -pinocchio::computeTotalMass(robot.getModel()) * robot.getModel().gravity.linear().z();
  if (!(std::isfinite(x) && std::isfinite(y) && std::isfinite(rampTime) && x > 0 && y > 0 && inset >= 0 &&
        rampTime > 0 && std::isfinite(weight) && weight > 0)) {
    throw std::invalid_argument("Invalid ZMP footprint, margin, mass or velocity ramp time");
  }
  // zmp = (-My, Mx) / Fz. Use moment inequalities directly: no division by a near-zero normal force.
  // Normalize by robot weight to give residuals in metres. Require at least 10% nominal normal load.
  const double scale = std::min(x, y);
  faces_ << 0, 0, x, 0, 1, 0,
            0, 0, x, 0,-1, 0,
            0, 0, y,-1, 0, 0,
            0, 0, y, 1, 0, 0,
            0, 0, scale, 0, 0, 0;
  faces_ /= weight;
  loadFloor_ = 0.1 * scale;
}

vector_t ZmpConstraint::supportMargins(const vector_t& x, const vector_t& u, const vector_t& bodyAcceleration) const {
  vector_t q = x, v = u, a = bodyAcceleration;
  q.head<3>().setZero();
  v.head<2>().setZero();
  a[0] -= u[2] * u[1];
  a[1] += u[2] * u[0];
  auto& data = robot_.getData();
  pinocchio::rnea(robot_.getModel(), data, q, v, a);
  vector_t margins = faces_ * data.f[1].toVector();
  margins[4] -= loadFloor_;
  return margins;
}

void ZmpConstraint::advance(const vector_t& x, const vector_t& previous, const vector_t& desired, double dt,
                            vector_t& nextState, vector_t& nextInput) const {
  if (!(std::isfinite(dt) && dt > 0 && x.allFinite() && previous.allFinite() && desired.allFinite())) {
    throw std::invalid_argument("Invalid ZMP velocity transition");
  }
  // Leave 10 micrometres of normalized wrench slack for float32 ROS observation roundoff.
  constexpr double tolerance = 1e-5;
  const auto feasible = [&](const vector_t& u) {
    const vector_t accel = (u - previous) / dt;
    const vector_t mid = 0.5 * (u + previous);
    const vector_t end = rampState(x, previous, u, dt);
    return supportMargins(x, previous, accel).minCoeff() >= tolerance &&
           supportMargins(rampState(x, previous, mid, dt / 2), mid, accel).minCoeff() >= tolerance &&
           supportMargins(end, u, accel).minCoeff() >= tolerance &&
           supportMargins(end, u, -u / rampTime_).minCoeff() >= tolerance &&
           supportMargins(end, u, u / rampTime_).minCoeff() >= tolerance;
  };
  nextInput = desired;
  if (!feasible(desired)) {
    vector_t safe = previous;
    if (!feasible(safe)) {
      // Coasting can itself carry the body toward an edge. Try progressively gentler braking.
      bool found = false;
      for (double reduction = 1.0; reduction >= 1.0 / 16384.0; reduction *= 0.5) {
        safe = (1.0 - reduction) * previous;
        if (feasible(safe)) {
          found = true;
          break;
        }
      }
      if (!found) throw std::runtime_error("ZMP: no admissible coasting or braking transition; stopping simulated rollout");
    }
    vector_t unsafe = desired;
    for (int i = 0; i < 14; ++i) {
      const vector_t trial = 0.5 * (safe + unsafe);
      if (feasible(trial)) safe = trial;
      else unsafe = trial;
    }
    nextInput = safe;
  }
  nextState = rampState(x, previous, nextInput, dt);
}

vector_t ZmpConstraint::getValue(scalar_t, const vector_t& state, const vector_t& input, const PreComputation&) const {
  return evaluate(state, input, nullptr);
}

VectorFunctionLinearApproximation ZmpConstraint::getLinearApproximation(scalar_t, const vector_t& state, const vector_t& input,
                                                                       const PreComputation&) const {
  VectorFunctionLinearApproximation result(10, state.size(), input.size());
  result.f = evaluate(state, input, &result);
  return result;
}

vector_t ZmpConstraint::evaluate(const vector_t& state, const vector_t& input, VectorFunctionLinearApproximation* approx) const {
  // Choose inertial axes instantaneously aligned with the base. Translation and heading cancel on level ground.
  vector_t q = state;
  q.head<3>().setZero();
  // A constant translational boost leaves the ground wrench unchanged. Removing base
  // translation from v also avoids differentiating the composite PX/PY/RZ motion subspace.
  vector_t v = input;
  v.head<2>().setZero();
  const auto& model = robot_.getModel();
  auto& data = robot_.getData();
  vector_t values(10);
  for (int sample = 0; sample < 2; ++sample) {
    const double rate = (sample == 0 ? -1.0 : 1.0) / rampTime_;
    const int row = 5 * sample;
    if (!approx) {
      values.segment<5>(row) = supportMargins(state, input, rate * input);
      continue;
    }
    vector_t a = rate * input;
    // Body-frame base translation rotates with yaw even at constant body velocity.
    a[0] -= input[2] * input[1];
    a[1] += input[2] * input[0];

    pinocchio::computeRNEADerivatives(model, data, q, v, a);
    values.segment<5>(row) = faces_ * data.of[1].toVector();
    approx->dfdx.middleRows<5>(row) = faces_ * data.dFdq;
    approx->dfdx.block(row, 0, 5, 3).setZero();
    auto du = approx->dfdu.middleRows<5>(row);
    du = faces_ * (data.dFdv + rate * data.dFda);
    const Eigen::Matrix<double, 5, 2> baseAcc = faces_ * data.dFda.leftCols<2>();
    du.col(0) = rate * baseAcc.col(0) + input[2] * baseAcc.col(1);
    du.col(1) = rate * baseAcc.col(1) - input[2] * baseAcc.col(0);
    du.col(2) += input[0] * baseAcc.col(1) - input[1] * baseAcc.col(0);

    values[row + 4] -= loadFloor_;
  }
  return values;
}

}  // namespace mobile_manipulator
}  // namespace ocs2
