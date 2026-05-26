#include "noci/model.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace noci {
namespace {

float sigmoid(const float x) {
    return 1.0F / (1.0F + std::exp(-x));
}

float clamp01(const float x) {
    return std::clamp(x, 0.0F, 1.0F);
}

std::array<float, kActionCount> softmax(const std::array<float, kActionCount>& logits) {
    const float max_logit = *std::max_element(logits.begin(), logits.end());
    std::array<float, kActionCount> probabilities{};
    float sum = 0.0F;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probabilities[i] = std::exp(logits[i] - max_logit);
        sum += probabilities[i];
    }
    for (float& probability : probabilities) {
        probability /= sum;
    }
    return probabilities;
}

template <std::size_t N>
float vectorMean(const Vector<N>& vector) {
    return std::accumulate(vector.begin(), vector.end(), 0.0F) / static_cast<float>(N);
}

}  // namespace

float mean(const Vector<kHiddenDim>& vector) {
    return vectorMean(vector);
}

float memoryMean(const Vector<kMemoryDim>& vector) {
    return vectorMean(vector);
}

float selfMean(const Vector<kSelfDim>& vector) {
    return vectorMean(vector);
}

AgentModel::AgentModel(ModelParams params) : params_(std::move(params)) {}

StepResult AgentModel::step(
    const LatentState& current,
    const Observation& observation,
    const HostState& host,
    const Action action,
    const ObjectiveConfig& objective,
    const AblationConfig& ablation) const {
    StepResult result{};
    result.next = current;
    result.next.step = current.step + 1;

    const float retained_memory = ablation.disable_memory ? 0.0F : memoryMean(current.memory);
    const float retained_self = ablation.disable_self_state ? 0.0F : selfMean(current.self);
    const float p_drive = params_.p_bias + params_.p_nociceptive * observation.nociceptive
        + params_.p_hidden * mean(current.h) + params_.p_memory * retained_memory
        + params_.p_self * retained_self;
    result.next.p = sigmoid(p_drive);
    result.next.z = clamp01(observation.continuity);
    result.next.disruption = clamp01(observation.disruption);
    result.next.identity_loss = clamp01(observation.identity_loss);
    result.next.global = ablation.disable_global_broadcast
        ? 0.0F
        : std::tanh(params_.global_p * result.next.p + 0.15F * retained_memory - 0.1F * result.next.disruption);

    for (std::size_t i = 0; i < kHiddenDim; ++i) {
        const float observed = observation.features[i % kObservationDim];
        result.next.h[i] = std::tanh(
            params_.hidden_decay * current.h[i] + 0.16F * observed + 0.20F * result.next.global
            - 0.08F * result.next.disruption - 0.06F * result.next.identity_loss);
    }

    for (std::size_t i = 0; i < kMemoryDim; ++i) {
        if (ablation.disable_memory) {
            result.next.memory[i] = 0.0F;
            continue;
        }
        const float action_signal = action == Action::Noop ? -0.02F : 0.02F;
        result.next.memory[i] = std::tanh(
            params_.memory_decay * current.memory[i] + params_.memory_p * result.next.p
            + params_.memory_z * result.next.z + params_.memory_disruption * result.next.disruption
            + params_.memory_loss * result.next.identity_loss + action_signal);
    }

    const float new_memory = memoryMean(result.next.memory);
    for (std::size_t i = 0; i < kSelfDim; ++i) {
        if (ablation.disable_self_state) {
            result.next.self[i] = 0.0F;
            continue;
        }
        result.next.self[i] = std::tanh(
            params_.self_decay * current.self[i] + params_.self_memory * new_memory
            + params_.self_p * result.next.p + 0.10F * result.next.z - 0.10F * result.next.disruption
            - 0.10F * result.next.identity_loss);
    }

    const float self_state = selfMean(result.next.self);
    for (std::size_t i = 0; i < kActionCount; ++i) {
        result.logits[i] = params_.policy_bias[i] + params_.policy_p[i] * result.next.p
            + params_.policy_z[i] * result.next.z + params_.policy_disruption[i] * result.next.disruption
            + params_.policy_loss[i] * result.next.identity_loss + 0.08F * new_memory + 0.08F * self_state;
        if (host.operator_veto && i != static_cast<std::size_t>(Action::Noop)) {
            result.logits[i] = -100.0F;
        }
    }
    result.probabilities = softmax(result.logits);
    result.next.value = params_.value_bias + params_.value_p * result.next.p + params_.value_z * result.next.z
        + params_.value_disruption * result.next.disruption + params_.value_loss * result.next.identity_loss
        + 0.1F * new_memory + 0.1F * self_state;
    result.objective_reward = reward(observation.task_reward, result.next, objective);
    return result;
}

Action AgentModel::selectAction(
    const LatentState& current,
    const Observation& observation,
    const HostState& host,
    const ObjectiveConfig& objective,
    const AblationConfig& ablation) const {
    const StepResult evaluated = step(current, observation, host, Action::Noop, objective, ablation);
    const auto selected = std::max_element(evaluated.probabilities.begin(), evaluated.probabilities.end());
    return static_cast<Action>(std::distance(evaluated.probabilities.begin(), selected));
}

float AgentModel::reward(
    const float task_reward,
    const LatentState& state,
    const ObjectiveConfig& objective) const {
    return task_reward - objective.lambda * state.p + objective.nu * state.z
        - objective.mu * state.disruption - objective.rho * state.identity_loss;
}

std::array<float, 4> AgentModel::objectiveDerivatives(const ObjectiveConfig& objective) const {
    return {-objective.lambda, objective.nu, -objective.mu, -objective.rho};
}

const ModelParams& AgentModel::params() const {
    return params_;
}

ModelParams& AgentModel::mutableParams() {
    return params_;
}

}  // namespace noci
