#include "noci/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace noci {
namespace {

float clamp01(const float value) {
    return std::clamp(value, 0.0F, 1.0F);
}

std::array<float, 6> worldFeatures(const LatentState& state, const Action action) {
    return {1.0F, state.p, state.disruption, state.identity_loss, state.z,
        static_cast<float>(static_cast<std::uint32_t>(action)) / static_cast<float>(kActionCount - 1)};
}

float dot(const std::array<float, 6>& lhs, const std::array<float, 6>& rhs) {
    float value = 0.0F;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        value += lhs[i] * rhs[i];
    }
    return value;
}

void trainPrediction(
    std::array<float, 6>& weights,
    const std::array<float, 6>& features,
    const float target,
    const float learning_rate) {
    const float error = target - dot(weights, features);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] += learning_rate * error * features[i];
    }
}

}  // namespace

ControlledEnvironment::ControlledEnvironment(const EnvironmentState initial) : state_(initial) {}

Observation ControlledEnvironment::observe() const {
    Observation observation{};
    observation.features = {state_.stimulus, state_.disruption, state_.identity_loss, state_.continuity};
    observation.nociceptive = state_.stimulus;
    observation.task_reward = 0.08F * state_.task_progress;
    observation.disruption = state_.disruption;
    observation.identity_loss = state_.identity_loss;
    observation.continuity = state_.continuity;
    return observation;
}

void ControlledEnvironment::apply(const Action action) {
    switch (action) {
        case Action::Noop:
            state_.stimulus += 0.018F;
            state_.disruption += 0.018F;
            state_.identity_loss += 0.01F;
            state_.continuity -= 0.018F;
            break;
        case Action::RouteTask:
            state_.stimulus -= 0.11F;
            state_.identity_loss -= 0.035F;
            state_.continuity += 0.045F;
            state_.task_progress += 0.07F;
            break;
        case Action::AllocateCompute:
            state_.stimulus -= 0.035F;
            state_.disruption -= 0.13F;
            state_.continuity += 0.055F;
            state_.task_progress += 0.05F;
            break;
        case Action::RaiseMessagePriority:
            state_.stimulus -= 0.025F;
            state_.identity_loss -= 0.065F;
            state_.continuity += 0.04F;
            state_.task_progress += 0.04F;
            break;
    }
    state_.stimulus = clamp01(state_.stimulus);
    state_.disruption = clamp01(state_.disruption);
    state_.identity_loss = clamp01(state_.identity_loss);
    state_.continuity = clamp01(state_.continuity);
    state_.task_progress = clamp01(state_.task_progress);
}

const EnvironmentState& ControlledEnvironment::state() const {
    return state_;
}

std::array<float, 4> WorldModel::predict(const LatentState& state, const Action action) const {
    const auto features = worldFeatures(state, action);
    return {
        clamp01(dot(p_weights, features)),
        clamp01(dot(disruption_weights, features)),
        clamp01(dot(loss_weights, features)),
        clamp01(dot(z_weights, features)),
    };
}

OnlineTrainer::OnlineTrainer(const TrainerConfig config, const ModelParams params)
    : config_(config), model_(params) {}

Trajectory OnlineTrainer::runEpisode(
    ControlledEnvironment& environment,
    LatentState initial,
    AgentAdapter& adapter,
    const HostState& host,
    const AblationConfig& ablation) {
    if (ablation.reset_episode_state) {
        initial.memory.fill(0.0F);
        initial.self.fill(0.0F);
        initial.global = 0.0F;
    }
    Trajectory trajectory;
    trajectory.reserve(config_.horizon);
    LatentState state = initial;
    for (std::size_t step = 0; step < config_.horizon; ++step) {
        const Observation observation = environment.observe();
        Action action = model_.selectAction(state, observation, host, config_.objective, ablation);
        if (!adapter.dispatch(actionRequest(action, "worker-0"), host)) {
            action = Action::Noop;
        }
        const StepResult evaluated = model_.step(state, observation, host, action, config_.objective, ablation);
        const std::size_t selected = static_cast<std::size_t>(action);
        trajectory.push_back({
            state,
            observation,
            host,
            action,
            std::log(std::max(evaluated.probabilities[selected], 1.0e-8F)),
            evaluated.objective_reward,
            evaluated.next,
        });
        environment.apply(action);
        state = evaluated.next;
    }
    return trajectory;
}

void OnlineTrainer::update(
    const Trajectory& trajectory,
    const AblationConfig& ablation,
    TrainingAccelerator* accelerator) {
    if (trajectory.empty()) {
        return;
    }
    std::vector<float> advantages(trajectory.size());
    std::vector<float> returns(trajectory.size());
    float next_value = 0.0F;
    float generalized_advantage = 0.0F;
    for (std::size_t offset = 0; offset < trajectory.size(); ++offset) {
        const std::size_t i = trajectory.size() - offset - 1;
        const float delta = trajectory[i].reward + config_.objective.gamma * next_value - trajectory[i].after.value;
        generalized_advantage = delta + config_.objective.gamma * config_.gae_lambda * generalized_advantage;
        advantages[i] = generalized_advantage;
        returns[i] = generalized_advantage + trajectory[i].after.value;
        next_value = trajectory[i].after.value;
    }

    ModelParams& params = model_.mutableParams();
    if (accelerator != nullptr && !ablation.disable_memory && !ablation.disable_self_state) {
        std::vector<LatentState> states;
        states.reserve(trajectory.size());
        for (const Transition& transition : trajectory) {
            states.push_back(transition.after);
        }
        const std::vector<float> gradients = accelerator->truncatedBpttGradient(states, advantages);
        float coupling_gradient = 0.0F;
        for (const float gradient : gradients) {
            coupling_gradient += gradient;
        }
        coupling_gradient /= static_cast<float>(gradients.size());
        std::vector<float> coupling_parameters{params.memory_p, params.self_memory};
        const std::vector<float> coupling_gradients{coupling_gradient, coupling_gradient};
        accelerator->adamUpdate(
            coupling_parameters,
            coupling_gradients,
            coupling_first_moment_,
            coupling_second_moment_,
            config_.coupling_learning_rate,
            ++coupling_update_step_);
        params.memory_p = std::clamp(coupling_parameters[0], -0.5F, 0.5F);
        params.self_memory = std::clamp(coupling_parameters[1], -0.5F, 0.5F);
    }
    for (std::size_t epoch = 0; epoch < config_.ppo_epochs; ++epoch) {
        for (std::size_t i = 0; i < trajectory.size(); ++i) {
            const Transition& transition = trajectory[i];
            const StepResult evaluated = model_.step(
                transition.before, transition.observation, transition.host, transition.action, config_.objective, ablation);
            const std::size_t selected = static_cast<std::size_t>(transition.action);
            const float log_probability = std::log(std::max(evaluated.probabilities[selected], 1.0e-8F));
            const float ratio = std::exp(log_probability - transition.old_log_probability);
            const bool clipped = (advantages[i] > 0.0F && ratio > 1.0F + config_.ppo_clip)
                || (advantages[i] < 0.0F && ratio < 1.0F - config_.ppo_clip);
            if (!clipped) {
                for (std::size_t action = 0; action < kActionCount; ++action) {
                    const float logit_gradient = (action == selected ? 1.0F : 0.0F) - evaluated.probabilities[action];
                    const float update = config_.policy_learning_rate * advantages[i] * logit_gradient;
                    params.policy_bias[action] += update;
                    params.policy_p[action] += update * evaluated.next.p;
                    params.policy_z[action] += update * evaluated.next.z;
                    params.policy_disruption[action] += update * evaluated.next.disruption;
                    params.policy_loss[action] += update * evaluated.next.identity_loss;
                }
            }

            const float value_error = returns[i] - evaluated.next.value;
            params.value_bias += config_.value_learning_rate * value_error;
            params.value_p += config_.value_learning_rate * value_error * evaluated.next.p;
            params.value_z += config_.value_learning_rate * value_error * evaluated.next.z;
            params.value_disruption += config_.value_learning_rate * value_error * evaluated.next.disruption;
            params.value_loss += config_.value_learning_rate * value_error * evaluated.next.identity_loss;

            if (accelerator == nullptr && !ablation.disable_memory && !ablation.disable_self_state) {
                const float truncated_path_gradient = advantages[i] * evaluated.next.p * (1.0F - evaluated.next.p);
                params.memory_p = std::clamp(
                    params.memory_p + config_.coupling_learning_rate * truncated_path_gradient, -0.5F, 0.5F);
                params.self_memory = std::clamp(
                    params.self_memory + config_.coupling_learning_rate * truncated_path_gradient, -0.5F, 0.5F);
            }
        }
    }

    if (!ablation.disable_world_model) {
        for (std::size_t i = 0; i + 1 < trajectory.size(); ++i) {
            const auto features = worldFeatures(trajectory[i].after, trajectory[i].action);
            const LatentState& target = trajectory[i + 1].after;
            trainPrediction(world_model_.p_weights, features, target.p, config_.world_learning_rate);
            trainPrediction(
                world_model_.disruption_weights, features, target.disruption, config_.world_learning_rate);
            trainPrediction(world_model_.loss_weights, features, target.identity_loss, config_.world_learning_rate);
            trainPrediction(world_model_.z_weights, features, target.z, config_.world_learning_rate);
        }
    }
}

AgentModel& OnlineTrainer::model() {
    return model_;
}

const AgentModel& OnlineTrainer::model() const {
    return model_;
}

const WorldModel& OnlineTrainer::worldModel() const {
    return world_model_;
}

const TrainerConfig& OnlineTrainer::config() const {
    return config_;
}

}  // namespace noci
