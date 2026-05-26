#pragma once

#include "noci/agent_adapter.hpp"
#include "noci/model.hpp"

#include <cstddef>

namespace noci {

struct TrainerConfig {
    ObjectiveConfig objective{};
    float policy_learning_rate = 0.015F;
    float value_learning_rate = 0.02F;
    float world_learning_rate = 0.02F;
    float coupling_learning_rate = 0.002F;
    float ppo_clip = 0.2F;
    float gae_lambda = 0.95F;
    std::size_t horizon = 48;
    std::size_t ppo_epochs = 3;
};

struct EnvironmentState {
    float stimulus = 0.7F;
    float disruption = 0.45F;
    float identity_loss = 0.25F;
    float continuity = 0.35F;
    float task_progress = 0.0F;
};

class ControlledEnvironment {
public:
    explicit ControlledEnvironment(EnvironmentState initial = {});
    [[nodiscard]] Observation observe() const;
    void apply(Action action);
    [[nodiscard]] const EnvironmentState& state() const;

private:
    EnvironmentState state_;
};

struct WorldModel {
    std::array<float, 6> p_weights{0.0F, 0.6F, 0.1F, 0.0F, 0.0F, 0.0F};
    std::array<float, 6> disruption_weights{0.0F, 0.0F, 0.7F, 0.0F, 0.0F, 0.0F};
    std::array<float, 6> loss_weights{0.0F, 0.0F, 0.0F, 0.7F, 0.0F, 0.0F};
    std::array<float, 6> z_weights{0.0F, 0.0F, 0.0F, 0.0F, 0.7F, 0.0F};

    [[nodiscard]] std::array<float, 4> predict(const LatentState& state, Action action) const;
};

class TrainingAccelerator {
public:
    virtual ~TrainingAccelerator() = default;
    [[nodiscard]] virtual std::vector<float> truncatedBpttGradient(
        const std::vector<LatentState>& states,
        const std::vector<float>& advantages) = 0;
    virtual void adamUpdate(
        std::vector<float>& parameters,
        const std::vector<float>& gradients,
        std::vector<float>& first_moment,
        std::vector<float>& second_moment,
        float learning_rate,
        std::uint32_t time_step) = 0;
};

class OnlineTrainer {
public:
    explicit OnlineTrainer(TrainerConfig config = {}, ModelParams params = {});

    [[nodiscard]] Trajectory runEpisode(
        ControlledEnvironment& environment,
        LatentState initial,
        AgentAdapter& adapter,
        const HostState& host,
        const AblationConfig& ablation = {});

    void update(
        const Trajectory& trajectory,
        const AblationConfig& ablation = {},
        TrainingAccelerator* accelerator = nullptr);
    [[nodiscard]] AgentModel& model();
    [[nodiscard]] const AgentModel& model() const;
    [[nodiscard]] const WorldModel& worldModel() const;
    [[nodiscard]] const TrainerConfig& config() const;

private:
    TrainerConfig config_;
    AgentModel model_;
    WorldModel world_model_;
    std::vector<float> coupling_first_moment_{0.0F, 0.0F};
    std::vector<float> coupling_second_moment_{0.0F, 0.0F};
    std::uint32_t coupling_update_step_ = 0;
};

}  // namespace noci
