#pragma once

#include "noci/types.hpp"

#include <array>

namespace noci {

class AgentModel {
public:
    explicit AgentModel(ModelParams params = {});

    [[nodiscard]] StepResult step(
        const LatentState& current,
        const Observation& observation,
        const HostState& host,
        Action action,
        const ObjectiveConfig& objective,
        const AblationConfig& ablation = {}) const;

    [[nodiscard]] Action selectAction(
        const LatentState& current,
        const Observation& observation,
        const HostState& host,
        const ObjectiveConfig& objective,
        const AblationConfig& ablation = {}) const;

    [[nodiscard]] float reward(float task_reward, const LatentState& state, const ObjectiveConfig& objective) const;
    [[nodiscard]] std::array<float, 4> objectiveDerivatives(const ObjectiveConfig& objective) const;
    [[nodiscard]] const ModelParams& params() const;
    [[nodiscard]] ModelParams& mutableParams();

private:
    ModelParams params_;
};

[[nodiscard]] float mean(const Vector<kHiddenDim>& vector);
[[nodiscard]] float memoryMean(const Vector<kMemoryDim>& vector);
[[nodiscard]] float selfMean(const Vector<kSelfDim>& vector);

}  // namespace noci
