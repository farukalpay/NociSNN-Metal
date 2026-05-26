#pragma once

#include "noci/model.hpp"

#include <cstddef>
#include <string>

namespace noci {

struct MetricThresholds {
    float c_pi = 0.01F;
    float c_memory = 0.01F;
    float c_global = 0.01F;
    float c_self = 0.01F;
    float c_disruption = 0.01F;
    float c_continuity = 0.01F;
    float tau_p = 2.0F;
    float correlation_epsilon = 0.15F;
};

struct CouplingMetrics {
    float c_pi = 0.0F;
    float c_memory = 0.0F;
    float c_global = 0.0F;
    float c_self = 0.0F;
    float c_disruption = 0.0F;
    float c_continuity = 0.0F;
    float tau_p = 0.0F;
    int score = 0;
    bool green_line = false;
};

[[nodiscard]] CouplingMetrics measureCoupling(
    const Trajectory& trajectory,
    const AgentModel& model,
    const ObjectiveConfig& objective,
    const MetricThresholds& thresholds = {},
    const AblationConfig& ablation = {});

[[nodiscard]] MetricThresholds calibrateThresholds(
    const CouplingMetrics& full,
    const CouplingMetrics& ablation,
    float margin = 0.001F);

[[nodiscard]] std::string toJson(const CouplingMetrics& metrics);

}  // namespace noci
