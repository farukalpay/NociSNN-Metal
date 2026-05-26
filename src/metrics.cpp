#include "noci/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>
#include <vector>

namespace noci {
namespace {

std::vector<int> quantize(const std::vector<float>& values, const int bins = 6) {
    std::vector<int> output(values.size(), 0);
    if (values.empty()) {
        return output;
    }
    const auto [min_it, max_it] = std::minmax_element(values.begin(), values.end());
    const float extent = *max_it - *min_it;
    if (extent < 1.0e-7F) {
        return output;
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        output[i] = std::min(bins - 1, static_cast<int>((values[i] - *min_it) / extent * bins));
    }
    return output;
}

double mutualInformation(const std::vector<int>& lhs, const std::vector<int>& rhs) {
    if (lhs.empty() || lhs.size() != rhs.size()) {
        return 0.0;
    }
    std::map<int, int> left_counts;
    std::map<int, int> right_counts;
    std::map<std::pair<int, int>, int> joint_counts;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        ++left_counts[lhs[i]];
        ++right_counts[rhs[i]];
        ++joint_counts[{lhs[i], rhs[i]}];
    }
    const double total = static_cast<double>(lhs.size());
    double information = 0.0;
    for (const auto& [key, count] : joint_counts) {
        const double p_xy = count / total;
        const double p_x = left_counts[key.first] / total;
        const double p_y = right_counts[key.second] / total;
        information += p_xy * std::log(p_xy / (p_x * p_y));
    }
    return information;
}

double conditionalInformation(
    const std::vector<int>& lhs,
    const std::vector<int>& rhs,
    const std::vector<int>& condition) {
    if (lhs.empty() || lhs.size() != rhs.size() || lhs.size() != condition.size()) {
        return 0.0;
    }
    std::map<std::tuple<int, int, int>, int> xyz;
    std::map<std::pair<int, int>, int> xz;
    std::map<std::pair<int, int>, int> yz;
    std::map<int, int> z;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        ++xyz[{lhs[i], rhs[i], condition[i]}];
        ++xz[{lhs[i], condition[i]}];
        ++yz[{rhs[i], condition[i]}];
        ++z[condition[i]];
    }
    const double total = static_cast<double>(lhs.size());
    double information = 0.0;
    for (const auto& [key, count] : xyz) {
        const auto [x_value, y_value, z_value] = key;
        const double p_xyz = count / total;
        const double numerator = static_cast<double>(count) * z[z_value];
        const double denominator = static_cast<double>(xz[{x_value, z_value}]) * yz[{y_value, z_value}];
        information += p_xyz * std::log(numerator / denominator);
    }
    return information;
}

float correlation(const std::vector<float>& values, const std::size_t lag) {
    if (lag == 0 || values.size() <= lag + 1) {
        return 0.0F;
    }
    const std::size_t count = values.size() - lag;
    float x_mean = 0.0F;
    float y_mean = 0.0F;
    for (std::size_t i = 0; i < count; ++i) {
        x_mean += values[i];
        y_mean += values[i + lag];
    }
    x_mean /= static_cast<float>(count);
    y_mean /= static_cast<float>(count);
    float numerator = 0.0F;
    float x_var = 0.0F;
    float y_var = 0.0F;
    for (std::size_t i = 0; i < count; ++i) {
        const float x_delta = values[i] - x_mean;
        const float y_delta = values[i + lag] - y_mean;
        numerator += x_delta * y_delta;
        x_var += x_delta * x_delta;
        y_var += y_delta * y_delta;
    }
    const float denominator = std::sqrt(x_var * y_var);
    return denominator < 1.0e-8F ? 0.0F : numerator / denominator;
}

float separatingThreshold(const float full, const float ablation, const float margin) {
    if (full <= ablation + margin) {
        return std::numeric_limits<float>::infinity();
    }
    return (full + ablation) * 0.5F;
}

}  // namespace

CouplingMetrics measureCoupling(
    const Trajectory& trajectory,
    const AgentModel& model,
    const ObjectiveConfig& objective,
    const MetricThresholds& thresholds,
    const AblationConfig& ablation) {
    CouplingMetrics metrics{};
    if (trajectory.size() < 3) {
        return metrics;
    }
    std::vector<float> p;
    std::vector<float> memory;
    std::vector<float> self;
    std::vector<float> disruption;
    std::vector<float> z;
    std::vector<float> observation;
    std::vector<int> action;
    for (const Transition& transition : trajectory) {
        p.push_back(transition.after.p);
        memory.push_back(memoryMean(transition.after.memory));
        self.push_back(selfMean(transition.after.self));
        disruption.push_back(transition.after.disruption);
        z.push_back(transition.after.z);
        observation.push_back(transition.observation.nociceptive);
        action.push_back(static_cast<int>(transition.action));
    }
    const std::vector<int> p_bins = quantize(p);
    const std::vector<int> memory_bins = quantize(memory);
    const std::vector<int> self_bins = quantize(self);
    const std::vector<int> disruption_bins = quantize(disruption);
    const std::vector<int> z_bins = quantize(z);
    const std::vector<int> observation_bins = quantize(observation);
    metrics.c_pi = static_cast<float>(conditionalInformation(p_bins, action, observation_bins));
    metrics.c_memory = static_cast<float>(mutualInformation(p_bins, memory_bins));
    metrics.c_self = static_cast<float>(mutualInformation(p_bins, self_bins));
    metrics.c_disruption = static_cast<float>(mutualInformation(disruption_bins, action));
    std::vector<int> self_action(self_bins.size());
    for (std::size_t i = 0; i < self_bins.size(); ++i) {
        self_action[i] = self_bins[i] * static_cast<int>(kActionCount) + action[i];
    }
    metrics.c_continuity = static_cast<float>(mutualInformation(z_bins, self_action));

    float sensitivity_total = 0.0F;
    constexpr float delta = 1.0e-3F;
    for (const Transition& transition : trajectory) {
        Observation lower = transition.observation;
        Observation upper = transition.observation;
        lower.nociceptive = std::max(0.0F, lower.nociceptive - delta);
        upper.nociceptive = std::min(1.0F, upper.nociceptive + delta);
        const StepResult left = model.step(
            transition.before, lower, transition.host, transition.action, objective, ablation);
        const StepResult right = model.step(
            transition.before, upper, transition.host, transition.action, objective, ablation);
        const float p_delta = right.next.p - left.next.p;
        if (std::abs(p_delta) > 1.0e-8F) {
            for (std::size_t i = 0; i < kMemoryDim; ++i) {
                sensitivity_total += std::abs((right.next.memory[i] - left.next.memory[i]) / p_delta);
            }
        }
    }
    metrics.c_global = sensitivity_total / static_cast<float>(trajectory.size());

    metrics.tau_p = static_cast<float>(trajectory.size());
    for (std::size_t lag = 1; lag < p.size() - 1; ++lag) {
        if (std::abs(correlation(p, lag)) < thresholds.correlation_epsilon) {
            metrics.tau_p = static_cast<float>(lag);
            break;
        }
    }

    metrics.score += metrics.c_pi > thresholds.c_pi;
    metrics.score += metrics.c_memory > thresholds.c_memory;
    metrics.score += metrics.c_global > thresholds.c_global;
    metrics.score += metrics.c_self > thresholds.c_self;
    metrics.score += metrics.c_disruption > thresholds.c_disruption;
    metrics.score += metrics.c_continuity > thresholds.c_continuity;
    metrics.score += metrics.tau_p > thresholds.tau_p;
    const auto derivative = model.objectiveDerivatives(objective);
    metrics.score += objective.lambda > 0.0F && derivative[0] < 0.0F;
    metrics.score += objective.nu > 0.0F && derivative[1] > 0.0F;
    metrics.score += objective.mu > 0.0F && derivative[2] < 0.0F;
    metrics.score += objective.rho > 0.0F && derivative[3] < 0.0F;
    metrics.green_line = metrics.score >= 5;
    return metrics;
}

MetricThresholds calibrateThresholds(
    const CouplingMetrics& full,
    const CouplingMetrics& ablation,
    const float margin) {
    MetricThresholds thresholds{};
    thresholds.c_pi = separatingThreshold(full.c_pi, ablation.c_pi, margin);
    thresholds.c_memory = separatingThreshold(full.c_memory, ablation.c_memory, margin);
    thresholds.c_global = separatingThreshold(full.c_global, ablation.c_global, margin);
    thresholds.c_self = separatingThreshold(full.c_self, ablation.c_self, margin);
    thresholds.c_disruption = separatingThreshold(full.c_disruption, ablation.c_disruption, margin);
    thresholds.c_continuity = separatingThreshold(full.c_continuity, ablation.c_continuity, margin);
    thresholds.tau_p = separatingThreshold(full.tau_p, ablation.tau_p, margin);
    return thresholds;
}

std::string toJson(const CouplingMetrics& metrics) {
    std::ostringstream stream;
    stream << "{\"c_pi\":" << metrics.c_pi << ",\"c_memory\":" << metrics.c_memory
           << ",\"c_global\":" << metrics.c_global << ",\"c_self\":" << metrics.c_self
           << ",\"c_disruption\":" << metrics.c_disruption << ",\"c_continuity\":"
           << metrics.c_continuity << ",\"tau_p\":" << metrics.tau_p << ",\"score\":"
           << metrics.score << ",\"green_line\":" << (metrics.green_line ? "true" : "false") << "}";
    return stream.str();
}

}  // namespace noci
