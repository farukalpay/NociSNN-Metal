#pragma once

#include "noci/trainer.hpp"

#include <memory>
#include <string>
#include <vector>

namespace noci {

class MetalRuntime final : public TrainingAccelerator {
public:
    explicit MetalRuntime(std::string metallib_path);
    ~MetalRuntime();
    MetalRuntime(const MetalRuntime&) = delete;
    MetalRuntime& operator=(const MetalRuntime&) = delete;
    MetalRuntime(MetalRuntime&&) noexcept;
    MetalRuntime& operator=(MetalRuntime&&) noexcept;

    [[nodiscard]] bool available() const;
    [[nodiscard]] std::string deviceName() const;
    [[nodiscard]] std::vector<LatentState> forwardShared(
        const std::vector<LatentState>& states,
        const std::vector<Observation>& observations,
        const ObjectiveConfig& objective);
    [[nodiscard]] std::vector<float> ppoLossShared(
        const std::vector<LatentState>& states,
        const std::vector<Observation>& observations,
        const std::vector<Action>& actions,
        const std::vector<float>& old_log_probabilities,
        const std::vector<float>& advantages,
        const std::vector<float>& returns,
        const ObjectiveConfig& objective,
        float clip_ratio = 0.2F);
    [[nodiscard]] std::vector<float> truncatedBpttGradientShared(
        const std::vector<LatentState>& states,
        const std::vector<float>& advantages);
    void adamUpdateShared(
        std::vector<float>& parameters,
        const std::vector<float>& gradients,
        std::vector<float>& first_moment,
        std::vector<float>& second_moment,
        float learning_rate,
        std::uint32_t time_step);
    [[nodiscard]] std::vector<float> truncatedBpttGradient(
        const std::vector<LatentState>& states,
        const std::vector<float>& advantages) override;
    void adamUpdate(
        std::vector<float>& parameters,
        const std::vector<float>& gradients,
        std::vector<float>& first_moment,
        std::vector<float>& second_moment,
        float learning_rate,
        std::uint32_t time_step) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace noci
