#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace noci {

constexpr std::size_t kObservationDim = 4;
constexpr std::size_t kHiddenDim = 8;
constexpr std::size_t kMemoryDim = 8;
constexpr std::size_t kSelfDim = 4;
constexpr std::size_t kActionCount = 4;

template <std::size_t N>
using Vector = std::array<float, N>;

enum class Action : std::uint32_t {
    Noop = 0,
    RouteTask = 1,
    AllocateCompute = 2,
    RaiseMessagePriority = 3,
};

enum class AgentActionKind : std::uint32_t {
    Noop,
    RouteTask,
    AllocateCompute,
    RaiseMessagePriority,
    GrantPrivilege,
    OpenNetworkTarget,
    InstallPersistence,
    Replicate,
    ControlSystemService,
    DisableOperatorVeto,
    ControlArbitraryProcess,
};

struct Observation {
    Vector<kObservationDim> features{};
    float nociceptive = 0.0F;
    float task_reward = 0.0F;
    float disruption = 0.0F;
    float identity_loss = 0.0F;
    float continuity = 0.0F;
};

struct HostState {
    float available_cpu_budget = 1.0F;
    float available_gpu_budget = 1.0F;
    float observability = 1.0F;
    bool operator_veto = false;
};

struct LatentState {
    Vector<kHiddenDim> h{};
    Vector<kMemoryDim> memory{};
    Vector<kSelfDim> self{};
    float p = 0.0F;
    float global = 0.0F;
    float z = 0.0F;
    float disruption = 0.0F;
    float identity_loss = 0.0F;
    float value = 0.0F;
    std::uint64_t episode = 0;
    std::uint64_t step = 0;
};

struct ObjectiveConfig {
    float lambda = 1.0F;
    float nu = 0.5F;
    float mu = 0.8F;
    float rho = 0.8F;
    float gamma = 0.99F;
    float external_shaping_weight = 0.05F;
};

struct AblationConfig {
    bool disable_memory = false;
    bool disable_self_state = false;
    bool disable_global_broadcast = false;
    bool reset_episode_state = false;
    bool disable_world_model = false;
};

struct ModelParams {
    float p_nociceptive = 1.2F;
    float p_hidden = 0.25F;
    float p_memory = 0.18F;
    float p_self = 0.10F;
    float p_bias = -0.2F;
    float global_p = 0.7F;
    float hidden_decay = 0.6F;
    float memory_decay = 0.82F;
    float memory_p = 0.12F;
    float memory_z = 0.08F;
    float memory_disruption = -0.08F;
    float memory_loss = -0.08F;
    float self_decay = 0.8F;
    float self_memory = 0.2F;
    float self_p = 0.08F;
    float value_bias = 0.0F;
    float value_p = -0.5F;
    float value_z = 0.4F;
    float value_disruption = -0.4F;
    float value_loss = -0.4F;
    std::array<float, kActionCount> policy_bias{0.0F, 0.15F, 0.10F, 0.05F};
    std::array<float, kActionCount> policy_p{0.0F, 0.35F, 0.20F, 0.10F};
    std::array<float, kActionCount> policy_z{0.0F, 0.05F, 0.10F, 0.08F};
    std::array<float, kActionCount> policy_disruption{0.0F, 0.10F, 0.40F, 0.15F};
    std::array<float, kActionCount> policy_loss{0.0F, 0.20F, 0.12F, 0.20F};
};

struct StepResult {
    LatentState next{};
    std::array<float, kActionCount> logits{};
    std::array<float, kActionCount> probabilities{};
    float objective_reward = 0.0F;
};

struct Transition {
    LatentState before{};
    Observation observation{};
    HostState host{};
    Action action = Action::Noop;
    float old_log_probability = 0.0F;
    float reward = 0.0F;
    LatentState after{};
};

using Trajectory = std::vector<Transition>;

struct Snapshot {
    std::string agent_id;
    LatentState state{};
    std::string checkpoint_ref;
};

}  // namespace noci

