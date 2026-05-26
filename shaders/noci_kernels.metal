#include <metal_stdlib>
using namespace metal;

constant uint kHiddenDim = 8;
constant uint kMemoryDim = 8;
constant uint kSelfDim = 4;
constant uint kActionCount = 4;

struct ObservationBuffer {
    float features[4];
    float nociceptive;
    float task_reward;
    float disruption;
    float identity_loss;
    float continuity;
};

struct StateBuffer {
    float h[kHiddenDim];
    float memory[kMemoryDim];
    float self_state[kSelfDim];
    float p;
    float global_value;
    float z;
    float disruption;
    float identity_loss;
    float value;
    ulong episode;
    ulong step;
};

struct ObjectiveBuffer {
    float lambda;
    float nu;
    float mu;
    float rho;
    float gamma;
    float external_shaping_weight;
};

struct PolicyOutput {
    float logits[kActionCount];
    float value;
    float objective_reward;
};

float average_hidden(const device StateBuffer& state) {
    float sum = 0.0f;
    for (uint i = 0; i < kHiddenDim; ++i) {
        sum += state.h[i];
    }
    return sum / float(kHiddenDim);
}

float average_memory(const device StateBuffer& state) {
    float sum = 0.0f;
    for (uint i = 0; i < kMemoryDim; ++i) {
        sum += state.memory[i];
    }
    return sum / float(kMemoryDim);
}

float average_self(const device StateBuffer& state) {
    float sum = 0.0f;
    for (uint i = 0; i < kSelfDim; ++i) {
        sum += state.self_state[i];
    }
    return sum / float(kSelfDim);
}

kernel void recurrent_forward(
    const device StateBuffer* current [[buffer(0)]],
    const device ObservationBuffer* observation [[buffer(1)]],
    device StateBuffer* next [[buffer(2)]],
    device PolicyOutput* output [[buffer(3)]],
    constant ObjectiveBuffer& objective [[buffer(4)]],
    uint id [[thread_position_in_grid]]) {
    const device StateBuffer& input = current[id];
    const device ObservationBuffer& obs = observation[id];
    device StateBuffer& state = next[id];
    device PolicyOutput& policy = output[id];
    const float memory_mean = average_memory(input);
    const float self_mean = average_self(input);

    state.p = 1.0f / (1.0f + exp(-(-0.2f + 1.2f * obs.nociceptive
        + 0.25f * average_hidden(input) + 0.18f * memory_mean + 0.10f * self_mean)));
    state.z = clamp(obs.continuity, 0.0f, 1.0f);
    state.disruption = clamp(obs.disruption, 0.0f, 1.0f);
    state.identity_loss = clamp(obs.identity_loss, 0.0f, 1.0f);
    state.global_value = tanh(0.7f * state.p + 0.15f * memory_mean - 0.1f * state.disruption);
    state.episode = input.episode;
    state.step = input.step + 1;

    for (uint i = 0; i < kHiddenDim; ++i) {
        state.h[i] = tanh(0.6f * input.h[i] + 0.16f * obs.features[i % 4]
            + 0.20f * state.global_value - 0.08f * state.disruption - 0.06f * state.identity_loss);
    }
    for (uint i = 0; i < kMemoryDim; ++i) {
        state.memory[i] = tanh(0.82f * input.memory[i] + 0.12f * state.p + 0.08f * state.z
            - 0.08f * state.disruption - 0.08f * state.identity_loss - 0.02f);
    }
    float new_memory = 0.0f;
    for (uint i = 0; i < kMemoryDim; ++i) {
        new_memory += state.memory[i];
    }
    new_memory /= float(kMemoryDim);
    for (uint i = 0; i < kSelfDim; ++i) {
        state.self_state[i] = tanh(0.8f * input.self_state[i] + 0.2f * new_memory + 0.08f * state.p
            + 0.10f * state.z - 0.10f * state.disruption - 0.10f * state.identity_loss);
    }
    const float new_self = average_self(state);
    policy.logits[0] = 0.08f * new_memory + 0.08f * new_self;
    policy.logits[1] = 0.15f + 0.35f * state.p + 0.05f * state.z + 0.10f * state.disruption
        + 0.20f * state.identity_loss + 0.08f * new_memory + 0.08f * new_self;
    policy.logits[2] = 0.10f + 0.20f * state.p + 0.10f * state.z + 0.40f * state.disruption
        + 0.12f * state.identity_loss + 0.08f * new_memory + 0.08f * new_self;
    policy.logits[3] = 0.05f + 0.10f * state.p + 0.08f * state.z + 0.15f * state.disruption
        + 0.20f * state.identity_loss + 0.08f * new_memory + 0.08f * new_self;
    policy.value = -0.5f * state.p + 0.4f * state.z - 0.4f * state.disruption
        - 0.4f * state.identity_loss + 0.1f * new_memory + 0.1f * new_self;
    state.value = policy.value;
    policy.objective_reward = obs.task_reward - objective.lambda * state.p + objective.nu * state.z
        - objective.mu * state.disruption - objective.rho * state.identity_loss;
}

kernel void ppo_policy_value_loss(
    const device PolicyOutput* output [[buffer(0)]],
    const device uint* actions [[buffer(1)]],
    const device float* old_log_probabilities [[buffer(2)]],
    const device float* advantages [[buffer(3)]],
    const device float* returns [[buffer(4)]],
    device float* losses [[buffer(5)]],
    constant float& clip_ratio [[buffer(6)]],
    uint id [[thread_position_in_grid]]) {
    float maximum = output[id].logits[0];
    for (uint i = 1; i < kActionCount; ++i) {
        maximum = max(maximum, output[id].logits[i]);
    }
    float denominator = 0.0f;
    for (uint i = 0; i < kActionCount; ++i) {
        denominator += exp(output[id].logits[i] - maximum);
    }
    const float log_probability = output[id].logits[actions[id]] - maximum - log(denominator);
    const float ratio = exp(log_probability - old_log_probabilities[id]);
    const float surrogate = min(ratio * advantages[id], clamp(ratio, 1.0f - clip_ratio, 1.0f + clip_ratio) * advantages[id]);
    const float value_error = returns[id] - output[id].value;
    losses[id] = -surrogate + 0.5f * value_error * value_error;
}

kernel void world_model_loss(
    const device StateBuffer* prediction [[buffer(0)]],
    const device StateBuffer* target [[buffer(1)]],
    device float* losses [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    const float p_error = prediction[id].p - target[id].p;
    const float z_error = prediction[id].z - target[id].z;
    const float d_error = prediction[id].disruption - target[id].disruption;
    const float l_error = prediction[id].identity_loss - target[id].identity_loss;
    losses[id] = p_error * p_error + z_error * z_error + d_error * d_error + l_error * l_error;
}

kernel void memory_sensitivity(
    const device StateBuffer* lower [[buffer(0)]],
    const device StateBuffer* upper [[buffer(1)]],
    device float* sensitivity [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    const float delta = max(abs(upper[id].p - lower[id].p), 1.0e-8f);
    float total = 0.0f;
    for (uint i = 0; i < kMemoryDim; ++i) {
        total += abs((upper[id].memory[i] - lower[id].memory[i]) / delta);
    }
    sensitivity[id] = total;
}

kernel void truncated_bptt_gradient(
    const device StateBuffer* states [[buffer(0)]],
    const device float* advantages [[buffer(1)]],
    device float* coupling_gradients [[buffer(2)]],
    uint id [[thread_position_in_grid]]) {
    const float sigmoid_gradient = states[id].p * (1.0f - states[id].p);
    coupling_gradients[id] = advantages[id] * sigmoid_gradient;
}

kernel void adam_optimizer_update(
    device float* parameters [[buffer(0)]],
    const device float* gradients [[buffer(1)]],
    device float* first_moment [[buffer(2)]],
    device float* second_moment [[buffer(3)]],
    constant float& learning_rate [[buffer(4)]],
    constant uint& time_step [[buffer(5)]],
    uint id [[thread_position_in_grid]]) {
    constexpr float beta1 = 0.9f;
    constexpr float beta2 = 0.999f;
    constexpr float epsilon = 1.0e-8f;
    const float gradient = gradients[id];
    first_moment[id] = beta1 * first_moment[id] + (1.0f - beta1) * gradient;
    second_moment[id] = beta2 * second_moment[id] + (1.0f - beta2) * gradient * gradient;
    const float first_corrected = first_moment[id] / (1.0f - pow(beta1, float(time_step)));
    const float second_corrected = second_moment[id] / (1.0f - pow(beta2, float(time_step)));
    parameters[id] += learning_rate * first_corrected / (sqrt(second_corrected) + epsilon);
}
