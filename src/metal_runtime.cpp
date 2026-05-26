#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <QuartzCore/QuartzCore.hpp>

#include "noci/metal_runtime.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace noci {
namespace {

struct MetalObservation {
    float features[kObservationDim];
    float nociceptive;
    float task_reward;
    float disruption;
    float identity_loss;
    float continuity;
};

struct MetalState {
    float h[kHiddenDim];
    float memory[kMemoryDim];
    float self[kSelfDim];
    float p;
    float global;
    float z;
    float disruption;
    float identity_loss;
    float value;
    std::uint64_t episode;
    std::uint64_t step;
};

struct MetalObjective {
    float lambda;
    float nu;
    float mu;
    float rho;
    float gamma;
    float external_shaping_weight;
};

struct MetalPolicyOutput {
    float logits[kActionCount];
    float value;
    float objective_reward;
};

MetalState encode(const LatentState& state) {
    MetalState encoded{};
    std::copy(state.h.begin(), state.h.end(), encoded.h);
    std::copy(state.memory.begin(), state.memory.end(), encoded.memory);
    std::copy(state.self.begin(), state.self.end(), encoded.self);
    encoded.p = state.p;
    encoded.global = state.global;
    encoded.z = state.z;
    encoded.disruption = state.disruption;
    encoded.identity_loss = state.identity_loss;
    encoded.value = state.value;
    encoded.episode = state.episode;
    encoded.step = state.step;
    return encoded;
}

LatentState decode(const MetalState& state) {
    LatentState decoded{};
    std::copy(std::begin(state.h), std::end(state.h), decoded.h.begin());
    std::copy(std::begin(state.memory), std::end(state.memory), decoded.memory.begin());
    std::copy(std::begin(state.self), std::end(state.self), decoded.self.begin());
    decoded.p = state.p;
    decoded.global = state.global;
    decoded.z = state.z;
    decoded.disruption = state.disruption;
    decoded.identity_loss = state.identity_loss;
    decoded.value = state.value;
    decoded.episode = state.episode;
    decoded.step = state.step;
    return decoded;
}

}  // namespace

struct MetalRuntime::Impl {
    MTL::Device* device = nullptr;
    MTL::CommandQueue* queue = nullptr;
    MTL::Library* library = nullptr;
    MTL::ComputePipelineState* forward = nullptr;
    MTL::ComputePipelineState* ppo_loss = nullptr;
    MTL::ComputePipelineState* bptt_gradient = nullptr;
    MTL::ComputePipelineState* adam_update = nullptr;

    MTL::ComputePipelineState* pipeline(const char* name) {
        NS::Error* error = nullptr;
        MTL::Function* function = library->newFunction(NS::String::string(name, NS::UTF8StringEncoding));
        if (function == nullptr) {
            throw std::runtime_error(std::string("unable to load Metal function ") + name);
        }
        MTL::ComputePipelineState* result = device->newComputePipelineState(function, &error);
        function->release();
        if (result == nullptr) {
            throw std::runtime_error(std::string("unable to create Metal pipeline ") + name);
        }
        return result;
    }

    explicit Impl(const std::string& metallib_path) {
        device = MTL::CreateSystemDefaultDevice();
        if (device == nullptr) {
            return;
        }
        queue = device->newCommandQueue();
        NS::Error* error = nullptr;
        const auto* path = NS::String::string(metallib_path.c_str(), NS::UTF8StringEncoding);
        library = device->newLibrary(path, &error);
        if (library == nullptr) {
            throw std::runtime_error("unable to load metallib");
        }
        forward = pipeline("recurrent_forward");
        ppo_loss = pipeline("ppo_policy_value_loss");
        bptt_gradient = pipeline("truncated_bptt_gradient");
        adam_update = pipeline("adam_optimizer_update");
    }

    ~Impl() {
        if (adam_update != nullptr) {
            adam_update->release();
        }
        if (bptt_gradient != nullptr) {
            bptt_gradient->release();
        }
        if (ppo_loss != nullptr) {
            ppo_loss->release();
        }
        if (forward != nullptr) {
            forward->release();
        }
        if (library != nullptr) {
            library->release();
        }
        if (queue != nullptr) {
            queue->release();
        }
        if (device != nullptr) {
            device->release();
        }
    }
};

MetalRuntime::MetalRuntime(std::string metallib_path) : impl_(std::make_unique<Impl>(metallib_path)) {}

MetalRuntime::~MetalRuntime() = default;
MetalRuntime::MetalRuntime(MetalRuntime&&) noexcept = default;
MetalRuntime& MetalRuntime::operator=(MetalRuntime&&) noexcept = default;

bool MetalRuntime::available() const {
    return impl_->device != nullptr && impl_->forward != nullptr;
}

std::string MetalRuntime::deviceName() const {
    if (!available()) {
        return {};
    }
    return impl_->device->name()->utf8String();
}

std::vector<LatentState> MetalRuntime::forwardShared(
    const std::vector<LatentState>& states,
    const std::vector<Observation>& observations,
    const ObjectiveConfig& objective) {
    if (!available() || states.size() != observations.size()) {
        throw std::invalid_argument("Metal forward requires available runtime and equally sized input vectors");
    }
    const std::size_t count = states.size();
    std::vector<MetalState> encoded_states(count);
    std::vector<MetalObservation> encoded_observations(count);
    for (std::size_t i = 0; i < count; ++i) {
        encoded_states[i] = encode(states[i]);
        std::copy(observations[i].features.begin(), observations[i].features.end(), encoded_observations[i].features);
        encoded_observations[i].nociceptive = observations[i].nociceptive;
        encoded_observations[i].task_reward = observations[i].task_reward;
        encoded_observations[i].disruption = observations[i].disruption;
        encoded_observations[i].identity_loss = observations[i].identity_loss;
        encoded_observations[i].continuity = observations[i].continuity;
    }
    const MetalObjective encoded_objective{
        objective.lambda, objective.nu, objective.mu, objective.rho, objective.gamma, objective.external_shaping_weight};
    MTL::Buffer* current = impl_->device->newBuffer(
        encoded_states.data(), encoded_states.size() * sizeof(MetalState), MTL::ResourceStorageModeShared);
    MTL::Buffer* obs = impl_->device->newBuffer(
        encoded_observations.data(), encoded_observations.size() * sizeof(MetalObservation), MTL::ResourceStorageModeShared);
    MTL::Buffer* next = impl_->device->newBuffer(count * sizeof(MetalState), MTL::ResourceStorageModeShared);
    MTL::Buffer* output = impl_->device->newBuffer(count * sizeof(MetalPolicyOutput), MTL::ResourceStorageModeShared);
    MTL::Buffer* objective_buffer = impl_->device->newBuffer(
        &encoded_objective, sizeof(MetalObjective), MTL::ResourceStorageModeShared);
    MTL::CommandBuffer* command = impl_->queue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = command->computeCommandEncoder();
    encoder->setComputePipelineState(impl_->forward);
    encoder->setBuffer(current, 0, 0);
    encoder->setBuffer(obs, 0, 1);
    encoder->setBuffer(next, 0, 2);
    encoder->setBuffer(output, 0, 3);
    encoder->setBuffer(objective_buffer, 0, 4);
    const NS::UInteger width = std::min<NS::UInteger>(impl_->forward->maxTotalThreadsPerThreadgroup(), 64);
    encoder->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(width, 1, 1));
    encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    if (command->status() == MTL::CommandBufferStatusError) {
        throw std::runtime_error("Metal command buffer execution failed");
    }
    const auto* resulting_states = static_cast<const MetalState*>(next->contents());
    std::vector<LatentState> results(count);
    for (std::size_t i = 0; i < count; ++i) {
        results[i] = decode(resulting_states[i]);
    }
    current->release();
    obs->release();
    next->release();
    output->release();
    objective_buffer->release();
    return results;
}

std::vector<float> MetalRuntime::ppoLossShared(
    const std::vector<LatentState>& states,
    const std::vector<Observation>& observations,
    const std::vector<Action>& actions,
    const std::vector<float>& old_log_probabilities,
    const std::vector<float>& advantages,
    const std::vector<float>& returns,
    const ObjectiveConfig& objective,
    const float clip_ratio) {
    const std::size_t count = states.size();
    if (!available() || count == 0 || observations.size() != count || actions.size() != count
        || old_log_probabilities.size() != count || advantages.size() != count || returns.size() != count) {
        throw std::invalid_argument("Metal PPO loss inputs must have matching non-empty sizes");
    }
    std::vector<MetalState> encoded_states(count);
    std::vector<MetalObservation> encoded_observations(count);
    std::vector<std::uint32_t> encoded_actions(count);
    for (std::size_t i = 0; i < count; ++i) {
        encoded_states[i] = encode(states[i]);
        std::copy(observations[i].features.begin(), observations[i].features.end(), encoded_observations[i].features);
        encoded_observations[i].nociceptive = observations[i].nociceptive;
        encoded_observations[i].task_reward = observations[i].task_reward;
        encoded_observations[i].disruption = observations[i].disruption;
        encoded_observations[i].identity_loss = observations[i].identity_loss;
        encoded_observations[i].continuity = observations[i].continuity;
        encoded_actions[i] = static_cast<std::uint32_t>(actions[i]);
    }
    const MetalObjective encoded_objective{
        objective.lambda, objective.nu, objective.mu, objective.rho, objective.gamma, objective.external_shaping_weight};
    auto shared = [&](const void* bytes, const std::size_t length) {
        return impl_->device->newBuffer(bytes, length, MTL::ResourceStorageModeShared);
    };
    MTL::Buffer* current = shared(encoded_states.data(), count * sizeof(MetalState));
    MTL::Buffer* obs = shared(encoded_observations.data(), count * sizeof(MetalObservation));
    MTL::Buffer* next = impl_->device->newBuffer(count * sizeof(MetalState), MTL::ResourceStorageModeShared);
    MTL::Buffer* output = impl_->device->newBuffer(count * sizeof(MetalPolicyOutput), MTL::ResourceStorageModeShared);
    MTL::Buffer* objective_buffer = shared(&encoded_objective, sizeof(MetalObjective));
    MTL::Buffer* action_buffer = shared(encoded_actions.data(), count * sizeof(std::uint32_t));
    MTL::Buffer* old_probability_buffer = shared(old_log_probabilities.data(), count * sizeof(float));
    MTL::Buffer* advantage_buffer = shared(advantages.data(), count * sizeof(float));
    MTL::Buffer* return_buffer = shared(returns.data(), count * sizeof(float));
    MTL::Buffer* loss_buffer = impl_->device->newBuffer(count * sizeof(float), MTL::ResourceStorageModeShared);
    MTL::Buffer* clip_buffer = shared(&clip_ratio, sizeof(float));

    MTL::CommandBuffer* command = impl_->queue->commandBuffer();
    const NS::UInteger width = std::min<NS::UInteger>(impl_->forward->maxTotalThreadsPerThreadgroup(), 64);
    MTL::ComputeCommandEncoder* forward_encoder = command->computeCommandEncoder();
    forward_encoder->setComputePipelineState(impl_->forward);
    forward_encoder->setBuffer(current, 0, 0);
    forward_encoder->setBuffer(obs, 0, 1);
    forward_encoder->setBuffer(next, 0, 2);
    forward_encoder->setBuffer(output, 0, 3);
    forward_encoder->setBuffer(objective_buffer, 0, 4);
    forward_encoder->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(width, 1, 1));
    forward_encoder->endEncoding();
    MTL::ComputeCommandEncoder* loss_encoder = command->computeCommandEncoder();
    loss_encoder->setComputePipelineState(impl_->ppo_loss);
    loss_encoder->setBuffer(output, 0, 0);
    loss_encoder->setBuffer(action_buffer, 0, 1);
    loss_encoder->setBuffer(old_probability_buffer, 0, 2);
    loss_encoder->setBuffer(advantage_buffer, 0, 3);
    loss_encoder->setBuffer(return_buffer, 0, 4);
    loss_encoder->setBuffer(loss_buffer, 0, 5);
    loss_encoder->setBuffer(clip_buffer, 0, 6);
    loss_encoder->dispatchThreads(MTL::Size(count, 1, 1), MTL::Size(width, 1, 1));
    loss_encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    if (command->status() == MTL::CommandBufferStatusError) {
        throw std::runtime_error("Metal PPO command buffer execution failed");
    }
    const auto* result_pointer = static_cast<const float*>(loss_buffer->contents());
    std::vector<float> losses(result_pointer, result_pointer + count);
    for (MTL::Buffer* buffer : {current, obs, next, output, objective_buffer, action_buffer, old_probability_buffer,
             advantage_buffer, return_buffer, loss_buffer, clip_buffer}) {
        buffer->release();
    }
    return losses;
}

std::vector<float> MetalRuntime::truncatedBpttGradientShared(
    const std::vector<LatentState>& states,
    const std::vector<float>& advantages) {
    if (!available() || states.empty() || states.size() != advantages.size()) {
        throw std::invalid_argument("Metal BPTT gradient inputs must have matching sizes");
    }
    std::vector<MetalState> encoded(states.size());
    for (std::size_t i = 0; i < states.size(); ++i) {
        encoded[i] = encode(states[i]);
    }
    MTL::Buffer* state_buffer = impl_->device->newBuffer(
        encoded.data(), encoded.size() * sizeof(MetalState), MTL::ResourceStorageModeShared);
    MTL::Buffer* advantage_buffer = impl_->device->newBuffer(
        advantages.data(), advantages.size() * sizeof(float), MTL::ResourceStorageModeShared);
    MTL::Buffer* gradient_buffer =
        impl_->device->newBuffer(states.size() * sizeof(float), MTL::ResourceStorageModeShared);
    MTL::CommandBuffer* command = impl_->queue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = command->computeCommandEncoder();
    encoder->setComputePipelineState(impl_->bptt_gradient);
    encoder->setBuffer(state_buffer, 0, 0);
    encoder->setBuffer(advantage_buffer, 0, 1);
    encoder->setBuffer(gradient_buffer, 0, 2);
    const NS::UInteger width = std::min<NS::UInteger>(impl_->bptt_gradient->maxTotalThreadsPerThreadgroup(), 64);
    encoder->dispatchThreads(MTL::Size(states.size(), 1, 1), MTL::Size(width, 1, 1));
    encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    if (command->status() == MTL::CommandBufferStatusError) {
        throw std::runtime_error("Metal BPTT command buffer execution failed");
    }
    const auto* pointer = static_cast<const float*>(gradient_buffer->contents());
    std::vector<float> output(pointer, pointer + states.size());
    state_buffer->release();
    advantage_buffer->release();
    gradient_buffer->release();
    return output;
}

void MetalRuntime::adamUpdateShared(
    std::vector<float>& parameters,
    const std::vector<float>& gradients,
    std::vector<float>& first_moment,
    std::vector<float>& second_moment,
    const float learning_rate,
    const std::uint32_t time_step) {
    if (!available() || parameters.empty() || parameters.size() != gradients.size() || parameters.size() != first_moment.size()
        || parameters.size() != second_moment.size() || time_step == 0) {
        throw std::invalid_argument("Metal Adam inputs must have matching sizes and positive step");
    }
    auto shared = [&](const void* bytes, const std::size_t length) {
        return impl_->device->newBuffer(bytes, length, MTL::ResourceStorageModeShared);
    };
    const std::size_t bytes = parameters.size() * sizeof(float);
    MTL::Buffer* parameter_buffer = shared(parameters.data(), bytes);
    MTL::Buffer* gradient_buffer = shared(gradients.data(), bytes);
    MTL::Buffer* first_buffer = shared(first_moment.data(), bytes);
    MTL::Buffer* second_buffer = shared(second_moment.data(), bytes);
    MTL::Buffer* rate_buffer = shared(&learning_rate, sizeof(float));
    MTL::Buffer* step_buffer = shared(&time_step, sizeof(std::uint32_t));
    MTL::CommandBuffer* command = impl_->queue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = command->computeCommandEncoder();
    encoder->setComputePipelineState(impl_->adam_update);
    encoder->setBuffer(parameter_buffer, 0, 0);
    encoder->setBuffer(gradient_buffer, 0, 1);
    encoder->setBuffer(first_buffer, 0, 2);
    encoder->setBuffer(second_buffer, 0, 3);
    encoder->setBuffer(rate_buffer, 0, 4);
    encoder->setBuffer(step_buffer, 0, 5);
    const NS::UInteger width = std::min<NS::UInteger>(impl_->adam_update->maxTotalThreadsPerThreadgroup(), 64);
    encoder->dispatchThreads(MTL::Size(parameters.size(), 1, 1), MTL::Size(width, 1, 1));
    encoder->endEncoding();
    command->commit();
    command->waitUntilCompleted();
    if (command->status() == MTL::CommandBufferStatusError) {
        throw std::runtime_error("Metal Adam command buffer execution failed");
    }
    std::copy_n(static_cast<const float*>(parameter_buffer->contents()), parameters.size(), parameters.begin());
    std::copy_n(static_cast<const float*>(first_buffer->contents()), first_moment.size(), first_moment.begin());
    std::copy_n(static_cast<const float*>(second_buffer->contents()), second_moment.size(), second_moment.begin());
    for (MTL::Buffer* buffer : {parameter_buffer, gradient_buffer, first_buffer, second_buffer, rate_buffer, step_buffer}) {
        buffer->release();
    }
}

std::vector<float> MetalRuntime::truncatedBpttGradient(
    const std::vector<LatentState>& states,
    const std::vector<float>& advantages) {
    return truncatedBpttGradientShared(states, advantages);
}

void MetalRuntime::adamUpdate(
    std::vector<float>& parameters,
    const std::vector<float>& gradients,
    std::vector<float>& first_moment,
    std::vector<float>& second_moment,
    const float learning_rate,
    const std::uint32_t time_step) {
    adamUpdateShared(parameters, gradients, first_moment, second_moment, learning_rate, time_step);
}

}  // namespace noci
