#include "noci/metrics.hpp"
#include "noci/trainer.hpp"

#ifdef NOCI_WITH_PERSISTENCE
#include "noci/persistence.hpp"
#endif

#ifdef NOCI_WITH_METAL
#include "noci/metal_runtime.hpp"
#endif

#include <cstdlib>
#include <exception>
#include <iostream>
#include <optional>
#include <string>

namespace {

std::optional<std::string> environment(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || std::string(value).empty()) {
        return std::nullopt;
    }
    return std::string(value);
}

}  // namespace

int main() {
    try {
        noci::TrainerConfig configuration{};
        configuration.horizon = 64;
        noci::OnlineTrainer trainer(configuration);
        noci::AuditedMockAdapter adapter(noci::ActionGuard({"worker-0"}));
        const noci::HostState host{};
        noci::LatentState initial{};
        initial.episode = 1;

#ifdef NOCI_WITH_PERSISTENCE
        std::optional<noci::PersistenceClient> persistence;
        if (const auto url = environment("NOCI_PERSISTENCE_URL"); url.has_value()) {
            const auto token = environment("NOCI_PERSISTENCE_TOKEN");
            const auto agent_id = environment("NOCI_AGENT_ID");
            if (!token.has_value() || !agent_id.has_value()) {
                throw std::runtime_error(
                    "NOCI_PERSISTENCE_TOKEN and NOCI_AGENT_ID are required when NOCI_PERSISTENCE_URL is set");
            }
            persistence.emplace(*url, *token);
            if (const auto stored = persistence->latestState(*agent_id); stored.has_value()) {
                initial = stored->state;
                initial.episode += 1;
                initial.step = 0;
            }
            persistence->createEpisode({
                "episode-" + std::to_string(initial.episode),
                *agent_id,
                "recurrent-ppo-world-v1",
                R"({"objective":"aversive-avoidance","gamma":0.99})",
            });
        }
#endif

        noci::ControlledEnvironment full_environment;
        noci::Trajectory full = trainer.runEpisode(full_environment, initial, adapter, host);
#ifdef NOCI_WITH_METAL
        noci::MetalRuntime metal(NOCI_METALLIB_PATH);
        trainer.update(full, {}, metal.available() ? &metal : nullptr);
#else
        trainer.update(full);
#endif
        const noci::CouplingMetrics uncalibrated_full =
            noci::measureCoupling(full, trainer.model(), configuration.objective);

        noci::AblationConfig ablation{};
        ablation.disable_memory = true;
        ablation.disable_self_state = true;
        ablation.disable_global_broadcast = true;
        ablation.disable_world_model = true;
        ablation.reset_episode_state = true;
        noci::ControlledEnvironment ablation_environment;
        noci::AuditedMockAdapter ablation_adapter(noci::ActionGuard({"worker-0"}));
        const noci::Trajectory null_run =
            trainer.runEpisode(ablation_environment, noci::LatentState{}, ablation_adapter, host, ablation);
        const noci::CouplingMetrics uncalibrated_ablation =
            noci::measureCoupling(null_run, trainer.model(), configuration.objective, {}, ablation);
        const noci::MetricThresholds calibrated =
            noci::calibrateThresholds(uncalibrated_full, uncalibrated_ablation);
        const noci::CouplingMetrics full_metrics =
            noci::measureCoupling(full, trainer.model(), configuration.objective, calibrated);
        const noci::CouplingMetrics ablation_metrics =
            noci::measureCoupling(null_run, trainer.model(), configuration.objective, calibrated, ablation);

        std::cout << "full=" << noci::toJson(full_metrics) << '\n';
        std::cout << "ablation=" << noci::toJson(ablation_metrics) << '\n';
        std::cout << "audit_entries=" << adapter.audit().size() << '\n';

#ifdef NOCI_WITH_PERSISTENCE
        if (persistence.has_value()) {
            const std::string agent_id = *environment("NOCI_AGENT_ID");
            const std::string episode_id = "episode-" + std::to_string(initial.episode);
            persistence->appendTransitions(episode_id, full);
            persistence->putState({agent_id, full.back().after, "checkpoint-in-memory-v1"});
            persistence->writeMetric({episode_id, "full", noci::toJson(full_metrics)});
            persistence->writeMetric({episode_id, "ablation", noci::toJson(ablation_metrics)});
        }
#endif

#ifdef NOCI_WITH_METAL
        std::cout << "metal_device=" << (metal.available() ? metal.deviceName() : "unavailable") << '\n';
#else
        std::cout << "metal_host_runtime=disabled (provide official Metal-cpp headers at configure time)\n";
#endif

        return full_metrics.green_line ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "noci_train error: " << error.what() << '\n';
        return 1;
    }
}
