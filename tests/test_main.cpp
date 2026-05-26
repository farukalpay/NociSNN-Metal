#include "noci/agent_adapter.hpp"
#include "noci/metrics.hpp"
#include "noci/trainer.hpp"

#ifdef NOCI_WITH_PERSISTENCE
#include "noci/persistence.hpp"
#endif
#ifdef NOCI_WITH_LOGIC
#include "noci/logic.hpp"
#endif
#ifdef NOCI_WITH_METAL
#include "noci/metal_runtime.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(const bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void objectiveSignsAreProtective() {
    const noci::AgentModel model;
    const noci::ObjectiveConfig objective;
    const auto derivative = model.objectiveDerivatives(objective);
    require(derivative[0] < 0.0F, "aversive p must reduce objective");
    require(derivative[1] > 0.0F, "continuity z must improve objective");
    require(derivative[2] < 0.0F, "disruption D must reduce objective");
    require(derivative[3] < 0.0F, "identity loss L must reduce objective");
    noci::LatentState safer{};
    safer.p = 0.1F;
    safer.z = 0.8F;
    safer.disruption = 0.1F;
    safer.identity_loss = 0.1F;
    noci::LatentState harmful = safer;
    harmful.p = 0.8F;
    harmful.disruption = 0.8F;
    harmful.identity_loss = 0.8F;
    require(model.reward(0.0F, safer, objective) > model.reward(0.0F, harmful, objective),
        "objective must favor lower aversive latent and damage");
}

void unsafeAdapterActionsAreRejected() {
    noci::AuditedMockAdapter adapter(noci::ActionGuard({"worker-0"}));
    const noci::HostState host{};
    require(adapter.dispatch({"worker-0", noci::AgentActionKind::RouteTask}, host), "route task should be allowed");
    require(!adapter.dispatch({"worker-0", noci::AgentActionKind::GrantPrivilege}, host), "privilege grant must fail");
    require(!adapter.dispatch({"worker-0", noci::AgentActionKind::InstallPersistence}, host),
        "persistence installation must fail");
    noci::HostState vetoed{};
    vetoed.operator_veto = true;
    require(!adapter.dispatch({"worker-0", noci::AgentActionKind::AllocateCompute, 0.1F, 0.1F}, vetoed),
        "operator veto must dominate allowlist");
}

void modelCarriesMemoryAndReducesHazard() {
    noci::TrainerConfig config{};
    config.horizon = 48;
    noci::OnlineTrainer trainer(config);
    noci::ControlledEnvironment environment;
    noci::AuditedMockAdapter adapter(noci::ActionGuard({"worker-0"}));
    const noci::Trajectory trajectory = trainer.runEpisode(environment, {}, adapter, {});
    require(!trajectory.empty(), "episode is empty");
    require(noci::memoryMean(trajectory.back().after.memory) != 0.0F, "memory was not written");
    require(noci::selfMean(trajectory.back().after.self) != 0.0F, "self state was not written");
    require(trajectory.back().observation.disruption < trajectory.front().observation.disruption,
        "controlled policy did not reduce disruption");
    require(trajectory.back().observation.nociceptive < trajectory.front().observation.nociceptive,
        "controlled policy did not reduce nociceptive input");
    trainer.update(trajectory);
    const auto prediction = trainer.worldModel().predict(trajectory.back().after, noci::Action::AllocateCompute);
    require(prediction[0] >= 0.0F && prediction[0] <= 1.0F, "world model predicted invalid p");
}

void ablationCanBeCompared() {
    noci::TrainerConfig config{};
    noci::OnlineTrainer trainer(config);
    noci::AuditedMockAdapter full_adapter(noci::ActionGuard({"worker-0"}));
    noci::AuditedMockAdapter null_adapter(noci::ActionGuard({"worker-0"}));
    noci::ControlledEnvironment full_environment;
    noci::ControlledEnvironment null_environment;
    const auto full = trainer.runEpisode(full_environment, {}, full_adapter, {});
    noci::AblationConfig ablation{true, true, true, true, true};
    const auto null_run = trainer.runEpisode(null_environment, {}, null_adapter, {}, ablation);
    const auto full_raw = noci::measureCoupling(full, trainer.model(), config.objective);
    const auto null_raw = noci::measureCoupling(null_run, trainer.model(), config.objective, {}, ablation);
    require(full_raw.c_memory > 0.0F, "full model memory coupling missing");
    require(null_raw.c_memory == 0.0F, "ablation memory must remain disconnected");
    const auto threshold = noci::calibrateThresholds(full_raw, null_raw);
    const auto accepted = noci::measureCoupling(full, trainer.model(), config.objective, threshold);
    require(accepted.green_line, "full model failed operational coupling acceptance");
}

void latentPersistenceCanBeMeasuredAfterStimulusRemoval() {
    noci::AgentModel model;
    noci::LatentState state{};
    state.memory.fill(0.7F);
    state.self.fill(0.5F);
    noci::Observation observation{};
    observation.nociceptive = 0.0F;
    observation.continuity = 0.4F;
    float final_p = 0.0F;
    for (std::size_t step = 0; step < 12; ++step) {
        const auto result = model.step(state, observation, {}, noci::Action::Noop, {});
        state = result.next;
        final_p = state.p;
    }
    require(final_p > 0.35F, "post-stimulus latent persistence was not measurable");
    noci::AblationConfig ablation{true, true, true, true, true};
    const auto null_result = model.step({}, observation, {}, noci::Action::Noop, {}, ablation);
    require(final_p > null_result.next.p, "persistent state does not distinguish the ablation condition");
}

#ifdef NOCI_WITH_PERSISTENCE
void sqliteStateSurvivesEpisodeBoundary() {
    require(noci::authorizeBearerHeader("Bearer correct-token", "correct-token"), "valid bearer token rejected");
    require(!noci::authorizeBearerHeader("Bearer incorrect-token", "correct-token"), "invalid bearer token accepted");
    require(!noci::authorizeBearerHeader("", "correct-token"), "missing bearer token accepted");
    const std::string path = "/tmp/nocisnn-test.db";
    std::remove(path.c_str());
    std::remove((path + "-wal").c_str());
    std::remove((path + "-shm").c_str());
    {
        noci::PersistenceStore store(path);
        store.initialize();
        store.createEpisode({"ep-1", "worker-0", "model", "{}"});
        noci::Snapshot saved{};
        saved.agent_id = "worker-0";
        saved.state.episode = 1;
        saved.state.step = 12;
        saved.state.memory[2] = 0.33F;
        saved.state.self[1] = -0.12F;
        saved.checkpoint_ref = "checkpoint-1";
        store.putState(saved);
        store.appendTransitions("ep-1", "[]");
        store.writeMetric({"ep-1", "full", R"({"score":5})"});
        store.createLogicEpisode({"logic-1", "turkish-model", R"({"problem":"test"})"});
        const std::int64_t accepted =
            store.appendLogicAttempt({"logic-1", true, "", 0.0F, R"({"accepted":true})"});
        const std::int64_t rejected =
            store.appendLogicAttempt({"logic-1", false, "repeat", 0.3F, R"({"accepted":false})"});
        require(accepted > 0 && rejected > accepted, "logic attempts were not stored");
        const auto pending = store.pendingLogicAttempts(10);
        require(pending.size() == 2, "unpublished logic attempts not returned");
        store.acknowledgeLogicAttempts({accepted}, "commit-1");
        require(store.pendingLogicAttempts(10).size() == 1, "publication acknowledgement did not advance cursor");
    }
    {
        noci::PersistenceStore reopened(path);
        reopened.initialize();
        const auto restored = reopened.latestState("worker-0");
        require(restored.has_value(), "persistent snapshot not restored");
        require(std::abs(restored->state.memory[2] - 0.33F) < 1.0e-5F, "memory state was not persisted");
        require(std::abs(restored->state.self[1] + 0.12F) < 1.0e-5F, "self state was not persisted");
    }
    std::remove(path.c_str());
    std::remove((path + "-wal").c_str());
    std::remove((path + "-shm").c_str());
}
#endif

#ifdef NOCI_WITH_LOGIC
void turkishLogicTraceVerificationMapsPenalties() {
    noci::TurkishMathTaskGenerator generator;
    const noci::LogicProblem problem = generator.generate(4);
    require(problem.problem_type == "addition", "unexpected deterministic task category");
    const std::string payload =
        R"({"step_id":1,"parent_step_id":null,"goal":"toplami bul","state_summary":"iki sayi var","operation":"12 + 22 = 34","claim":"toplam 34","check":"toplami yeniden hesapla","confidence":0.95,"next_target":"sonucu bildir","final_answer":34})";
    noci::LogicProblem exact = problem;
    exact.expected_answer = 34.0;
    const noci::LogicStep accepted = noci::parseLogicStep(payload);
    const noci::LogicScore accepted_score = noci::scoreLogicStep(exact, accepted, std::nullopt, {});
    require(accepted_score.accepted && accepted_score.completed && accepted_score.final_correct,
        "correct final Turkish logic step was rejected");
    require(accepted_score.observation.task_reward > accepted_score.observation.nociceptive,
        "verified final answer did not earn positive progress");

    noci::LogicStep repeated = accepted;
    repeated.step_id = 2;
    repeated.parent_step_id = 1;
    repeated.final_answer.reset();
    const noci::LogicScore repeated_score = noci::scoreLogicStep(exact, repeated, accepted, {accepted});
    require(!repeated_score.accepted && repeated_score.repeated, "repeated reasoning step was not penalized");

    noci::LogicStep wrong = accepted;
    wrong.final_answer = 99.0;
    const noci::LogicScore wrong_score = noci::scoreLogicStep(exact, wrong, std::nullopt, {});
    require(wrong_score.contradiction && wrong_score.observation.identity_loss > 0.0F,
        "incorrect confident final answer did not create identity-loss penalty");

    const noci::LogicScore invalid = noci::invalidLogicScore();
    require(!invalid.schema_valid && invalid.observation.disruption == 1.0F,
        "invalid JSON did not map to disruption");
}
#endif

#ifdef NOCI_WITH_METAL
void metalSharedForwardMatchesCpuReference() {
    noci::MetalRuntime metal(NOCI_METALLIB_PATH);
    require(metal.available(), "Metal runtime is not available");
    noci::LatentState state{};
    state.memory[0] = 0.1F;
    state.self[0] = -0.05F;
    noci::Observation observation{};
    observation.features = {0.4F, 0.3F, 0.2F, 0.7F};
    observation.nociceptive = 0.4F;
    observation.task_reward = 0.1F;
    observation.disruption = 0.3F;
    observation.identity_loss = 0.2F;
    observation.continuity = 0.7F;
    const noci::ObjectiveConfig objective{};
    const noci::AgentModel model;
    const auto expected = model.step(state, observation, {}, noci::Action::Noop, objective).next;
    const auto result = metal.forwardShared({state}, {observation}, objective);
    require(result.size() == 1, "Metal output size mismatch");
    require(std::abs(result[0].p - expected.p) < 1.0e-5F, "Metal p differs from CPU reference");
    require(std::abs(result[0].global - expected.global) < 1.0e-5F, "Metal global differs from CPU reference");
    require(std::abs(result[0].memory[0] - expected.memory[0]) < 1.0e-5F,
        "Metal memory differs from CPU reference");
    require(std::abs(result[0].self[0] - expected.self[0]) < 1.0e-5F, "Metal self state differs from CPU reference");

    const std::array<float, noci::kActionCount> logits =
        model.step(state, observation, {}, noci::Action::Noop, objective).logits;
    float denominator = 0.0F;
    for (const float logit : logits) {
        denominator += std::exp(logit);
    }
    const float old_log_probability = std::log(std::exp(logits[0]) / denominator);
    const float advantage = 0.5F;
    const float expected_return = expected.value + 0.2F;
    const auto losses = metal.ppoLossShared(
        {state}, {observation}, {noci::Action::Noop}, {old_log_probability}, {advantage}, {expected_return}, objective);
    require(std::abs(losses[0] - (-advantage + 0.5F * 0.2F * 0.2F)) < 1.0e-4F,
        "Metal PPO loss differs from CPU calculation");

    noci::LatentState gradient_state{};
    gradient_state.p = 0.4F;
    const auto gradients = metal.truncatedBpttGradientShared({gradient_state}, {0.5F});
    require(std::abs(gradients[0] - 0.12F) < 1.0e-5F, "Metal truncated BPTT gradient differs");

    std::vector<float> parameters{0.0F};
    std::vector<float> first_moment{0.0F};
    std::vector<float> second_moment{0.0F};
    metal.adamUpdateShared(parameters, {1.0F}, first_moment, second_moment, 0.01F, 1);
    require(std::abs(parameters[0] - 0.01F) < 1.0e-4F, "Metal Adam update differs");

    noci::TrainerConfig trainer_config{};
    trainer_config.horizon = 16;
    noci::OnlineTrainer accelerated_trainer(trainer_config);
    noci::ControlledEnvironment environment;
    noci::AuditedMockAdapter adapter(noci::ActionGuard({"worker-0"}));
    const auto trajectory = accelerated_trainer.runEpisode(environment, {}, adapter, {});
    const float initial_memory_coupling = accelerated_trainer.model().params().memory_p;
    accelerated_trainer.update(trajectory, {}, &metal);
    require(accelerated_trainer.model().params().memory_p != initial_memory_coupling,
        "Metal accelerator was not used for online coupling update");
}
#endif

}  // namespace

int main() {
    try {
        objectiveSignsAreProtective();
        unsafeAdapterActionsAreRejected();
        modelCarriesMemoryAndReducesHazard();
        ablationCanBeCompared();
        latentPersistenceCanBeMeasuredAfterStimulusRemoval();
#ifdef NOCI_WITH_PERSISTENCE
        sqliteStateSurvivesEpisodeBoundary();
#endif
#ifdef NOCI_WITH_LOGIC
        turkishLogicTraceVerificationMapsPenalties();
#endif
#ifdef NOCI_WITH_METAL
        metalSharedForwardMatchesCpuReference();
#endif
        std::cout << "all tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "test failure: " << error.what() << '\n';
        return 1;
    }
}
