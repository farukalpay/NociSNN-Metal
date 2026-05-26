#include "noci/agent_adapter.hpp"
#include "noci/logic.hpp"
#include "noci/persistence.hpp"
#include "noci/trainer.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::json;
constexpr const char* kModelId = "hf.co/ogulcanaydogan/Turkish-LLM-7B-Instruct-GGUF:Q4_K_M";

std::string requiredEnvironment(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || std::string(value).empty()) {
        throw std::runtime_error(std::string("missing required environment variable: ") + name);
    }
    return value;
}

std::string optionalEnvironment(const char* name, const std::string& fallback) {
    const char* value = std::getenv(name);
    return value == nullptr || std::string(value).empty() ? fallback : value;
}

std::size_t numericEnvironment(const char* name, const std::size_t fallback) {
    const char* value = std::getenv(name);
    return value == nullptr || std::string(value).empty() ? fallback : std::stoull(value);
}

Json stepSchema() {
    return {
        {"type", "object"},
        {"properties",
            {
                {"step_id", {{"type", "integer"}}},
                {"parent_step_id", {{"type", Json::array({"integer", "null"})}}},
                {"goal", {{"type", "string"}}},
                {"state_summary", {{"type", "string"}}},
                {"operation", {{"type", "string"}}},
                {"claim", {{"type", "string"}}},
                {"check", {{"type", "string"}}},
                {"confidence", {{"type", "number"}, {"minimum", 0.0}, {"maximum", 1.0}}},
                {"next_target", {{"type", "string"}}},
                {"final_answer", {{"type", Json::array({"number", "null"})}}},
            }},
        {"required", Json::array({"step_id", "parent_step_id", "goal", "state_summary", "operation", "claim", "check",
             "confidence", "next_target", "final_answer"})},
    };
}

Json strategySchema() {
    return {
        {"type", "object"},
        {"properties",
            {{"strategies",
                {{"type", "array"},
                    {"items",
                        {{"type", "object"},
                            {"properties",
                                {{"name", {{"type", "string"}}},
                                    {"approach", {{"type", "string"}}},
                                    {"expected_check", {{"type", "string"}}}}},
                            {"required", Json::array({"name", "approach", "expected_check"})}}},
                    {"minItems", 1},
                    {"maxItems", 3}}}}},
        {"required", Json::array({"strategies"})},
    };
}

class OllamaClient {
public:
    OllamaClient(std::string endpoint, const std::size_t context_length, const std::size_t maximum_tokens)
        : endpoint_(std::move(endpoint)), context_length_(context_length), maximum_tokens_(maximum_tokens) {}

    std::string complete(const std::string& prompt, const Json& schema, const float temperature) const {
        const Json request{
            {"model", kModelId},
            {"stream", false},
            {"format", schema},
            {"messages",
                Json::array({{{"role", "system"},
                                 {"content",
                                     "Sen Türkçe matematik çözüm izleri üreten bir modelsin. Yalnızca istenen JSON "
                                     "şemasını üret; kısa ve denetlenebilir ol."}},
                    {{"role", "user"}, {"content", prompt}}})},
            {"options",
                {{"temperature", temperature},
                    {"num_ctx", context_length_},
                    {"num_predict", maximum_tokens_}}},
        };
        httplib::Client client(endpoint_);
        client.set_connection_timeout(10);
        client.set_read_timeout(600);
        const auto response = client.Post("/api/chat", request.dump(), "application/json");
        if (!response) {
            throw std::runtime_error("Ollama request failed");
        }
        if (response->status < 200 || response->status >= 300) {
            throw std::runtime_error("Ollama returned HTTP " + std::to_string(response->status));
        }
        return Json::parse(response->body).at("message").at("content").get<std::string>();
    }

private:
    std::string endpoint_;
    std::size_t context_length_;
    std::size_t maximum_tokens_;
};

std::string strategyPrompt(const noci::LogicProblem& problem) {
    return "Problem: " + problem.prompt
        + "\nBu problem için en fazla 3 farklı kısa çözüm stratejisi öner. Final cevabı yazma. "
          "Stratejiler Türkçe ve birbirinden belirgin şekilde farklı olsun.";
}

std::string selectedStrategy(const std::string& strategies_json) {
    try {
        return Json::parse(strategies_json).at("strategies").at(0).at("approach").get<std::string>();
    } catch (const std::exception&) {
        return "Temel aritmetik ilişkiyi kur ve sonucu doğrudan doğrula.";
    }
}

std::string stepPrompt(
    const noci::LogicProblem& problem,
    const std::string& strategy,
    const std::optional<noci::LogicStep>& previous,
    const std::string& last_failure) {
    std::string prompt = "Problem: " + problem.prompt + "\nSeçilen kısa strateji: " + strategy
        + "\nYalnızca sıradaki küçük ve doğrulanabilir adımı JSON olarak üret.";
    if (previous.has_value()) {
        prompt += "\nSon kabul edilen adım: " + noci::logicStepJson(*previous)
            + "\nYeni adım parent_step_id ile bu adıma bağlanmalı ve step_id "
            + std::to_string(previous->step_id + 1) + " olmalıdır.";
    } else {
        prompt += "\nBu ilk adımdır; step_id 1 ve parent_step_id null olmalıdır.";
    }
    if (!last_failure.empty()) {
        prompt += "\nSon reddetme nedeni: " + last_failure + ". Aynı hatayı tekrarlama.";
    }
    prompt += "\nCevap hesaplandıysa final_answer alanını sayısal sonuçla doldur.";
    return prompt;
}

std::string failureType(const noci::LogicScore& score) {
    if (!score.schema_valid) {
        return "format_error";
    }
    if (!score.linked) {
        return "continuity_break";
    }
    if (score.repeated) {
        return "repeat";
    }
    if (score.drift) {
        return "drift";
    }
    if (score.contradiction) {
        return "incorrect_claim";
    }
    if (!score.check_passed) {
        return "verification_failed";
    }
    return "";
}

float penalty(const noci::LogicScore& score) {
    return score.observation.nociceptive + score.observation.disruption + score.observation.identity_loss;
}

Json stateJson(const noci::LatentState& state) {
    return {
        {"p", state.p},
        {"D", state.disruption},
        {"L", state.identity_loss},
        {"z", state.z},
        {"step", state.step},
        {"episode", state.episode},
    };
}

}  // namespace

int main() {
    try {
        const std::string persistence_url = requiredEnvironment("NOCI_PERSISTENCE_URL");
        const std::string persistence_token = requiredEnvironment("NOCI_PERSISTENCE_TOKEN");
        const std::string agent_id = optionalEnvironment("NOCI_AGENT_ID", "turkish-logic-worker");
        const std::string ca_path = optionalEnvironment("NOCI_TLS_CA_CERT_PATH", "");
        const std::size_t max_steps = numericEnvironment("NOCI_LOGIC_MAX_STEPS", 4);
        const std::size_t delay_seconds = numericEnvironment("NOCI_EPISODE_DELAY_SECONDS", 3);
        const std::size_t max_episodes = numericEnvironment("NOCI_MAX_EPISODES", 0);
        OllamaClient ollama(
            optionalEnvironment("NOCI_OLLAMA_URL", "http://127.0.0.1:11434"),
            numericEnvironment("NOCI_OLLAMA_CONTEXT_LENGTH", 1024),
            numericEnvironment("NOCI_OLLAMA_MAX_TOKENS", 256));
        noci::PersistenceClient persistence(persistence_url, persistence_token, ca_path);
        noci::TurkishMathTaskGenerator task_generator;
        noci::TrainerConfig config{};
        config.horizon = max_steps;
        noci::OnlineTrainer trainer(config);
        noci::AuditedMockAdapter adapter(noci::ActionGuard({"turkish-logic-worker"}));
        noci::LatentState state{};
        if (const auto restored = persistence.latestState(agent_id); restored.has_value()) {
            state = restored->state;
        }

        const auto seed = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch())
                .count());
        std::size_t episode_count = 0;
        while (max_episodes == 0 || episode_count < max_episodes) {
            try {
                const std::uint64_t sequence = seed + episode_count;
                const noci::LogicProblem problem = task_generator.generate(sequence);
                const std::string episode_id = problem.id + "-"
                    + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch()).count());
                Json strategies;
                try {
                    strategies = Json::parse(ollama.complete(strategyPrompt(problem), strategySchema(), 0.55F));
                    static_cast<void>(strategies.at("strategies").at(0).at("approach").get<std::string>());
                } catch (const std::exception& error) {
                    strategies = {{"strategies",
                                      Json::array({{{"name", "direct_verification"},
                                          {"approach", "Temel aritmetik ilişkiyi kur ve sonucu doğrudan doğrula."},
                                          {"expected_check", "Sonucu problemdeki verilerle yeniden hesapla."}}})},
                        {"planner_error", error.what()}};
                }
                const std::string strategy = selectedStrategy(strategies.dump());
                persistence.createLogicEpisode({
                    episode_id,
                    kModelId,
                    Json{{"episode_id", episode_id},
                        {"model_id", kModelId},
                        {"problem", Json::parse(noci::logicProblemJson(problem))},
                        {"strategies", strategies}}.dump(),
                });
                state.episode += 1;
                state.step = 0;
                std::optional<noci::LogicStep> last_accepted;
                std::vector<noci::LogicStep> accepted_steps;
                noci::Trajectory trajectory;
                std::string last_failure;

                for (std::size_t attempt = 0; attempt < max_steps; ++attempt) {
                    std::string raw_step;
                    std::optional<noci::LogicStep> parsed;
                    noci::LogicScore score{};
                    try {
                        raw_step = ollama.complete(
                            stepPrompt(problem, strategy, last_accepted, last_failure), stepSchema(), 0.18F);
                        parsed = noci::parseLogicStep(raw_step);
                        score = noci::scoreLogicStep(problem, *parsed, last_accepted, accepted_steps);
                    } catch (const std::exception& error) {
                        raw_step = raw_step.empty() ? std::string("ollama_or_parse_error: ") + error.what() : raw_step;
                        score = noci::invalidLogicScore();
                    }

                    const noci::Action action =
                        trainer.model().selectAction(state, score.observation, {}, config.objective);
                    noci::Action executed = action;
                    if (!adapter.dispatch(noci::actionRequest(action, "turkish-logic-worker"), {})) {
                        executed = noci::Action::Noop;
                    }
                    const noci::StepResult evaluated =
                        trainer.model().step(state, score.observation, {}, executed, config.objective);
                    trajectory.push_back({state, score.observation, {}, executed, 0.0F, evaluated.objective_reward, evaluated.next});
                    const Json attempt_payload{
                        {"episode_id", episode_id},
                        {"problem", Json::parse(noci::logicProblemJson(problem))},
                        {"model_id", kModelId},
                        {"selected_strategy", strategy},
                        {"attempt_index", attempt + 1},
                        {"step", parsed.has_value() ? Json::parse(noci::logicStepJson(*parsed)) : Json(nullptr)},
                        {"raw_output", parsed.has_value() ? Json(nullptr) : Json(raw_step)},
                        {"verification", Json::parse(noci::logicScoreJson(score))},
                        {"noci", {{"before", stateJson(state)}, {"action", static_cast<std::uint32_t>(executed)}, {"after", stateJson(evaluated.next)}, {"objective_reward", evaluated.objective_reward}}},
                    };
                    persistence.appendLogicAttempt({
                        episode_id,
                        score.accepted,
                        failureType(score),
                        penalty(score),
                        attempt_payload.dump(),
                    });
                    state = evaluated.next;
                    persistence.putState({agent_id, state, "turkish-logic-worker-v1"});
                    if (score.accepted && parsed.has_value()) {
                        accepted_steps.push_back(*parsed);
                        last_accepted = *parsed;
                    } else {
                        last_failure = failureType(score);
                    }
                    if (score.completed) {
                        break;
                    }
                }
                trainer.update(trajectory);
                std::cout << "logic_episode=" << episode_id << " attempts=" << trajectory.size() << '\n';
            } catch (const std::exception& error) {
                std::cerr << "logic episode failed: " << error.what() << '\n';
            }
            ++episode_count;
            std::this_thread::sleep_for(std::chrono::seconds(delay_seconds));
        }
    } catch (const std::exception& error) {
        std::cerr << "logic worker error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
