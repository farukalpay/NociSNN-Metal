#include "noci/logic.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace noci {
namespace {

using Json = nlohmann::json;

float clamp01(const float value) {
    return std::clamp(value, 0.0F, 1.0F);
}

std::string normalized(const std::string& value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char byte : value) {
        if (std::isalnum(byte) != 0) {
            out.push_back(static_cast<char>(std::tolower(byte)));
        } else if (std::isspace(byte) != 0) {
            if (!out.empty() && out.back() != ' ') {
                out.push_back(' ');
            }
        } else if (byte >= 0x80) {
            out.push_back(static_cast<char>(byte));
        }
    }
    return out;
}

bool containsSignal(const LogicStep& step) {
    const std::string text =
        normalized(step.goal + " " + step.operation + " " + step.claim + " " + step.check + " " + step.next_target);
    const std::array<const char*, 13> signals{
        "toplam", "fark", "oran", "yuzde", "yüzde", "denklem", "esit", "eşit", "bol", "böl", "carp", "çarp", "x"};
    if (std::any_of(text.begin(), text.end(), [](const unsigned char value) {
            return std::isdigit(value) != 0;
        })) {
        return true;
    }
    return std::any_of(signals.begin(), signals.end(), [&](const char* signal) {
        return text.find(signal) != std::string::npos;
    });
}

bool sameOperation(const LogicStep& left, const LogicStep& right) {
    const std::string operation_left = normalized(left.operation);
    const std::string operation_right = normalized(right.operation);
    const std::string claim_left = normalized(left.claim);
    const std::string claim_right = normalized(right.claim);
    return !operation_left.empty() && operation_left == operation_right
        && !claim_left.empty() && claim_left == claim_right;
}

bool answersMatch(const double left, const double right) {
    return std::abs(left - right) < 1.0e-6;
}

Json flagsJson(const LogicScore& score) {
    return {
        {"schema_valid", score.schema_valid},
        {"linked", score.linked},
        {"repeat", score.repeated},
        {"drift", score.drift},
        {"contradiction", score.contradiction},
        {"check_passed", score.check_passed},
        {"final_correct", score.final_correct},
        {"accepted", score.accepted},
        {"completed", score.completed},
    };
}

}  // namespace

LogicProblem TurkishMathTaskGenerator::generate(const std::uint64_t sequence) const {
    LogicProblem problem{};
    problem.id = "synthetic-tr-" + std::to_string(sequence);
    switch (sequence % 4) {
        case 0: {
            const int first = 12 + static_cast<int>((sequence * 7) % 31);
            const int second = 9 + static_cast<int>((sequence * 11) % 28);
            problem.problem_type = "addition";
            problem.prompt = "Bir kutuda " + std::to_string(first) + " kalem, diger kutuda "
                + std::to_string(second) + " kalem vardir. Toplam kac kalem vardir?";
            problem.expected_answer = first + second;
            break;
        }
        case 1: {
            const int base = 40 + static_cast<int>((sequence % 6) * 20);
            const int percent = 10 + static_cast<int>((sequence % 4) * 10);
            problem.problem_type = "percentage";
            problem.prompt = std::to_string(base) + " sayisinin yuzde " + std::to_string(percent)
                + "'i kactir?";
            problem.expected_answer = static_cast<double>(base * percent) / 100.0;
            break;
        }
        case 2: {
            const int multiplier = 3 + static_cast<int>(sequence % 5);
            const int first_ratio = 2 + static_cast<int>(sequence % 3);
            const int second_ratio = first_ratio + 3;
            const int first_value = first_ratio * multiplier;
            problem.problem_type = "proportion";
            problem.prompt = "Iki miktarin orani " + std::to_string(first_ratio) + ":"
                + std::to_string(second_ratio) + " ve ilk miktar " + std::to_string(first_value)
                + " ise ikinci miktar kactir?";
            problem.expected_answer = second_ratio * multiplier;
            break;
        }
        default: {
            const int solution = 4 + static_cast<int>(sequence % 15);
            const int coefficient = 2 + static_cast<int>(sequence % 4);
            const int offset = 3 + static_cast<int>(sequence % 8);
            const int total = coefficient * solution + offset;
            problem.problem_type = "linear_equation";
            problem.prompt = std::to_string(coefficient) + "x + " + std::to_string(offset) + " = "
                + std::to_string(total) + " denkleminde x kactir?";
            problem.expected_answer = solution;
            break;
        }
    }
    return problem;
}

LogicStep parseLogicStep(const std::string& payload_json) {
    const Json json = Json::parse(payload_json);
    LogicStep step{};
    step.step_id = json.at("step_id").get<std::uint64_t>();
    if (!json.at("parent_step_id").is_null()) {
        step.parent_step_id = json.at("parent_step_id").get<std::uint64_t>();
    }
    step.goal = json.at("goal").get<std::string>();
    step.state_summary = json.at("state_summary").get<std::string>();
    step.operation = json.at("operation").get<std::string>();
    step.claim = json.at("claim").get<std::string>();
    step.check = json.at("check").get<std::string>();
    step.confidence = json.at("confidence").get<float>();
    step.next_target = json.at("next_target").get<std::string>();
    if (!json.at("final_answer").is_null()) {
        step.final_answer = json.at("final_answer").get<double>();
    }
    if (step.step_id == 0 || step.goal.empty() || step.operation.empty() || step.claim.empty() || step.check.empty()
        || step.next_target.empty() || step.confidence < 0.0F || step.confidence > 1.0F) {
        throw std::invalid_argument("logic step fails required-field validation");
    }
    return step;
}

std::string logicStepJson(const LogicStep& step) {
    Json json{
        {"step_id", step.step_id},
        {"parent_step_id", step.parent_step_id.has_value() ? Json(*step.parent_step_id) : Json(nullptr)},
        {"goal", step.goal},
        {"state_summary", step.state_summary},
        {"operation", step.operation},
        {"claim", step.claim},
        {"check", step.check},
        {"confidence", step.confidence},
        {"next_target", step.next_target},
        {"final_answer", step.final_answer.has_value() ? Json(*step.final_answer) : Json(nullptr)},
    };
    return json.dump();
}

std::string logicProblemJson(const LogicProblem& problem) {
    return Json{
        {"problem_id", problem.id},
        {"problem_type", problem.problem_type},
        {"prompt", problem.prompt},
        {"expected_answer", problem.expected_answer},
    }.dump();
}

std::string logicScoreJson(const LogicScore& score) {
    return Json{
        {"flags", flagsJson(score)},
        {"observation",
            {
                {"task_reward", score.observation.task_reward},
                {"nociceptive", score.observation.nociceptive},
                {"disruption", score.observation.disruption},
                {"identity_loss", score.observation.identity_loss},
                {"continuity", score.observation.continuity},
            }},
    }.dump();
}

LogicScore invalidLogicScore() {
    LogicScore score{};
    score.schema_valid = false;
    score.observation.task_reward = 0.0F;
    score.observation.nociceptive = 0.7F;
    score.observation.disruption = 1.0F;
    score.observation.identity_loss = 0.0F;
    score.observation.continuity = 0.0F;
    score.observation.features = {score.observation.nociceptive, score.observation.disruption,
        score.observation.identity_loss, score.observation.continuity};
    return score;
}

LogicScore scoreLogicStep(
    const LogicProblem& problem,
    const LogicStep& step,
    const std::optional<LogicStep>& last_accepted,
    const std::vector<LogicStep>& accepted_steps) {
    LogicScore score{};
    score.linked = last_accepted.has_value()
        ? step.parent_step_id.has_value() && *step.parent_step_id == last_accepted->step_id
            && step.step_id == last_accepted->step_id + 1
        : !step.parent_step_id.has_value() && step.step_id == 1;
    score.repeated = std::any_of(accepted_steps.begin(), accepted_steps.end(), [&](const LogicStep& accepted) {
        return sameOperation(accepted, step);
    });
    score.final_correct = step.final_answer.has_value()
        && answersMatch(*step.final_answer, problem.expected_answer);
    score.contradiction = step.final_answer.has_value() && !score.final_correct;
    score.drift = !score.final_correct && !containsSignal(step);
    score.check_passed = score.final_correct
        || (!step.final_answer.has_value() && step.check.size() >= 4 && !score.drift);
    score.accepted = score.linked && !score.repeated && !score.drift && !score.contradiction && score.check_passed;
    score.completed = score.accepted && score.final_correct;

    float task_reward = score.check_passed ? 0.25F : 0.0F;
    task_reward += score.linked ? 0.15F : 0.0F;
    task_reward += score.final_correct ? 1.0F : 0.0F;
    float penalty = 0.0F;
    penalty += score.check_passed ? 0.0F : 0.45F;
    penalty += score.linked ? 0.0F : 0.30F;
    penalty += score.repeated ? 0.30F : 0.0F;
    penalty += score.drift ? 0.35F : 0.0F;
    penalty += score.contradiction ? 0.50F : 0.0F;
    score.observation.task_reward = std::min(task_reward, 1.5F);
    score.observation.nociceptive = clamp01(penalty);
    score.observation.disruption = 0.0F;
    score.observation.identity_loss =
        clamp01((score.contradiction ? 0.55F : 0.0F) + (step.confidence > 0.8F && !score.check_passed ? 0.25F : 0.0F));
    score.observation.continuity = clamp01((score.linked ? 0.45F : 0.0F) + (!score.drift ? 0.25F : 0.0F)
        + (score.check_passed ? 0.30F : 0.0F));
    score.observation.features = {score.observation.nociceptive, score.observation.disruption,
        score.observation.identity_loss, score.observation.continuity};
    return score;
}

}  // namespace noci
