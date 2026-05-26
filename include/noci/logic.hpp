#pragma once

#include "noci/types.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace noci {

struct LogicProblem {
    std::string id;
    std::string problem_type;
    std::string prompt;
    double expected_answer = 0.0;
};

struct LogicStep {
    std::uint64_t step_id = 0;
    std::optional<std::uint64_t> parent_step_id;
    std::string goal;
    std::string state_summary;
    std::string operation;
    std::string claim;
    std::string check;
    float confidence = 0.0F;
    std::string next_target;
    std::optional<double> final_answer;
};

struct LogicScore {
    Observation observation{};
    bool schema_valid = true;
    bool linked = false;
    bool repeated = false;
    bool drift = false;
    bool contradiction = false;
    bool check_passed = false;
    bool final_correct = false;
    bool accepted = false;
    bool completed = false;
};

class TurkishMathTaskGenerator {
public:
    [[nodiscard]] LogicProblem generate(std::uint64_t sequence) const;
};

[[nodiscard]] LogicStep parseLogicStep(const std::string& payload_json);
[[nodiscard]] std::string logicStepJson(const LogicStep& step);
[[nodiscard]] std::string logicProblemJson(const LogicProblem& problem);
[[nodiscard]] std::string logicScoreJson(const LogicScore& score);
[[nodiscard]] LogicScore invalidLogicScore();
[[nodiscard]] LogicScore scoreLogicStep(
    const LogicProblem& problem,
    const LogicStep& step,
    const std::optional<LogicStep>& last_accepted,
    const std::vector<LogicStep>& accepted_steps);

}  // namespace noci
