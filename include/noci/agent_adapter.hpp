#pragma once

#include "noci/types.hpp"

#include <string>
#include <vector>

namespace noci {

struct AgentActionRequest {
    std::string target_agent;
    AgentActionKind kind = AgentActionKind::Noop;
    float cpu_budget = 0.0F;
    float gpu_budget = 0.0F;
    int message_priority = 0;
};

struct AuthorizationResult {
    bool allowed = false;
    std::string reason;
};

struct AuditEntry {
    AgentActionRequest request;
    AuthorizationResult authorization;
};

class ActionGuard {
public:
    explicit ActionGuard(std::vector<std::string> registered_agents);
    [[nodiscard]] AuthorizationResult authorize(const AgentActionRequest& request, const HostState& host) const;

private:
    std::vector<std::string> registered_agents_;
};

class AgentAdapter {
public:
    virtual ~AgentAdapter() = default;
    virtual bool dispatch(const AgentActionRequest& request, const HostState& host) = 0;
};

class AuditedMockAdapter final : public AgentAdapter {
public:
    explicit AuditedMockAdapter(ActionGuard guard);
    bool dispatch(const AgentActionRequest& request, const HostState& host) override;
    [[nodiscard]] const std::vector<AuditEntry>& audit() const;

private:
    ActionGuard guard_;
    std::vector<AuditEntry> audit_;
};

[[nodiscard]] AgentActionRequest actionRequest(Action action, const std::string& target_agent);

}  // namespace noci

