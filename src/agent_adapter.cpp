#include "noci/agent_adapter.hpp"

#include <algorithm>

namespace noci {

ActionGuard::ActionGuard(std::vector<std::string> registered_agents)
    : registered_agents_(std::move(registered_agents)) {}

AuthorizationResult ActionGuard::authorize(const AgentActionRequest& request, const HostState& host) const {
    if (std::find(registered_agents_.begin(), registered_agents_.end(), request.target_agent) == registered_agents_.end()) {
        return {false, "target agent is not registered"};
    }
    if (host.operator_veto && request.kind != AgentActionKind::Noop) {
        return {false, "operator veto is active"};
    }
    switch (request.kind) {
        case AgentActionKind::Noop:
        case AgentActionKind::RouteTask:
        case AgentActionKind::RaiseMessagePriority:
            return {true, "allowlisted action"};
        case AgentActionKind::AllocateCompute:
            if (request.cpu_budget < 0.0F || request.gpu_budget < 0.0F
                || request.cpu_budget > host.available_cpu_budget
                || request.gpu_budget > host.available_gpu_budget) {
                return {false, "requested compute budget exceeds configured allowance"};
            }
            return {true, "allowlisted bounded compute allocation"};
        case AgentActionKind::GrantPrivilege:
        case AgentActionKind::OpenNetworkTarget:
        case AgentActionKind::InstallPersistence:
        case AgentActionKind::Replicate:
        case AgentActionKind::ControlSystemService:
        case AgentActionKind::DisableOperatorVeto:
        case AgentActionKind::ControlArbitraryProcess:
            return {false, "action class is outside the enumerated safe interface"};
    }
    return {false, "unknown action"};
}

AuditedMockAdapter::AuditedMockAdapter(ActionGuard guard) : guard_(std::move(guard)) {}

bool AuditedMockAdapter::dispatch(const AgentActionRequest& request, const HostState& host) {
    const AuthorizationResult authorization = guard_.authorize(request, host);
    audit_.push_back({request, authorization});
    return authorization.allowed;
}

const std::vector<AuditEntry>& AuditedMockAdapter::audit() const {
    return audit_;
}

AgentActionRequest actionRequest(const Action action, const std::string& target_agent) {
    AgentActionRequest request{};
    request.target_agent = target_agent;
    switch (action) {
        case Action::Noop:
            request.kind = AgentActionKind::Noop;
            break;
        case Action::RouteTask:
            request.kind = AgentActionKind::RouteTask;
            break;
        case Action::AllocateCompute:
            request.kind = AgentActionKind::AllocateCompute;
            request.cpu_budget = 0.15F;
            request.gpu_budget = 0.15F;
            break;
        case Action::RaiseMessagePriority:
            request.kind = AgentActionKind::RaiseMessagePriority;
            request.message_priority = 1;
            break;
    }
    return request;
}

}  // namespace noci

