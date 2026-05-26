#include "noci/persistence.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <array>
#include <memory>
#include <stdexcept>
#include <utility>

namespace noci {
namespace {

using Json = nlohmann::json;

struct UrlParts {
    std::string host;
    int port = 443;
};

UrlParts parseHttpsUrl(const std::string& url) {
    constexpr std::string_view prefix = "https://";
    if (!url.starts_with(prefix)) {
        throw std::invalid_argument("persistence URL must use https://");
    }
    std::string address = url.substr(prefix.size());
    const auto slash = address.find('/');
    if (slash != std::string::npos) {
        address.resize(slash);
    }
    UrlParts parts{};
    const auto colon = address.rfind(':');
    if (colon != std::string::npos) {
        parts.host = address.substr(0, colon);
        parts.port = std::stoi(address.substr(colon + 1));
    } else {
        parts.host = std::move(address);
    }
    return parts;
}

std::unique_ptr<httplib::Client> clientFor(const std::string& url, const std::string& ca_certificate_path) {
    auto client = std::make_unique<httplib::Client>(url);
    if (!ca_certificate_path.empty()) {
        client->set_ca_cert_path(ca_certificate_path);
    }
    client->enable_server_certificate_verification(true);
    client->enable_server_hostname_verification(true);
    return client;
}

httplib::Headers authorization(const std::string& token) {
    return {{"Authorization", "Bearer " + token}};
}

Json stateJson(const Snapshot& snapshot) {
    return {
        {"agent_id", snapshot.agent_id},
        {"episode", snapshot.state.episode},
        {"step", snapshot.state.step},
        {"p", snapshot.state.p},
        {"global", snapshot.state.global},
        {"z", snapshot.state.z},
        {"disruption", snapshot.state.disruption},
        {"identity_loss", snapshot.state.identity_loss},
        {"h", snapshot.state.h},
        {"memory", snapshot.state.memory},
        {"self", snapshot.state.self},
        {"checkpoint_ref", snapshot.checkpoint_ref},
    };
}

void requireSuccess(const httplib::Result& response) {
    if (!response) {
        throw std::runtime_error("persistence service request failed");
    }
    if (response->status < 200 || response->status >= 300) {
        throw std::runtime_error("persistence service returned HTTP " + std::to_string(response->status));
    }
}

}  // namespace

PersistenceClient::PersistenceClient(
    std::string base_url,
    std::string bearer_token,
    std::string ca_certificate_path)
    : base_url_(std::move(base_url)),
      bearer_token_(std::move(bearer_token)),
      ca_certificate_path_(std::move(ca_certificate_path)) {
    if (bearer_token_.empty()) {
        throw std::invalid_argument("persistence bearer token must not be empty");
    }
    static_cast<void>(parseHttpsUrl(base_url_));
}

void PersistenceClient::createEpisode(const EpisodeRecord& record) const {
    const Json body = {
        {"id", record.id},
        {"agent_id", record.agent_id},
        {"model_id", record.model_id},
        {"config", Json::parse(record.config_json)},
    };
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response = client->Post("/v1/episodes", authorization(bearer_token_), body.dump(), "application/json");
    requireSuccess(response);
}

void PersistenceClient::appendTransitions(const std::string& episode_id, const Trajectory& trajectory) const {
    Json transitions = Json::array();
    for (const Transition& transition : trajectory) {
        transitions.push_back({
            {"step", transition.after.step},
            {"action", static_cast<std::uint32_t>(transition.action)},
            {"reward", transition.reward},
            {"p", transition.after.p},
            {"z", transition.after.z},
            {"disruption", transition.after.disruption},
            {"identity_loss", transition.after.identity_loss},
        });
    }
    const Json body = {{"episode_id", episode_id}, {"transitions", transitions}};
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response = client->Post(
        "/v1/transitions:batch", authorization(bearer_token_), body.dump(), "application/json");
    requireSuccess(response);
}

void PersistenceClient::putState(const Snapshot& snapshot) const {
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response = client->Put(
        "/v1/state/" + snapshot.agent_id, authorization(bearer_token_), stateJson(snapshot).dump(), "application/json");
    requireSuccess(response);
}

std::optional<Snapshot> PersistenceClient::latestState(const std::string& agent_id) const {
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response = client->Get("/v1/state/" + agent_id + "/latest", authorization(bearer_token_));
    if (response && response->status == 404) {
        return std::nullopt;
    }
    requireSuccess(response);
    const Json json = Json::parse(response->body);
    Snapshot snapshot{};
    snapshot.agent_id = agent_id;
    snapshot.state.episode = json.at("episode").get<std::uint64_t>();
    snapshot.state.step = json.at("step").get<std::uint64_t>();
    snapshot.state.p = json.at("p").get<float>();
    snapshot.state.global = json.at("global").get<float>();
    snapshot.state.z = json.at("z").get<float>();
    snapshot.state.disruption = json.at("disruption").get<float>();
    snapshot.state.identity_loss = json.at("identity_loss").get<float>();
    snapshot.state.h = json.at("h").get<Vector<kHiddenDim>>();
    snapshot.state.memory = json.at("memory").get<Vector<kMemoryDim>>();
    snapshot.state.self = json.at("self").get<Vector<kSelfDim>>();
    snapshot.checkpoint_ref = json.at("checkpoint_ref").get<std::string>();
    return snapshot;
}

void PersistenceClient::writeMetric(const MetricRecord& record) const {
    const Json body = {
        {"episode_id", record.episode_id},
        {"regime", record.regime},
        {"payload", Json::parse(record.payload_json)},
    };
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response = client->Post("/v1/metrics", authorization(bearer_token_), body.dump(), "application/json");
    requireSuccess(response);
}

void PersistenceClient::createLogicEpisode(const LogicEpisodeRecord& record) const {
    const Json body = {
        {"id", record.id},
        {"model_id", record.model_id},
        {"payload", Json::parse(record.payload_json)},
    };
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response =
        client->Post("/v1/logic/episodes", authorization(bearer_token_), body.dump(), "application/json");
    requireSuccess(response);
}

void PersistenceClient::appendLogicAttempt(const LogicAttemptRecord& record) const {
    const Json body = {
        {"episode_id", record.episode_id},
        {"accepted", record.accepted},
        {"failure_type", record.failure_type},
        {"penalty", record.penalty},
        {"payload", Json::parse(record.payload_json)},
    };
    auto client = clientFor(base_url_, ca_certificate_path_);
    const auto response =
        client->Post("/v1/logic/attempts", authorization(bearer_token_), body.dump(), "application/json");
    requireSuccess(response);
}

}  // namespace noci
