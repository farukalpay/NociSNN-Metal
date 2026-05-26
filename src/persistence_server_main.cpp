#include "noci/persistence.hpp"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <cstdlib>
#include <algorithm>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using Json = nlohmann::json;

std::string requiredEnvironment(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || std::string(value).empty()) {
        throw std::runtime_error(std::string("missing required environment variable: ") + name);
    }
    return value;
}

bool authorized(const httplib::Request& request, httplib::Response& response, const std::string& token) {
    if (!noci::authorizeBearerHeader(request.get_header_value("Authorization"), token)) {
        response.status = 401;
        response.set_content(R"({"error":"unauthorized"})", "application/json");
        return false;
    }
    return true;
}

void respondError(httplib::Response& response, const std::exception& error) {
    response.status = 400;
    response.set_content(Json{{"error", error.what()}}.dump(), "application/json");
}

noci::Snapshot snapshotFromJson(const std::string& path_agent_id, const Json& json) {
    noci::Snapshot snapshot{};
    snapshot.agent_id = path_agent_id;
    if (json.contains("agent_id") && json.at("agent_id").get<std::string>() != path_agent_id) {
        throw std::invalid_argument("path agent id does not match request body");
    }
    snapshot.state.episode = json.at("episode").get<std::uint64_t>();
    snapshot.state.step = json.at("step").get<std::uint64_t>();
    snapshot.state.p = json.at("p").get<float>();
    snapshot.state.global = json.at("global").get<float>();
    snapshot.state.z = json.at("z").get<float>();
    snapshot.state.disruption = json.at("disruption").get<float>();
    snapshot.state.identity_loss = json.at("identity_loss").get<float>();
    snapshot.state.h = json.at("h").get<noci::Vector<noci::kHiddenDim>>();
    snapshot.state.memory = json.at("memory").get<noci::Vector<noci::kMemoryDim>>();
    snapshot.state.self = json.at("self").get<noci::Vector<noci::kSelfDim>>();
    snapshot.checkpoint_ref = json.at("checkpoint_ref").get<std::string>();
    return snapshot;
}

Json snapshotJson(const noci::Snapshot& snapshot) {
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

}  // namespace

int main() {
    try {
        const std::string database_path = requiredEnvironment("NOCI_DB_PATH");
        const std::string certificate_path = requiredEnvironment("NOCI_TLS_CERT_PATH");
        const std::string key_path = requiredEnvironment("NOCI_TLS_KEY_PATH");
        const std::string api_token = requiredEnvironment("NOCI_API_TOKEN");
        const std::string bind_address = std::getenv("NOCI_BIND_ADDRESS") == nullptr
            ? "0.0.0.0"
            : std::getenv("NOCI_BIND_ADDRESS");
        const int port = std::getenv("NOCI_BIND_PORT") == nullptr
            ? 8443
            : std::stoi(std::getenv("NOCI_BIND_PORT"));

        noci::PersistenceStore store(database_path);
        store.initialize();
        httplib::SSLServer server(certificate_path.c_str(), key_path.c_str());
        if (!server.is_valid()) {
            throw std::runtime_error("unable to initialize TLS server with configured certificate and key");
        }

        server.Post("/v1/episodes", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const Json json = Json::parse(request.body);
                store.createEpisode({
                    json.at("id").get<std::string>(),
                    json.at("agent_id").get<std::string>(),
                    json.at("model_id").get<std::string>(),
                    json.at("config").dump(),
                });
                response.status = 201;
                response.set_content(R"({"status":"created"})", "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Post("/v1/transitions:batch", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const Json json = Json::parse(request.body);
                store.appendTransitions(json.at("episode_id").get<std::string>(), json.at("transitions").dump());
                response.status = 202;
                response.set_content(R"({"status":"accepted"})", "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Put(R"(/v1/state/([^/]+))", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const std::string agent_id = request.matches[1].str();
                store.putState(snapshotFromJson(agent_id, Json::parse(request.body)));
                response.status = 204;
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Get(R"(/v1/state/([^/]+)/latest)", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            const auto snapshot = store.latestState(request.matches[1].str());
            if (!snapshot.has_value()) {
                response.status = 404;
                response.set_content(R"({"error":"not found"})", "application/json");
                return;
            }
            response.set_content(snapshotJson(*snapshot).dump(), "application/json");
        });
        server.Post("/v1/metrics", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const Json json = Json::parse(request.body);
                store.writeMetric({
                    json.at("episode_id").get<std::string>(),
                    json.at("regime").get<std::string>(),
                    json.at("payload").dump(),
                });
                response.status = 201;
                response.set_content(R"({"status":"created"})", "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Post("/v1/logic/episodes", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const Json json = Json::parse(request.body);
                store.createLogicEpisode({
                    json.at("id").get<std::string>(),
                    json.at("model_id").get<std::string>(),
                    json.at("payload").dump(),
                });
                response.status = 201;
                response.set_content(R"({"status":"created"})", "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Post("/v1/logic/attempts", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const Json json = Json::parse(request.body);
                const std::int64_t id = store.appendLogicAttempt({
                    json.at("episode_id").get<std::string>(),
                    json.at("accepted").get<bool>(),
                    json.value("failure_type", ""),
                    json.value("penalty", 0.0F),
                    json.at("payload").dump(),
                });
                response.status = 201;
                response.set_content(Json{{"status", "created"}, {"attempt_id", id}}.dump(), "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Get("/v1/publication/pending", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                std::size_t limit = 500;
                if (request.has_param("limit")) {
                    limit = std::min<std::size_t>(1000, std::stoul(request.get_param_value("limit")));
                }
                Json records = Json::array();
                for (const noci::PendingPublication& record : store.pendingLogicAttempts(limit)) {
                    records.push_back({
                        {"id", record.id},
                        {"payload", Json::parse(record.payload_json)},
                        {"created_at", record.created_at},
                    });
                }
                response.set_content(Json{{"records", records}}.dump(), "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });
        server.Post("/v1/publication/ack", [&](const httplib::Request& request, httplib::Response& response) {
            if (!authorized(request, response, api_token)) {
                return;
            }
            try {
                const Json json = Json::parse(request.body);
                store.acknowledgeLogicAttempts(
                    json.at("attempt_ids").get<std::vector<std::int64_t>>(),
                    json.at("commit_ref").get<std::string>());
                response.status = 201;
                response.set_content(R"({"status":"acknowledged"})", "application/json");
            } catch (const std::exception& error) {
                respondError(response, error);
            }
        });

        std::cout << "NociSNN persistence HTTPS service listening on " << bind_address << ':' << port << '\n';
        if (!server.listen(bind_address, port)) {
            throw std::runtime_error("HTTPS server stopped before accepting requests");
        }
    } catch (const std::exception& error) {
        std::cerr << "persistence server error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
