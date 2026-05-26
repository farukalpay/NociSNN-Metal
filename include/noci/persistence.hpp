#pragma once

#include "noci/types.hpp"

#include <optional>
#include <string>
#include <vector>

struct sqlite3;

namespace noci {

struct EpisodeRecord {
    std::string id;
    std::string agent_id;
    std::string model_id;
    std::string config_json;
};

struct MetricRecord {
    std::string episode_id;
    std::string regime;
    std::string payload_json;
};

struct LogicEpisodeRecord {
    std::string id;
    std::string model_id;
    std::string payload_json;
};

struct LogicAttemptRecord {
    std::string episode_id;
    bool accepted = false;
    std::string failure_type;
    float penalty = 0.0F;
    std::string payload_json;
};

struct PendingPublication {
    std::int64_t id = 0;
    std::string payload_json;
    std::string created_at;
};

[[nodiscard]] bool authorizeBearerHeader(const std::string& authorization_header, const std::string& configured_token);

class PersistenceStore {
public:
    explicit PersistenceStore(std::string database_path);
    ~PersistenceStore();
    PersistenceStore(const PersistenceStore&) = delete;
    PersistenceStore& operator=(const PersistenceStore&) = delete;

    void initialize();
    void createEpisode(const EpisodeRecord& record);
    void appendTransitions(const std::string& episode_id, const std::string& payload_json);
    void putState(const Snapshot& snapshot);
    [[nodiscard]] std::optional<Snapshot> latestState(const std::string& agent_id) const;
    void writeMetric(const MetricRecord& record);
    void createLogicEpisode(const LogicEpisodeRecord& record);
    [[nodiscard]] std::int64_t appendLogicAttempt(const LogicAttemptRecord& record);
    [[nodiscard]] std::vector<PendingPublication> pendingLogicAttempts(std::size_t limit) const;
    void acknowledgeLogicAttempts(const std::vector<std::int64_t>& attempt_ids, const std::string& commit_ref);

private:
    void execute(const char* sql) const;
    sqlite3* database_ = nullptr;
};

class PersistenceClient {
public:
    PersistenceClient(std::string base_url, std::string bearer_token, std::string ca_certificate_path = {});
    void createEpisode(const EpisodeRecord& record) const;
    void appendTransitions(const std::string& episode_id, const Trajectory& trajectory) const;
    void putState(const Snapshot& snapshot) const;
    [[nodiscard]] std::optional<Snapshot> latestState(const std::string& agent_id) const;
    void writeMetric(const MetricRecord& record) const;
    void createLogicEpisode(const LogicEpisodeRecord& record) const;
    void appendLogicAttempt(const LogicAttemptRecord& record) const;

private:
    std::string base_url_;
    std::string bearer_token_;
    std::string ca_certificate_path_;
};

}  // namespace noci
