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

private:
    void execute(const char* sql) const;
    sqlite3* database_ = nullptr;
};

class PersistenceClient {
public:
    PersistenceClient(std::string base_url, std::string bearer_token);
    void createEpisode(const EpisodeRecord& record) const;
    void appendTransitions(const std::string& episode_id, const Trajectory& trajectory) const;
    void putState(const Snapshot& snapshot) const;
    [[nodiscard]] std::optional<Snapshot> latestState(const std::string& agent_id) const;
    void writeMetric(const MetricRecord& record) const;

private:
    std::string base_url_;
    std::string bearer_token_;
};

}  // namespace noci
