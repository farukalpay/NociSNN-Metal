#include "noci/persistence.hpp"

#include <nlohmann/json.hpp>
#include <sqlite3.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace noci {
namespace {

using Json = nlohmann::json;

class Statement {
public:
    Statement(sqlite3* database, const char* sql) {
        if (sqlite3_prepare_v2(database, sql, -1, &statement_, nullptr) != SQLITE_OK) {
            throw std::runtime_error(sqlite3_errmsg(database));
        }
    }

    ~Statement() {
        sqlite3_finalize(statement_);
    }

    sqlite3_stmt* get() {
        return statement_;
    }

private:
    sqlite3_stmt* statement_ = nullptr;
};

void bindText(sqlite3_stmt* statement, const int index, const std::string& value) {
    if (sqlite3_bind_text(statement, index, value.c_str(), -1, SQLITE_TRANSIENT) != SQLITE_OK) {
        throw std::runtime_error("failed to bind sqlite text value");
    }
}

void run(sqlite3* database, Statement& statement) {
    if (sqlite3_step(statement.get()) != SQLITE_DONE) {
        throw std::runtime_error(sqlite3_errmsg(database));
    }
}

}  // namespace

bool authorizeBearerHeader(const std::string& authorization_header, const std::string& configured_token) {
    const std::string expected = "Bearer " + configured_token;
    const std::size_t length = std::max(expected.size(), authorization_header.size());
    std::size_t difference = expected.size() ^ authorization_header.size();
    for (std::size_t i = 0; i < length; ++i) {
        const unsigned char expected_byte = i < expected.size() ? static_cast<unsigned char>(expected[i]) : 0;
        const unsigned char supplied_byte =
            i < authorization_header.size() ? static_cast<unsigned char>(authorization_header[i]) : 0;
        difference |= static_cast<std::size_t>(expected_byte ^ supplied_byte);
    }
    return difference == 0;
}

PersistenceStore::PersistenceStore(std::string database_path) {
    if (sqlite3_open(database_path.c_str(), &database_) != SQLITE_OK) {
        const std::string message = database_ == nullptr ? "unable to open sqlite database" : sqlite3_errmsg(database_);
        sqlite3_close(database_);
        database_ = nullptr;
        throw std::runtime_error(message);
    }
}

PersistenceStore::~PersistenceStore() {
    sqlite3_close(database_);
}

void PersistenceStore::execute(const char* sql) const {
    char* error = nullptr;
    if (sqlite3_exec(database_, sql, nullptr, nullptr, &error) != SQLITE_OK) {
        const std::string message = error == nullptr ? "sqlite command failed" : error;
        sqlite3_free(error);
        throw std::runtime_error(message);
    }
}

void PersistenceStore::initialize() {
    execute("PRAGMA journal_mode=WAL;");
    execute("PRAGMA foreign_keys=ON;");
    execute(
        "CREATE TABLE IF NOT EXISTS episodes ("
        "id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, model_id TEXT NOT NULL, config_json TEXT NOT NULL,"
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS transitions ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT NOT NULL REFERENCES episodes(id),"
        "payload_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS state_snapshots ("
        "agent_id TEXT PRIMARY KEY, episode INTEGER NOT NULL, step INTEGER NOT NULL,"
        "p REAL NOT NULL, global_value REAL NOT NULL, z REAL NOT NULL, disruption REAL NOT NULL,"
        "identity_loss REAL NOT NULL, h_json TEXT NOT NULL, memory_json TEXT NOT NULL,"
        "self_json TEXT NOT NULL, checkpoint_ref TEXT NOT NULL,"
        "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS metrics ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT NOT NULL REFERENCES episodes(id),"
        "regime TEXT NOT NULL, payload_json TEXT NOT NULL,"
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS logic_episodes ("
        "id TEXT PRIMARY KEY, model_id TEXT NOT NULL, payload_json TEXT NOT NULL,"
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS logic_attempts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT NOT NULL REFERENCES logic_episodes(id),"
        "accepted INTEGER NOT NULL, failure_type TEXT NOT NULL, penalty REAL NOT NULL,"
        "payload_json TEXT NOT NULL, published INTEGER NOT NULL DEFAULT 0,"
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS accepted_state_ledger ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT NOT NULL REFERENCES logic_episodes(id),"
        "attempt_id INTEGER NOT NULL REFERENCES logic_attempts(id), payload_json TEXT NOT NULL,"
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS failure_memory ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT NOT NULL REFERENCES logic_episodes(id),"
        "attempt_id INTEGER NOT NULL REFERENCES logic_attempts(id), failure_type TEXT NOT NULL,"
        "penalty REAL NOT NULL, payload_json TEXT NOT NULL,"
        "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS strategy_attempts ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, episode_id TEXT NOT NULL REFERENCES logic_episodes(id),"
        "attempt_id INTEGER NOT NULL REFERENCES logic_attempts(id), selected INTEGER NOT NULL,"
        "payload_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
    execute(
        "CREATE TABLE IF NOT EXISTS publication_batches ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, commit_ref TEXT NOT NULL,"
        "attempt_ids_json TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);");
}

void PersistenceStore::createEpisode(const EpisodeRecord& record) {
    Statement statement(database_,
        "INSERT INTO episodes(id, agent_id, model_id, config_json) VALUES (?, ?, ?, ?);");
    bindText(statement.get(), 1, record.id);
    bindText(statement.get(), 2, record.agent_id);
    bindText(statement.get(), 3, record.model_id);
    bindText(statement.get(), 4, record.config_json);
    run(database_, statement);
}

void PersistenceStore::appendTransitions(const std::string& episode_id, const std::string& payload_json) {
    Statement statement(database_, "INSERT INTO transitions(episode_id, payload_json) VALUES (?, ?);");
    bindText(statement.get(), 1, episode_id);
    bindText(statement.get(), 2, payload_json);
    run(database_, statement);
}

void PersistenceStore::putState(const Snapshot& snapshot) {
    Statement statement(database_,
        "INSERT INTO state_snapshots(agent_id, episode, step, p, global_value, z, disruption, identity_loss,"
        " h_json, memory_json, self_json, checkpoint_ref) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(agent_id) DO UPDATE SET episode=excluded.episode, step=excluded.step,"
        " p=excluded.p, global_value=excluded.global_value, z=excluded.z, disruption=excluded.disruption,"
        " identity_loss=excluded.identity_loss, h_json=excluded.h_json, memory_json=excluded.memory_json,"
        " self_json=excluded.self_json, checkpoint_ref=excluded.checkpoint_ref,"
        " updated_at=CURRENT_TIMESTAMP;");
    bindText(statement.get(), 1, snapshot.agent_id);
    sqlite3_bind_int64(statement.get(), 2, static_cast<sqlite3_int64>(snapshot.state.episode));
    sqlite3_bind_int64(statement.get(), 3, static_cast<sqlite3_int64>(snapshot.state.step));
    sqlite3_bind_double(statement.get(), 4, snapshot.state.p);
    sqlite3_bind_double(statement.get(), 5, snapshot.state.global);
    sqlite3_bind_double(statement.get(), 6, snapshot.state.z);
    sqlite3_bind_double(statement.get(), 7, snapshot.state.disruption);
    sqlite3_bind_double(statement.get(), 8, snapshot.state.identity_loss);
    bindText(statement.get(), 9, Json(snapshot.state.h).dump());
    bindText(statement.get(), 10, Json(snapshot.state.memory).dump());
    bindText(statement.get(), 11, Json(snapshot.state.self).dump());
    bindText(statement.get(), 12, snapshot.checkpoint_ref);
    run(database_, statement);
}

std::optional<Snapshot> PersistenceStore::latestState(const std::string& agent_id) const {
    Statement statement(database_,
        "SELECT episode, step, p, global_value, z, disruption, identity_loss,"
        " h_json, memory_json, self_json, checkpoint_ref"
        " FROM state_snapshots WHERE agent_id=?;");
    bindText(statement.get(), 1, agent_id);
    if (sqlite3_step(statement.get()) != SQLITE_ROW) {
        return std::nullopt;
    }
    Snapshot snapshot{};
    snapshot.agent_id = agent_id;
    snapshot.state.episode = static_cast<std::uint64_t>(sqlite3_column_int64(statement.get(), 0));
    snapshot.state.step = static_cast<std::uint64_t>(sqlite3_column_int64(statement.get(), 1));
    snapshot.state.p = static_cast<float>(sqlite3_column_double(statement.get(), 2));
    snapshot.state.global = static_cast<float>(sqlite3_column_double(statement.get(), 3));
    snapshot.state.z = static_cast<float>(sqlite3_column_double(statement.get(), 4));
    snapshot.state.disruption = static_cast<float>(sqlite3_column_double(statement.get(), 5));
    snapshot.state.identity_loss = static_cast<float>(sqlite3_column_double(statement.get(), 6));
    snapshot.state.h = Json::parse(reinterpret_cast<const char*>(sqlite3_column_text(statement.get(), 7)))
                           .get<Vector<kHiddenDim>>();
    snapshot.state.memory = Json::parse(reinterpret_cast<const char*>(sqlite3_column_text(statement.get(), 8)))
                                .get<Vector<kMemoryDim>>();
    snapshot.state.self = Json::parse(reinterpret_cast<const char*>(sqlite3_column_text(statement.get(), 9)))
                              .get<Vector<kSelfDim>>();
    snapshot.checkpoint_ref = reinterpret_cast<const char*>(sqlite3_column_text(statement.get(), 10));
    return snapshot;
}

void PersistenceStore::writeMetric(const MetricRecord& record) {
    Statement statement(database_, "INSERT INTO metrics(episode_id, regime, payload_json) VALUES (?, ?, ?);");
    bindText(statement.get(), 1, record.episode_id);
    bindText(statement.get(), 2, record.regime);
    bindText(statement.get(), 3, record.payload_json);
    run(database_, statement);
}

void PersistenceStore::createLogicEpisode(const LogicEpisodeRecord& record) {
    Statement statement(database_,
        "INSERT INTO logic_episodes(id, model_id, payload_json) VALUES (?, ?, ?);");
    bindText(statement.get(), 1, record.id);
    bindText(statement.get(), 2, record.model_id);
    bindText(statement.get(), 3, record.payload_json);
    run(database_, statement);
}

std::int64_t PersistenceStore::appendLogicAttempt(const LogicAttemptRecord& record) {
    execute("BEGIN IMMEDIATE;");
    try {
        Statement attempt(database_,
            "INSERT INTO logic_attempts(episode_id, accepted, failure_type, penalty, payload_json)"
            " VALUES (?, ?, ?, ?, ?);");
        bindText(attempt.get(), 1, record.episode_id);
        sqlite3_bind_int(attempt.get(), 2, record.accepted ? 1 : 0);
        bindText(attempt.get(), 3, record.failure_type);
        sqlite3_bind_double(attempt.get(), 4, record.penalty);
        bindText(attempt.get(), 5, record.payload_json);
        run(database_, attempt);
        const std::int64_t attempt_id = sqlite3_last_insert_rowid(database_);

        if (record.accepted) {
            Statement ledger(database_,
                "INSERT INTO accepted_state_ledger(episode_id, attempt_id, payload_json) VALUES (?, ?, ?);");
            bindText(ledger.get(), 1, record.episode_id);
            sqlite3_bind_int64(ledger.get(), 2, attempt_id);
            bindText(ledger.get(), 3, record.payload_json);
            run(database_, ledger);
        } else {
            Statement failure(database_,
                "INSERT INTO failure_memory(episode_id, attempt_id, failure_type, penalty, payload_json)"
                " VALUES (?, ?, ?, ?, ?);");
            bindText(failure.get(), 1, record.episode_id);
            sqlite3_bind_int64(failure.get(), 2, attempt_id);
            bindText(failure.get(), 3, record.failure_type);
            sqlite3_bind_double(failure.get(), 4, record.penalty);
            bindText(failure.get(), 5, record.payload_json);
            run(database_, failure);
        }

        Statement strategy(database_,
            "INSERT INTO strategy_attempts(episode_id, attempt_id, selected, payload_json) VALUES (?, ?, ?, ?);");
        bindText(strategy.get(), 1, record.episode_id);
        sqlite3_bind_int64(strategy.get(), 2, attempt_id);
        sqlite3_bind_int(strategy.get(), 3, record.accepted ? 1 : 0);
        bindText(strategy.get(), 4, record.payload_json);
        run(database_, strategy);
        execute("COMMIT;");
        return attempt_id;
    } catch (...) {
        execute("ROLLBACK;");
        throw;
    }
}

std::vector<PendingPublication> PersistenceStore::pendingLogicAttempts(const std::size_t limit) const {
    Statement statement(database_,
        "SELECT id, payload_json, created_at FROM logic_attempts"
        " WHERE published=0 ORDER BY id ASC LIMIT ?;");
    sqlite3_bind_int64(statement.get(), 1, static_cast<sqlite3_int64>(limit));
    std::vector<PendingPublication> pending;
    while (sqlite3_step(statement.get()) == SQLITE_ROW) {
        pending.push_back({
            sqlite3_column_int64(statement.get(), 0),
            reinterpret_cast<const char*>(sqlite3_column_text(statement.get(), 1)),
            reinterpret_cast<const char*>(sqlite3_column_text(statement.get(), 2)),
        });
    }
    return pending;
}

void PersistenceStore::acknowledgeLogicAttempts(
    const std::vector<std::int64_t>& attempt_ids,
    const std::string& commit_ref) {
    if (attempt_ids.empty()) {
        throw std::invalid_argument("publication acknowledgement requires at least one attempt id");
    }
    execute("BEGIN IMMEDIATE;");
    try {
        Statement update(database_, "UPDATE logic_attempts SET published=1 WHERE id=? AND published=0;");
        for (const std::int64_t id : attempt_ids) {
            sqlite3_reset(update.get());
            sqlite3_clear_bindings(update.get());
            sqlite3_bind_int64(update.get(), 1, id);
            run(database_, update);
        }
        Statement batch(database_,
            "INSERT INTO publication_batches(commit_ref, attempt_ids_json) VALUES (?, ?);");
        bindText(batch.get(), 1, commit_ref);
        bindText(batch.get(), 2, Json(attempt_ids).dump());
        run(database_, batch);
        execute("COMMIT;");
    } catch (...) {
        execute("ROLLBACK;");
        throw;
    }
}

}  // namespace noci
