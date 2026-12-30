#pragma once
// tiered_http.hpp — Unified HTTP + Web UI + Live Prefill HUD + OpenAI /v1/chat/completions Server
// Declaration-only header shared by ALL OROCHI tiered MoE engines (zero socket/UI/engine includes).
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace orochi {

struct OuroPipelineRequest {
    std::string user_prompt;
    std::string mode = "ling_ttt";
    float exit_threshold = 1.0f;
    float temperature = 0.15f;
    int max_tokens = 4096;
    bool verify = true;
    std::atomic<bool>* cancel_req = nullptr;
    std::function<void(const std::string& phase,
                       const std::string& text,
                       const std::string& telemetry_json,
                       int tok_count,
                       double tps,
                       double pf_ms)> on_update;
};

struct OuroPipelineResponse {
    std::string final_text;
    std::string telemetry_json;
    int tokens = 0;
    double tps = 0.0;
    double pf_ms = 0.0;
    bool cancelled = false;
};

struct VaultOpResult {
    bool ok = false;
    uint32_t tokens = 0;
    uint64_t bytes = 0;
    double sec = 0.0;
    std::string path;
    std::string error;
};

struct TieredHttpAdapter {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string mlabel;
    std::string chat_id = "chatcmpl-orochi";
    std::string health_json;
    std::string vault_path;
    uint64_t size_bytes = 0;
    int max_ctx = 32768;
    double vram_gib = 0.0;
    double total_vram_gib = 0.0;
    bool dspark_active = false;
    bool engram_active = false;
    bool student_active = false;
    bool ouro_ling_active = false;
    std::string student_label;
    double student_vram_gib = 0.0;
    std::function<std::string()> status_json;
    std::function<VaultOpResult(const std::string&)> vault_save;
    std::function<VaultOpResult(const std::string&)> vault_load;
    std::function<void()> maybe_auto_save_vault;
    std::function<std::string(const std::vector<std::pair<std::string, std::string>>&, bool)> format_msgs;
    std::function<int(const std::string&)> count_tokens;
    std::function<void(float)> set_temp;
    std::function<void()> reset_state;
    std::function<std::string(const std::string&, int,
        std::function<bool(const std::string&, int, double)>,
        std::function<bool(int, int)>,
        double&, double&, int&, int*, bool*)> generate_stream;
    std::function<std::string(const std::vector<std::pair<std::string, std::string>>&, bool)> student_format_msgs;
    std::function<void(float)> student_set_temp;
    std::function<void()> student_reset_state;
    std::function<std::string(const std::string&, int,
        std::function<bool(const std::string&, int, double)>,
        std::function<bool(int, int)>,
        double&, double&, int&, int*, bool*)> student_generate_stream;
    std::function<OuroPipelineResponse(const OuroPipelineRequest&)> ouro_ling_run;
};

int serve_tiered_http(const TieredHttpAdapter& H);

} // namespace orochi
