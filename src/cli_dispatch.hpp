#pragma once
// cli_dispatch.hpp — Lightweight CLI options & engine entrypoint declarations (zero Vulkan/engine headers)
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#define OROCHI_VERSION "0.4.2"

namespace orochi {

struct CliOptions {
    std::string prog = "orochi";
    bool is_decide_cmd = false;
    bool is_pack_cmd = false;
    bool is_bench_cmd = false;
    bool is_serve_cmd = false;
    bool force_cpu = false;
    bool run_selftest = false;
    bool temp_set = false;
    bool use_cache = true;
    bool enable_spec = false;
    bool spec_set = false;
    int port = 0;
    int ctx = 0;
    int slots = 1;
    bool slots_set = false;
    int max_tok = 32768;
    int hot_neurons = 512;
    int warm_mode = 3;
    int cascade_pct = 20;
    int dec_repeat = 1;
    int pack_max_toks = 0;
    int threads = 8;
    float temp = 0.0f;
    std::string spec;
    std::string prompt;
    std::string prompt_file;
    std::string kv_vault_path;
    std::string save_kv_path;
    std::string load_kv_path;
    std::string dec_req;
    std::string models_dir;
    std::string host = "0.0.0.0";
    std::string pack_source;
    std::string pack_out;
    std::string brain_path;
    std::string brains_dir;
    std::string ple_path;
    std::string draft_path;
    std::string student_path;
    int student_ctx = 16384;
    std::string ouro_path;
    std::string ling_path;
    std::string verify_tokens;
    float exit_threshold = 1.0f;
    bool is_drift_cmd = false;
    std::string left_spec;
    std::string right_spec;
    float drift_split = 0.5f;
    int left_gpu = -1;
    int right_gpu = -1;
    double left_vram_gb = 0.0;
    double right_vram_gb = 0.0;
    double vram_reserve_gb = 0.0;
    std::string drift_mode = "full";
    int drift_rounds = 3;
};

struct StudentEngine {
    virtual ~StudentEngine() = default;
    virtual std::string label() const = 0;
    virtual double vram_gib() const = 0;
    virtual int max_ctx() const = 0;
    virtual void set_temp(float t) = 0;
    virtual void reset_state() = 0;
    virtual std::string format_msgs(const std::vector<std::pair<std::string, std::string>>& msgs, bool thinking) = 0;
    virtual std::string generate_stream(
        const std::string& fprompt, int max_tok,
        std::function<bool(const std::string&, int, double)> on_piece,
        std::function<bool(int, int)> on_pf,
        double& pf_tps, double& dec_tps, int& gtok, int* ptok, bool* hit_eos) = 0;
};

std::unique_ptr<StudentEngine> create_student_engine(const std::string& gguf_path, int ctx, int threads, bool use_cache);

int run_probe_gpu();
int run_probe_all_gpus();
int run_cpu_moe(const CliOptions& opt);
#ifdef OROCHI_METAL
int run_metal(const CliOptions& opt);
#else
int run_dsv41(const CliOptions& opt);
int run_glm5(const CliOptions& opt);
int run_glm53(const CliOptions& opt);
int run_muse816(const CliOptions& opt);
int run_kimi1t(const CliOptions& opt);
int run_qwen35(const CliOptions& opt);
int run_qwen4_exp(const CliOptions& opt);
int run_dense(const CliOptions& opt);
int run_ouro_ling(const CliOptions& opt);
int run_drift(const CliOptions& opt);
int run_mgpu_cli(int argc, char** argv);
#endif

} // namespace orochi
