#include "llama.h"
#include "../../ggml/src/ggml-moe-exp1.h"
#include "gguf.h"
#include <thread>
#include <numeric>
#include <mutex>
#include <condition_variable>
#include <array>
#include <fcntl.h>
#include <unistd.h>
#include "ggml-backend.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sys/resource.h>
#endif

using json = nlohmann::ordered_json;
using clock_type = std::chrono::steady_clock;
namespace fs = std::filesystem;

static json read_json(const fs::path & path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    json result; in >> result; return result;
}

static void write_json(const fs::path & path, const json & value) {
    std::ofstream out(path);
    out << value.dump(2) << '\n';
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    int n = -llama_tokenize(vocab, text.c_str(), text.size(), nullptr, 0, true, true);
    if (n <= 0) { throw std::runtime_error("empty prompt"); }
    std::vector<llama_token> result(n);
    n = llama_tokenize(vocab, text.c_str(), text.size(), result.data(), n, true, true);
    if (n < 0) { throw std::runtime_error("tokenization failed"); }
    result.resize(n); return result;
}

static std::string render(const json & request, size_t body_bytes) {
    const std::string body = request.value("body", "");
    // Do not cut a UTF-8 code point. Questions/instructions are never truncated.
    while (body_bytes < body.size() && body_bytes > 0 && ((unsigned char) body[body_bytes] & 0xc0) == 0x80) {
        --body_bytes;
    }
    return "<|im_start|>user\n" + request.at("prefix").get<std::string>() + body.substr(0, body_bytes) +
        request.at("suffix").get<std::string>() + "\n/no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

static void env_flag(const char * name, bool value) {
#if defined(_WIN32)
    _putenv_s(name, value ? "1" : "0");
#else
    setenv(name, value ? "1" : "0", 1);
#endif
}

static void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR ||
            std::string(text).find("ssd_moe_cache: final_evals=") == 0 ||
            std::string(text).find("moe_opt:") == 0 ||
            std::string(text).find("moe_prefetch:") == 0 ||
            std::string(text).find("moe_prefetch_cpu:") == 0 ||
            std::string(text).find("moe_prefetch_phase:") == 0 ||
            std::string(text).find("moe_prefetch_cache:") == 0 ||
            std::string(text).find("moe_prefetch_prefill:") == 0) { fputs(text, stderr); }
}

struct feature_capture {
    std::ofstream file;
    int32_t step = -1;
    static bool callback(ggml_tensor * tensor, bool ask, void * data) {
        auto & capture = *(feature_capture *) data;
        int layer = -1, kind = -1, end = 0;
        if (sscanf(tensor->name, "ffn_norm-%d%n", &layer, &end) == 1 && !tensor->name[end]) { kind = 0; }
        else if (sscanf(tensor->name, "ffn_moe_logits-%d%n", &layer, &end) == 1 && !tensor->name[end]) { kind = 1; }
        else if (sscanf(tensor->name, "moe_prefetch_score-%d%n", &layer, &end) == 1 && !tensor->name[end]) { kind = 2; }
        else if (sscanf(tensor->name, "ffn_moe_topk-%d%n", &layer, &end) == 1 && !tensor->name[end]) { kind = 3; }
        const bool wanted = capture.step >= 0 && kind >= 0 && tensor->ne[1] == 1;
        if (ask) { return wanted; }
        if (wanted) {
            std::vector<uint8_t> values(ggml_nbytes(tensor));
            ggml_backend_tensor_get(tensor, values.data(), 0, values.size());
            int32_t header[] = {capture.step, layer, kind, (int32_t) ggml_nelements(tensor)};
            capture.file.write((char *) header, sizeof(header));
            capture.file.write((char *) values.data(), values.size());
        }
        return true;
    }
};

static int run(const json & config) {
    const fs::path output = fs::weakly_canonical(config.at("output").get<std::string>());
    const std::string out = output.string() + "/";
    if (out.find("/home/cuichengshang/moe_ssd/test/") != 0 && out.find("/ssd/test/") != 0) {
        throw std::runtime_error("output must be under moe_ssd/test (or its /ssd/test container mount)");
    }
    if (fs::exists(output)) { throw std::runtime_error("refusing to overwrite output directory"); }
    fs::create_directories(output);
    const auto baseline = config.value("baseline", "resident");
    const auto action = config.value("action", "replay");
    if (baseline != "resident" && baseline != "mmap" && baseline != "v2" && baseline != "async") {
        throw std::runtime_error("invalid baseline");
    }
    if (action != "freeze" && action != "replay" && action != "generate") { throw std::runtime_error("invalid action"); }
    const bool diagnostic = config.value("diagnostic", false);
    const bool verify = config.value("verify_weights", false);
    if (verify && !diagnostic) { throw std::runtime_error("weight verification requires diagnostic mode"); }
    env_flag("GGML_MOE_ASYNC_DEMAND", baseline == "async");
    env_flag("GGML_MOE_MMAP_ONLY", baseline == "mmap");
    env_flag("GGML_MOE_VERIFY_WEIGHTS", verify);
    env_flag("GGML_MOE_FORCE_GPU", config.value("gpu_experts", true));
    if (config.contains("zero_copy")) { env_flag("GGML_MOE_ZERO_COPY", config.at("zero_copy").get<bool>()); }
    if (config.contains("pack")) { setenv("LLAMA_SSD_MOE_PACK", config.at("pack").get<std::string>().c_str(), 1); }
    const std::string ssd_pack = getenv("LLAMA_SSD_MOE_PACK") ? getenv("LLAMA_SSD_MOE_PACK") : "";
    const std::string prefetch = config.value("prefetch", "none");
    const std::string history_bank = config.value("history_bank", "");
    const std::string distance = std::to_string(config.value("prefetch_distance", 4));
    const std::string count = std::to_string(config.value("prefetch_count", prefetch == "cpu" ? 2 : (prefetch == "cpu_history" ? 0 : 4)));
    const std::string prefill_count = std::to_string(config.value("prefill_prefetch_count", prefetch == "cpu_history" ? 8 : 16));
    const std::string prefill_slots = std::to_string(config.value("prefill_prefetch_slots", prefetch == "cpu_history" ? 32 : 64));
    const std::string cpu_decode_slots = std::to_string(config.value("cpu_decode_prefetch_slots", 4));
    const std::string cpu_decode_temporal_weight = std::to_string(config.value("cpu_decode_temporal_weight", 1.0));
    setenv("GGML_MOE_PREFETCH", prefetch.c_str(), 1);
    setenv("GGML_MOE_HISTORY_BANK", history_bank.c_str(), 1);
    setenv("GGML_MOE_PREFETCH_DISTANCE", distance.c_str(), 1);
    setenv("GGML_MOE_PREFETCH_COUNT", count.c_str(), 1);
    setenv("GGML_MOE_PREFILL_PREFETCH_COUNT", prefill_count.c_str(), 1);
    setenv("GGML_MOE_PREFILL_PREFETCH_SLOTS", prefill_slots.c_str(), 1);
    setenv("GGML_MOE_CPU_DECODE_PREFETCH_SLOTS", cpu_decode_slots.c_str(), 1);
    setenv("GGML_MOE_CPU_DECODE_TEMPORAL_WEIGHT", cpu_decode_temporal_weight.c_str(), 1);
    env_flag("GGML_MOE_CPU_ASYNC", config.value("cpu_async", true));
    setenv("GGML_MOE_CPU_PREFILL_IO_WORKERS", std::to_string(config.value("cpu_prefill_io_workers", 1)).c_str(), 1);
    setenv("GGML_MOE_CPU_DECODE_IO_WORKERS", std::to_string(config.value("cpu_decode_io_workers", 1)).c_str(), 1);
    setenv("GGML_MOE_CPU_PREFILL_DISTANCE", std::to_string(config.value("cpu_prefill_distance", config.value("prefetch_distance", 4))).c_str(), 1);
    setenv("GGML_MOE_CPU_DECODE_DISTANCE", std::to_string(config.value("cpu_decode_distance", config.value("prefetch_distance", 4))).c_str(), 1);
    env_flag("GGML_MOE_CPU_CYCLIC_CACHE", config.value("cpu_cyclic_cache", false));
    env_flag("GGML_MOE_CPU_PREFILL_EARLY_POLL", config.value("cpu_prefill_early_poll", false));
    setenv("GGML_MOE_CPU_HANDOFF_LAYERS", std::to_string(config.value("cpu_handoff_layers", 0)).c_str(), 1);
    env_flag("GGML_MOE_CPU_SSD_AWARE", config.value("cpu_ssd_aware", false));
    setenv("GGML_MOE_CPU_SSD_MAX_SLOTS", std::to_string(config.value("cpu_ssd_max_slots", 8)).c_str(), 1);
    setenv("GGML_MOE_CPU_SSD_DEADLINE_SCALE", std::to_string(config.value("cpu_ssd_deadline_scale", 1.0)).c_str(), 1);
    env_flag("GGML_MOE_CPU_SSD_RETAIN", config.value("cpu_ssd_retain", true));
    env_flag("GGML_MOE_CPU_SSD_REUSE", config.value("cpu_ssd_reuse", false));
    setenv("GGML_MOE_CPU_SSD_REUSE_DECAY_STEPS",
            std::to_string(config.value("cpu_ssd_reuse_decay_steps", 4)).c_str(), 1);
    setenv("GGML_MOE_CPU_SSD_ADMISSION_RATIO",
            std::to_string(config.value("cpu_ssd_admission_ratio", 0.0)).c_str(), 1);
    setenv("GGML_MOE_CPU_DRAFT_MODEL", config.value("cpu_draft_model", "").c_str(), 1);
    setenv("GGML_MOE_B_ADAPTER", config.value("b_adapter", "").c_str(), 1);
    setenv("GGML_MOE_B_MARGIN", std::to_string(config.value("b_margin", prefetch == "cpu" ? 0.25 : 0.0)).c_str(), 1);
    setenv("GGML_MOE_COMPRESSED_PACK",config.value("compressed_pack","").c_str(),1);
    env_flag("GGML_MOE_CONTENTION_DEFENSE",config.value("contention_defense",false));
    setenv("GGML_MOE_QOS_SHM",config.value("qos_shm","").c_str(),1);
    env_flag("GGML_MOE_SLAB_POOL", config.value("slab_pool", false));
    setenv("GGML_MOE_WC_SPEC", std::to_string(config.value("wc_spec_max", 0)).c_str(), 1);
    env_flag("GGML_MOE_BURST_PREFETCH", config.value("burst_prefetch", false));
    env_flag("GGML_MOE_EVICT_PROTECT", config.value("evict_protect", false));

    if (prefetch != "none" && prefetch[0] != 'b' && prefetch != "cpu" && prefetch != "cpu_history" && (baseline != "async" || history_bank.empty())) {
        throw std::runtime_error("history prefetch requires async and a history bank");
    }
    if ((prefetch == "cpu" || prefetch == "cpu_history") && baseline != "async") { throw std::runtime_error("CPU prefetch requires async SSD demand"); }

    if (!diagnostic) {
        llama_log_set(quiet_log, nullptr);
        ggml_log_set(quiet_log, nullptr);
    }

    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = config.value("gpu_layers", 99);
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.ssd_moe_offload = baseline != "resident";
    const size_t cache_mib = config.value("cache_mib", size_t(8192));
    const size_t reserve_mib = config.value("history_reserve_mib", size_t(prefetch == "cpu" ? 64 : 0));
    if (reserve_mib >= cache_mib) { throw std::runtime_error("history reserve exceeds cache budget"); }
    mp.ssd_moe_cache_size = (cache_mib - reserve_mib) * 1024 * 1024;
    mp.ssd_moe_cache_workers = config.value("workers", 4u);
    mp.ssd_moe_stats = config.value("ssd_stats", false);
    mp.lazy_mode = mp.ssd_moe_offload ? LLAMA_LAZY_MODE_ON : LLAMA_LAZY_MODE_OFF;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    if (!mp.ssd_moe_cache_size || !mp.ssd_moe_cache_workers) { throw std::runtime_error("cache/workers must be positive"); }
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(config.at("model").get<std::string>().c_str(), mp), llama_model_free);
    if (!model) { throw std::runtime_error("model load failed"); }
    char arch[128] = {};
    llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof(arch));
    if (std::string(arch) != "qwen3moe") { throw std::runtime_error("M0 template and trace audit target Qwen3 MoE"); }
    const auto * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_predict = config.value("n_predict", 128);
    const int batch_size = config.value("batch", 32);
    if (n_predict <= 0 || batch_size <= 0) { throw std::runtime_error("n_predict/batch must be positive"); }
    json requests = read_json(config.at("input").get<std::string>()).at("requests");
    json frozen = json::array(), summaries = json::array();
    for (auto request : requests) {
        ggml_backend_moe_prefetch_step(-1);
        const std::string id = request.at("id");
        setenv("GGML_MOE_REQUEST_ID", id.c_str(), 1);
        if (id.empty() || id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos) {
            throw std::runtime_error("unsafe request id");
        }
        const fs::path dir = output / id;
        fs::create_directory(dir);
        setenv("GGML_MOE_ROUTE_DUMP", config.value("save_routes", false) ? (dir / "routes.bin").c_str() : "", 1);
        std::cerr << "M0 request " << id << " baseline=" << baseline << " action=" << action << '\n';
        std::vector<llama_token> prompt, continuation;
        if (request.contains("prompt_tokens")) {
            prompt = request.at("prompt_tokens").get<std::vector<llama_token>>();
        } else {
            const std::string body = request.value("body", "");
            const size_t limit = config.value("prompt_tokens", size_t(256));
            size_t lo = 0, hi = body.size();
            while (lo < hi) {
                const size_t mid = (lo + hi + 1) / 2;
                if (tokenize(vocab, render(request, mid)).size() <= limit) { lo = mid; } else { hi = mid - 1; }
            }
            request["rendered_prompt"] = render(request, lo);
            prompt = tokenize(vocab, request["rendered_prompt"]);
        }
        if (action == "replay") { continuation = request.at("continuation_tokens").get<std::vector<llama_token>>(); }
        const int steps = action == "replay" ? (int) continuation.size() : n_predict;
        if (prompt.empty() || steps <= 0) { throw std::runtime_error("empty frozen sequence"); }
        for (const auto * sequence : { &prompt, &continuation }) {
            for (auto token : *sequence) {
                if (token < 0 || token >= n_vocab) { throw std::runtime_error("token outside vocabulary"); }
            }
        }
        feature_capture capture;
        if (config.value("capture_features", false)) { capture.file.open(dir / "features.bin", std::ios::binary); }
        auto cp = llama_context_default_params();
        cp.n_ctx = prompt.size() + steps + 32;
        cp.n_batch = batch_size;
        cp.n_ubatch = batch_size;
        cp.n_threads = config.value("threads", 4);
        cp.n_threads_batch = cp.n_threads;
        cp.no_perf = false;
        if (capture.file.is_open()) { cp.cb_eval = feature_capture::callback; cp.cb_eval_user_data = &capture; }
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx) { throw std::runtime_error("context init failed"); }
        if (diagnostic && !ggml_backend_moe_trace_open((dir / "trace.jsonl").c_str(), id.c_str())) {
            throw std::runtime_error("trace open failed");
        }
        const bool save_logits = config.value("save_logits", diagnostic || action == "freeze");
        std::ofstream logits_out;
        if (save_logits) { logits_out.open(dir / "logits.f32", std::ios::binary); }
        std::vector<double> decode_ms;
        std::vector<double> token_ms;
        std::vector<llama_token> generated;
        int64_t eval = 0;
        auto decode = [&](llama_token * tokens, int count, int position) {
            capture.step = position >= int(prompt.size()) ? position - int(prompt.size()) : position - int(prompt.size()) - 1;
            ggml_backend_moe_prefetch_step(capture.step);
            ggml_backend_moe_prefetch_final_prefill(position < int(prompt.size()) && position + count == int(prompt.size()));
            ggml_backend_moe_trace_step(eval++, position, count);
            const auto start = clock_type::now();
            if (llama_decode(ctx.get(), llama_batch_get_one(tokens, count)) != 0) { throw std::runtime_error("decode failed"); }
            llama_synchronize(ctx.get());
            return std::chrono::duration<double, std::milli>(clock_type::now() - start).count();
        };
        const auto begin = clock_type::now();
        for (size_t p = 0; p < prompt.size(); p += batch_size) {
            decode(prompt.data() + p, std::min<size_t>(batch_size, prompt.size() - p), p);
        }
        const double prefill_ms = std::chrono::duration<double, std::milli>(clock_type::now() - begin).count();
        double ttft_ms = 0;
        auto last_ready = begin;
        for (int step = 0; step < steps; ++step) {
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            for (int v = 0; v < n_vocab; ++v) {
                if (!std::isfinite(logits[v])) { throw std::runtime_error("non-finite logits"); }
            }
            const llama_token greedy = std::max_element(logits, logits + n_vocab) - logits;
            generated.push_back(greedy);
            const auto ready = clock_type::now();
            if (step == 0) { ttft_ms = std::chrono::duration<double, std::milli>(ready - begin).count(); }
            else { token_ms.push_back(std::chrono::duration<double, std::milli>(ready - last_ready).count()); }
            last_ready = ready;
            if (save_logits) {
                logits_out.write((const char *) logits, n_vocab * sizeof(float));
                if (!logits_out) { throw std::runtime_error("logits write failed"); }
            }
            llama_token next = action == "replay" ? continuation[step] : greedy;
            if (step + 1 == steps || (action != "replay" && llama_vocab_is_eog(vocab, next))) { break; }
            decode_ms.push_back(decode(&next, 1, prompt.size() + step));
        }
        const double wall_ms = std::chrono::duration<double, std::milli>(clock_type::now() - begin).count();
        ctx.reset();
        if (diagnostic) { ggml_backend_moe_trace_close(); }
        request["prompt_tokens"] = prompt;
        if (action != "replay") { request["continuation_tokens"] = generated; }
        frozen.push_back(request);
        long peak_rss_kib = 0;
#if defined(__linux__)
        struct rusage usage = {};
        if (getrusage(RUSAGE_SELF, &usage) == 0) { peak_rss_kib = usage.ru_maxrss; }
#endif
        json summary = {{"id", id}, {"baseline", baseline}, {"action", action}, {"diagnostic", diagnostic},
            {"prefetch", prefetch}, {"prefetch_distance", std::stoi(distance)}, {"prefetch_count", std::stoi(count)},
            {"prefill_prefetch_count", std::stoi(prefill_count)}, {"prefill_prefetch_slots", std::stoi(prefill_slots)},
            {"cpu_decode_prefetch_slots", std::stoi(cpu_decode_slots)},
            {"cpu_decode_temporal_weight", std::stod(cpu_decode_temporal_weight)},
            {"cpu_async", config.value("cpu_async", true)},
            {"cpu_prefill_io_workers", config.value("cpu_prefill_io_workers", 1)},
            {"cpu_decode_io_workers", config.value("cpu_decode_io_workers", 1)},
            {"cpu_prefill_distance", config.value("cpu_prefill_distance", config.value("prefetch_distance", 4))},
            {"cpu_decode_distance", config.value("cpu_decode_distance", config.value("prefetch_distance", 4))},
            {"cpu_cyclic_cache", config.value("cpu_cyclic_cache", false)},
            {"cpu_prefill_early_poll", config.value("cpu_prefill_early_poll", false)},
            {"cpu_handoff_layers", config.value("cpu_handoff_layers", 0)},
            {"cpu_ssd_aware", config.value("cpu_ssd_aware", false)},
            {"cpu_ssd_max_slots", config.value("cpu_ssd_max_slots", 8)},
            {"cpu_ssd_deadline_scale", config.value("cpu_ssd_deadline_scale", 1.0)},
            {"cpu_ssd_retain", config.value("cpu_ssd_retain", true)},
            {"cpu_ssd_reuse", config.value("cpu_ssd_reuse", false)},
            {"cpu_ssd_reuse_decay_steps", config.value("cpu_ssd_reuse_decay_steps", 4)},
            {"cpu_ssd_admission_ratio", config.value("cpu_ssd_admission_ratio", 0.0)},
            {"cpu_draft_model", config.value("cpu_draft_model", "")},
            {"zero_copy", getenv("GGML_MOE_ZERO_COPY") && atoi(getenv("GGML_MOE_ZERO_COPY")) == 1},
            {"history_reserve_mib", reserve_mib}, {"expert_cache_mib", cache_mib - reserve_mib},
            {"ssd_pack", ssd_pack},
            {"verify_weights", verify}, {"prompt_tokens", prompt.size()}, {"generated_tokens", generated.size()},
            {"greedy_tokens", generated}, {"n_vocab", n_vocab}, {"layers", llama_model_n_layer(model.get())},
            {"prefill_ms", prefill_ms}, {"ttft_ms", ttft_ms}, {"decode_ms", decode_ms}, {"token_ms", token_ms}, {"wall_ms", wall_ms},
            {"peak_process_rss_kib", peak_rss_kib}, {"app_cache", "new_context_each_request"},
            {"os_page_cache", "uncontrolled_no_drop_caches"}, {"logits_saved", save_logits},
            {"device_timeline", diagnostic ? "CUDA events correlated by eval/tensor/offset; synchronized diagnostic" : "not collected"}};
        write_json(dir / "metrics.json", summary);
        summaries.push_back(summary);
    }
    write_json(output / "sequences.json", {{"template", "qwen3_chatml_no_think_v1"}, {"requests", frozen}});
    write_json(output / "metrics.json", summaries);
    write_json(output / "config.json", config);
    model.reset();
    llama_backend_free();
    return 0;
}

static int pack_exp1(const char *src,const char *dst) {
    using namespace moe_exp1;
    auto start=std::chrono::steady_clock::now();
    directory d{};
    if (std::filesystem::exists(dst)) {
        std::ifstream f(dst,std::ios::binary);
        if(f.read((char*)&d,sizeof(d)) && valid(d,std::filesystem::file_size(dst))) return 0;
        throw std::runtime_error("invalid existing EXP1 pack");
    }
    memcpy(d.magic,"MOEEXP1",8);d.layers=48;d.experts=128;d.bytes=raw;d.alignment=4096;
    auto meta=gguf_init_from_file(src,{true,nullptr}); GGML_ASSERT(meta);
    uint64_t base=gguf_get_data_offset(meta);
    GGML_ASSERT(base+uint64_t(count)*raw==std::filesystem::file_size(src));
    std::array<uint64_t,count> offsets;
    for(unsigned i=0;i<count;++i){
        auto name="blk."+std::to_string(i/128)+".expert."+std::to_string(i%128);
        auto id=gguf_find_tensor(meta,name.c_str()); GGML_ASSERT(id>=0 && gguf_get_tensor_size(meta,id)==raw);
        offsets[i]=base+gguf_get_tensor_offset(meta,id);
    }
    gguf_free(meta);
    int in=open(src,O_RDONLY); GGML_ASSERT(in>=0);
    std::filesystem::create_directories(std::filesystem::path(dst).parent_path());
    std::string tmp=std::string(dst)+".tmp."+std::to_string(getpid());
    std::ofstream f(tmp,std::ios::binary); f.seekp(prefix);
    std::mutex m; std::condition_variable cv; unsigned next=0;
    std::vector<std::thread> threads;
    for(unsigned tid=0;tid<16;++tid)threads.emplace_back([&,tid] {
        std::vector<uint16_t> words(raw/2),check(raw/2);
        std::vector<uint8_t> buf(align(32+tags+raw));
        for(unsigned i=tid;i<count;i+=16){
            GGML_ASSERT(pread(in,words.data(),raw,offsets[i])==raw);
            std::array<unsigned,256> freq{},order{}; std::iota(order.begin(),order.end(),0);
            for(auto x:words)++freq[(x>>7)&255];
            std::partial_sort(order.begin(),order.begin()+16,order.end(),[&](unsigned a,unsigned b){return freq[a]!=freq[b]?freq[a]>freq[b]:a<b;});
            record h{{'E','X','P','1'},raw,0,blocks,{}};
            uint8_t rank[256]; memset(rank,255,sizeof(rank));
            for(unsigned k=0;k<16;++k){h.lut[k]=order[k];rank[order[k]]=k;}
            auto tag=buf.data()+32,sm=tag+tags,p=sm+raw/2;
            memset(tag,0,tags);
            for(unsigned b=0;b<blocks;++b){
                uint8_t exp[32],idx[32],mask=0;
                for(unsigned k=0;k<32;++k){
                    auto x=words[b*32+k];sm[b*32+k]=((x>>8)&128)|(x&127);
                    exp[k]=(x>>7)&255;idx[k]=rank[exp[k]];mask|=idx[k];
                }
                unsigned t=mask<8?0:mask<16?1:2;tag[b/4]|=t<<(2*(b%4));
                if(!t)for(unsigned k=0;k<32;k+=8){
                    uint32_t v=0;for(unsigned j=0;j<8;++j)v|=uint32_t(idx[k+j])<<(3*j);
                    memcpy(p,&v,3);p+=3;
                }else if(t==1)for(unsigned k=0;k<32;k+=2)*p++=idx[k]|(idx[k+1]<<4);
                else {memcpy(p,exp,32);p+=32;}
            }
            h.compressed=p-buf.data();memcpy(buf.data(),&h,32);
            unsigned n=align(h.compressed);memset(p,0,n-h.compressed);
            GGML_ASSERT(decode(buf.data(),h.compressed,check.data()) && !memcmp(words.data(),check.data(),raw));
            std::unique_lock<std::mutex> lock(m);cv.wait(lock,[&]{return next==i;});
            d.entries[i]={uint64_t(f.tellp()),n,h.compressed}; f.write((char*)buf.data(),n); GGML_ASSERT(f.good());
            ++next;lock.unlock();cv.notify_all();
        }
    });
    for(auto &t:threads)t.join();
    close(in);f.seekp(0);f.write((char*)&d,sizeof(d));f.close(); GGML_ASSERT(f.good());
    uint64_t bytes=std::filesystem::file_size(tmp);GGML_ASSERT(valid(d,bytes));std::filesystem::rename(tmp,dst);
    printf("records=%u raw_bytes=%llu file_bytes=%llu elapsed_s=%.3f ratio=%.6f\n",count,
        (unsigned long long)count*raw,(unsigned long long)bytes,std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),double(bytes)/(uint64_t(count)*raw));
    return 0;
}

int main(int argc, char ** argv) {
    if(argc==4 && std::string(argv[1])=="--pack-exp1") return pack_exp1(argv[2],argv[3]);
    if (argc != 2 || std::string(argv[1]) == "--help") {
        std::cout << "Usage: llama-moe-m0 CONFIG.json\nSee docs/ssd-moe-m0.md for the experiment driver.\n";
        return argc == 2 ? 0 : 1;
    }
    try { return run(read_json(argv[1])); }
    catch (const std::exception & e) { std::cerr << "M0 failed: " << e.what() << '\n'; return 1; }
}
