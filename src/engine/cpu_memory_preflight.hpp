#pragma once
// cpu_memory_preflight.hpp — Cross-Platform Physical RAM Preflight Guard (OROCHI-CPU)
//
// Probes ACTUAL Available Physical RAM before loading model + draft weights:
//   - Linux  : /proc/meminfo (`MemAvailable:`) + /proc/<pid>/status (`Name:`, `VmRSS:`)
//   - macOS  : `sysctlbyname("hw.memsize")` + `host_statistics64(HOST_VM_INFO64)` + `libproc`
//   - Windows: `GlobalMemoryStatusEx` + `CreateToolhelp32Snapshot` + `GetProcessMemoryInfo`
//
// When `avail_ram_bytes < model_bytes + draft_bytes + headroom_bytes`, prints a clear
// human-readable warning listing Available vs Required GiB and the Top 5 RAM-consuming
// processes (aggregated by process name) so users know what to close before hitting swap.
//
// Level 0 header: zero engine includes, pure C++17, -fno-rtti compliant.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef PSAPI_VERSION
#define PSAPI_VERSION 2
#endif
#include <windows.h>
#include <psapi.h>
#include <tlhelp32.h>
#endif

namespace orochi::cpu_moe {

struct ProcessRamEntry {
    std::string name;
    uint64_t    rss_bytes  = 0;
    int         proc_count = 0;
};

struct MemoryPreflightReport {
    uint64_t                     total_ram_bytes = 0;
    uint64_t                     avail_ram_bytes = 0;
    uint64_t                     model_bytes     = 0;
    uint64_t                     draft_bytes     = 0;
    uint64_t                     headroom_bytes  = 1610612736ULL; // 1.5 GiB
    uint64_t                     needed_bytes    = 0;
    bool                         ok              = true;
    bool                         probe_supported = false;
    std::vector<ProcessRamEntry> top_processes; // Top 5 aggregated by process name
};

class MemoryPreflightGuard {
public:
    static constexpr uint64_t kDefaultHeadroomBytes = 1610612736ULL; // 1.5 GiB

    // Measure exact total size of a model/draft artifact (single file, directory of .gguf, or split shards)
    static uint64_t measure_artifact_bytes(const std::string& path) {
        if (path.empty()) return 0;
        namespace fs = std::filesystem;
        std::error_code ec;
        uint64_t total = 0;
        auto safe_file_size = [](const fs::path& p) -> uint64_t {
            std::error_code sz_ec;
            const auto sz = fs::file_size(p, sz_ec);
            if (!sz_ec && sz != static_cast<uintmax_t>(-1)) {
                return static_cast<uint64_t>(sz);
            }
            return 0;
        };
        if (fs::is_directory(path, ec) && !ec) {
            for (auto it = fs::directory_iterator(path, ec);
                 !ec && it != fs::directory_iterator();
                 it.increment(ec)) {
                std::error_code entry_ec;
                if (it->is_regular_file(entry_ec) && !entry_ec && it->path().extension() == ".gguf") {
                    total += safe_file_size(it->path());
                }
            }
            return total;
        }
        ec.clear();
        if (!fs::exists(path, ec) || ec) return 0;
        const size_t p = path.rfind("-of-");
        if (p != std::string::npos && p >= 6 && path[p - 6] == '-') {
            const std::string prefix = path.substr(0, p - 5);
            const std::string suffix = path.substr(p);
            const int n = std::atoi(path.substr(p + 4, 5).c_str());
            if (n > 0 && n <= 1024) {
                for (int i = 1; i <= n; ++i) {
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "%05d", i);
                    const std::string cand = prefix + buf + suffix;
                    std::error_code cand_ec;
                    if (fs::exists(cand, cand_ec) && !cand_ec) {
                        total += safe_file_size(cand);
                    }
                }
                if (total > 0) return total;
            }
        }
        return safe_file_size(path);
    }

    // Query physical Total & Available RAM in bytes from the OS
    static bool query_system_ram(uint64_t& total_bytes, uint64_t& avail_bytes) {
        total_bytes = 0;
        avail_bytes = 0;
#if defined(__APPLE__)
        uint64_t memsize = 0;
        size_t len = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
            total_bytes = memsize;
        }
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm), &cnt) == KERN_SUCCESS) {
            const uint64_t page_sz = static_cast<uint64_t>(vm_page_size);
            const uint64_t avail_pages = static_cast<uint64_t>(vm.free_count) +
                                         static_cast<uint64_t>(vm.inactive_count);
            avail_bytes = avail_pages * page_sz;
            if (total_bytes > 0 && avail_bytes > total_bytes) avail_bytes = total_bytes;
            return total_bytes > 0;
        }
        return false;
#elif defined(__linux__)
        std::ifstream ifs("/proc/meminfo");
        if (!ifs) return false;
        uint64_t mem_total_kb = 0, mem_avail_kb = 0;
        uint64_t mem_free_kb = 0, buffers_kb = 0, cached_kb = 0;
        bool saw_avail = false;
        std::string line;
        while (std::getline(ifs, line)) {
            unsigned long long val = 0;
            if (std::sscanf(line.c_str(), "MemTotal: %llu kB", &val) == 1) {
                mem_total_kb = static_cast<uint64_t>(val);
            } else if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &val) == 1) {
                mem_avail_kb = static_cast<uint64_t>(val);
                saw_avail = true;
            } else if (std::sscanf(line.c_str(), "MemFree: %llu kB", &val) == 1) {
                mem_free_kb = static_cast<uint64_t>(val);
            } else if (std::sscanf(line.c_str(), "Buffers: %llu kB", &val) == 1) {
                buffers_kb = static_cast<uint64_t>(val);
            } else if (std::sscanf(line.c_str(), "Cached: %llu kB", &val) == 1) {
                cached_kb = static_cast<uint64_t>(val);
            }
        }
        total_bytes = mem_total_kb * 1024ULL;
        avail_bytes = (saw_avail ? mem_avail_kb : (mem_free_kb + buffers_kb + cached_kb)) * 1024ULL;
        return total_bytes > 0;
#elif defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
            avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
            return total_bytes > 0;
        }
        return false;
#else
        return false;
#endif
    }

    // Enumerate top-N RAM-consuming processes, aggregated by process name
    static std::vector<ProcessRamEntry> top_ram_processes(size_t top_n = 5) {
        std::unordered_map<std::string, ProcessRamEntry> agg;
        auto add_sample = [&](const std::string& raw_name, uint64_t rss) {
            if (raw_name.empty() || rss == 0) return;
            auto& e = agg[raw_name];
            if (e.name.empty()) e.name = raw_name;
            e.rss_bytes += rss;
            e.proc_count += 1;
        };

#if defined(__APPLE__)
        const int bytes_needed = proc_listpids(PROC_ALL_PIDS, 0, nullptr, 0);
        if (bytes_needed > 0) {
            const size_t cap = static_cast<size_t>(bytes_needed) / sizeof(pid_t) + 64;
            std::vector<pid_t> pids(cap, 0);
            const int bytes_got = proc_listpids(PROC_ALL_PIDS, 0, pids.data(),
                                                static_cast<int>(pids.size() * sizeof(pid_t)));
            const size_t count = (bytes_got > 0) ? (static_cast<size_t>(bytes_got) / sizeof(pid_t)) : 0;
            for (size_t i = 0; i < count; ++i) {
                const pid_t pid = pids[i];
                if (pid <= 0) continue;
                struct proc_taskinfo ti{};
                const int r = proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &ti, static_cast<int>(sizeof(ti)));
                if (r != static_cast<int>(sizeof(ti)) || ti.pti_resident_size == 0) continue;
                char nm[256] = {};
                if (proc_name(pid, nm, static_cast<uint32_t>(sizeof(nm))) <= 0 || nm[0] == '\0') {
                    char pathbuf[PROC_PIDPATHINFO_MAXSIZE] = {};
                    if (proc_pidpath(pid, pathbuf, static_cast<uint32_t>(sizeof(pathbuf))) > 0) {
                        const char* base = std::strrchr(pathbuf, '/');
                        std::snprintf(nm, sizeof(nm), "%s", base ? (base + 1) : pathbuf);
                    }
                }
                if (nm[0] != '\0') {
                    add_sample(nm, static_cast<uint64_t>(ti.pti_resident_size));
                }
            }
        }
#elif defined(__linux__)
        namespace fs = std::filesystem;
        std::error_code ec;
        for (auto it = fs::directory_iterator("/proc", ec);
             !ec && it != fs::directory_iterator();
             it.increment(ec)) {
            std::error_code entry_ec;
            if (!it->is_directory(entry_ec) || entry_ec) continue;
            const std::string fn = it->path().filename().string();
            if (fn.empty() || !std::all_of(fn.begin(), fn.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
                continue;
            }
            std::ifstream st(it->path() / "status");
            if (!st) continue;
            std::string name;
            uint64_t rss_kb = 0;
            std::string line;
            while (std::getline(st, line)) {
                if (line.rfind("Name:", 0) == 0) {
                    size_t p = 5;
                    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
                    name = line.substr(p);
                } else if (line.rfind("VmRSS:", 0) == 0) {
                    unsigned long long kb = 0;
                    if (std::sscanf(line.c_str() + 6, " %llu", &kb) == 1) {
                        rss_kb = static_cast<uint64_t>(kb);
                    }
                }
                if (!name.empty() && rss_kb > 0) break;
            }
            if (!name.empty() && rss_kb > 0) {
                add_sample(name, rss_kb * 1024ULL);
            }
        }
#elif defined(_WIN32)
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if (snap != INVALID_HANDLE_VALUE) {
            PROCESSENTRY32W pe{};
            pe.dwSize = sizeof(pe);
            if (Process32FirstW(snap, &pe)) {
                do {
                    HANDLE hp = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
                                            FALSE, pe.th32ProcessID);
                    if (hp) {
                        PROCESS_MEMORY_COUNTERS pmc{};
                        if (GetProcessMemoryInfo(hp, &pmc, sizeof(pmc))) {
                            char u8name[MAX_PATH * 3] = {};
                            const int n = WideCharToMultiByte(
                                CP_UTF8, 0, pe.szExeFile, -1,
                                u8name, static_cast<int>(sizeof(u8name)), nullptr, nullptr);
                            if (n > 1) {
                                add_sample(u8name, static_cast<uint64_t>(pmc.WorkingSetSize));
                            }
                        }
                        CloseHandle(hp);
                    }
                } while (Process32NextW(snap, &pe));
            }
            CloseHandle(snap);
        }
#endif

        std::vector<ProcessRamEntry> out;
        out.reserve(agg.size());
        for (auto& kv : agg) out.push_back(std::move(kv.second));
        std::sort(out.begin(), out.end(), [](const ProcessRamEntry& a, const ProcessRamEntry& b) {
            if (a.rss_bytes != b.rss_bytes) return a.rss_bytes > b.rss_bytes;
            return a.name < b.name;
        });
        if (out.size() > top_n) out.resize(top_n);
        return out;
    }

    // Evaluate available physical RAM against model + draft + headroom without printing
    static MemoryPreflightReport check(const std::string& model_path,
                                       const std::string& draft_path = "",
                                       uint64_t headroom_bytes = kDefaultHeadroomBytes,
                                       uint64_t avail_override_bytes = 0) {
        MemoryPreflightReport r;
        r.model_bytes    = measure_artifact_bytes(model_path);
        r.draft_bytes    = measure_artifact_bytes(draft_path);
        r.headroom_bytes = headroom_bytes;
        r.needed_bytes   = r.model_bytes + r.draft_bytes + r.headroom_bytes;

        if (avail_override_bytes > 0) {
            r.probe_supported = true;
            r.avail_ram_bytes = avail_override_bytes;
            r.total_ram_bytes = avail_override_bytes;
        } else {
            r.probe_supported = query_system_ram(r.total_ram_bytes, r.avail_ram_bytes);
        }

        if (r.probe_supported && r.model_bytes > 0 && r.avail_ram_bytes < r.needed_bytes) {
            r.ok = false;
            r.top_processes = top_ram_processes(5);
        } else {
            r.ok = true;
        }
        return r;
    }

    // Check available physical RAM and emit a human-readable warning + top 5 RAM hogs if low
    static MemoryPreflightReport check_and_warn(const std::string& model_path,
                                                const std::string& draft_path = "",
                                                uint64_t headroom_bytes = kDefaultHeadroomBytes) {
        MemoryPreflightReport r = check(model_path, draft_path, headroom_bytes);
        if (!r.ok) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            const double avail_gb = static_cast<double>(r.avail_ram_bytes) / kGiB;
            const double total_gb = static_cast<double>(r.total_ram_bytes) / kGiB;
            const double model_gb = static_cast<double>(r.model_bytes) / kGiB;
            const double draft_gb = static_cast<double>(r.draft_bytes) / kGiB;
            const double need_gb  = static_cast<double>(r.needed_bytes) / kGiB;
            const double short_gb = static_cast<double>(r.needed_bytes - r.avail_ram_bytes) / kGiB;

            std::fprintf(stderr,
                         "\n[OROCHI-CPU RAM WARNING] Low available physical RAM — risk of disk swap!\n"
                         "  Available RAM : %.2f GiB (of %.2f GiB total)\n"
                         "  Required RAM  : %.2f GiB (model %.2f GiB + draft %.2f GiB + %.2f GiB headroom)\n"
                         "  Shortfall     : %.2f GiB\n",
                         avail_gb, total_gb, need_gb, model_gb, draft_gb,
                         static_cast<double>(r.headroom_bytes) / kGiB, short_gb);
            if (!r.top_processes.empty()) {
                std::fprintf(stderr, "  Top RAM processes you can close to free memory:\n");
                for (size_t i = 0; i < r.top_processes.size(); ++i) {
                    const auto& p = r.top_processes[i];
                    std::fprintf(stderr, "    %zu. %-28s %6.2f GiB (%d proc%s)\n",
                                 i + 1, p.name.c_str(),
                                 static_cast<double>(p.rss_bytes) / kGiB,
                                 p.proc_count, (p.proc_count == 1) ? "" : "s");
                }
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        return r;
    }
};

} // namespace orochi::cpu_moe
