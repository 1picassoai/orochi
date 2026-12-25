#pragma once
// session_coordinator.hpp — MOLOCH Clean Layered Virtual Actor Session Coordinator
// Owns real in-memory WorkspaceState (file map) + typed Student -> Compiler -> Teacher -> Targeted-File-Rectify loop.
// Zero HTTP/socket/UI dependencies. Zero third-party branding.

#include "actor_fabric.hpp"
#include "compiler_actor.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace orochi::moloch {

struct RepeatLoopGuard {
    std::string buf;
    std::vector<std::string> recent_lines;
    size_t scan_pos = 0;

    bool feed(const std::string& piece) {
        buf += piece;
        if (buf.size() > 65536) {
            size_t drop = buf.size() - 32768;
            buf.erase(0, drop);
            scan_pos = (scan_pos > drop) ? (scan_pos - drop) : 0;
        }
        size_t nl;
        while ((nl = buf.find('\n', scan_pos)) != std::string::npos) {
            std::string line = buf.substr(scan_pos, nl - scan_pos);
            scan_pos = nl + 1;
            size_t a = line.find_first_not_of(" \t\r");
            if (a != std::string::npos) {
                size_t b = line.find_last_not_of(" \t\r");
                std::string t = line.substr(a, b - a + 1);
                if (t.size() >= 24) {
                    recent_lines.push_back(t);
                    if (recent_lines.size() > 28) recent_lines.erase(recent_lines.begin());
                    int same = 0;
                    for (const auto& prev : recent_lines) if (prev == t) ++same;
                    if (same >= 6) return true;
                }
            }
        }
        for (size_t blen : {size_t(120), size_t(200), size_t(320)}) {
            if (buf.size() >= blen * 3) {
                size_t n = buf.size();
                if (buf.compare(n - blen, blen, buf, n - blen * 2, blen) == 0 &&
                    buf.compare(n - blen, blen, buf, n - blen * 3, blen) == 0) {
                    return true;
                }
            }
        }
        return false;
    }
};

struct WorkspaceState {
    std::vector<ExtractedFile> files;

    bool empty() const { return files.empty(); }

    void replace_all(std::vector<ExtractedFile> fresh) {
        files = std::move(fresh);
    }

    // Merge updated files into the workspace without clobbering untouched passing files.
    // Matches by exact relative path first, then unique basename fallback.
    void merge(const std::vector<ExtractedFile>& updates) {
        for (const auto& u : updates) {
            if (u.path.empty() || compiler_detail::trim(u.content).empty()) continue;
            bool matched = false;
            for (auto& cur : files) {
                if (cur.path == u.path) {
                    cur.content = u.content;
                    if (!u.lang.empty()) cur.lang = u.lang;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                std::string ubase = std::filesystem::path(u.path).filename().string();
                int base_idx = -1, base_hits = 0;
                for (size_t i = 0; i < files.size(); ++i) {
                    if (std::filesystem::path(files[i].path).filename().string() == ubase) {
                        base_idx = (int)i;
                        ++base_hits;
                    }
                }
                if (base_hits == 1 && base_idx >= 0) {
                    files[(size_t)base_idx].content = u.content;
                    if (!u.lang.empty()) files[(size_t)base_idx].lang = u.lang;
                    matched = true;
                }
            }
            if (!matched) {
                files.push_back(u);
            }
        }
    }

    static std::string fence_lang_for(const ExtractedFile& ef) {
        if (!ef.lang.empty()) return ef.lang;
        std::string ext = compiler_detail::extension_lower(ef.path);
        if (ext == "hpp" || ext == "cpp" || ext == "cc" || ext == "cxx" || ext == "hh" || ext == "h") return "cpp";
        if (ext == "py") return "python";
        if (ext == "rs") return "rust";
        if (ext == "go") return "go";
        if (ext == "js" || ext == "mjs") return "javascript";
        if (ext == "ts" || ext == "tsx") return "typescript";
        return ext;
    }

    std::string render_markdown() const {
        std::ostringstream oss;
        for (size_t i = 0; i < files.size(); ++i) {
            if (i > 0) oss << "\n";
            oss << "### `" << files[i].path << "`\n```" << fence_lang_for(files[i]) << "\n"
                << files[i].content;
            if (!files[i].content.empty() && files[i].content.back() != '\n') oss << "\n";
            oss << "```\n";
        }
        return oss.str();
    }

    // Build a focused context showing read-only headers plus ONLY the failing files.
    std::string render_targeted_context(const std::vector<std::string>& failing_paths) const {
        std::unordered_set<std::string> fail_set(failing_paths.begin(), failing_paths.end());
        std::ostringstream oss;

        bool any_ro = false;
        for (const auto& ef : files) {
            if (fail_set.count(ef.path)) continue;
            std::string ext = compiler_detail::extension_lower(ef.path);
            if (ext == "hpp" || ext == "h" || ext == "hh" || ext == "hxx") {
                if (!any_ro) {
                    oss << "Read-only passing header(s) (DO NOT rewrite these — match their exact types & signatures):\n\n";
                    any_ro = true;
                }
                oss << "### `" << ef.path << "` (PASSING - DO NOT MODIFY)\n```" << fence_lang_for(ef) << "\n"
                    << ef.content;
                if (!ef.content.empty() && ef.content.back() != '\n') oss << "\n";
                oss << "```\n\n";
            }
        }

        oss << "Failing file(s) to fix:\n\n";
        for (const auto& ef : files) {
            if (!fail_set.count(ef.path)) continue;
            oss << "### `" << ef.path << "`\n```" << fence_lang_for(ef) << "\n"
                << ef.content;
            if (!ef.content.empty() && ef.content.back() != '\n') oss << "\n";
            oss << "```\n\n";
        }
        return oss.str();
    }
};

struct SessionResult {
    std::string final_text;
    CompileReport report;
    std::string teacher_review;
    double student_tps = 0.0;
    int total_tokens = 0;
};

struct SessionHooks {
    using MsgList = std::vector<std::pair<std::string, std::string>>;
    using PieceCb = std::function<bool(const std::string&, int, double)>;
    using PfCb    = std::function<bool(int, int)>;

    std::string student_label;
    std::function<std::string(const MsgList&, bool)> student_format;
    std::function<void(float)> student_set_temp;
    std::function<std::string(const std::string&, int, PieceCb, PfCb, double&, double&, int&, int*, bool*)> student_gen;

    std::function<std::string(const MsgList&, bool)> teacher_format;
    std::function<void(float)> teacher_set_temp;
    std::function<std::string(const std::string&, int, PieceCb, PfCb, double&, double&, int&, int*, bool*)> teacher_gen;

    std::function<std::string(const std::string&)> strip_think;
    std::function<void(const std::string&)> on_phase;
    std::function<void(const std::string&, int, double)> on_replace_text;
    std::function<void(const std::string&, int, double)> on_stream_piece;
    std::function<void(int, int)> on_progress;
    std::atomic<bool>* cancel_req = nullptr;
};

namespace session_detail {

inline std::string build_teacher_review_prompt(const std::string& orig_user_prompt,
                                               const WorkspaceState& ws,
                                               const std::string& raw_code,
                                               const CompileReport& rep) {
    std::string code_snip = ws.empty() ? raw_code : ws.render_markdown();
    if (code_snip.size() > 6500) {
        code_snip = code_snip.substr(0, 3200) + "\n...[middle omitted for fast review]...\n" +
                    code_snip.substr(code_snip.size() - 3200);
    }
    std::string p;
    p.reserve(orig_user_prompt.size() + code_snip.size() + rep.diagnostics.size() + 1024);
    p += "You are BigBrain (763B Teacher) reviewing code written by TinyBrain (fast Student coder) plus real CompilerActor verification results.\n";
    p += "Be concise (under 180 words). Do NOT rewrite the codebase — ONLY tell the Student what is right, what is wrong, and concrete fixes.\n\n";
    p += "Original User Request:\n" + compiler_detail::truncate_diagnostics(orig_user_prompt, 1400) + "\n\n";
    p += "CompilerActor Result:\n";
    p += "- Compiler: " + (rep.compiler.empty() ? std::string("none") : rep.compiler) + "\n";
    p += "- Compile exit: " + std::to_string(rep.compile_exit) + "\n";
    p += "- Run exit: " + std::to_string(rep.run_exit) + "\n";
    p += "- Verified: " + std::string(rep.verified ? "PASS" : "FAIL") + "\n";
    if (!rep.diagnostics.empty()) {
        p += "- Diagnostics:\n" + rep.diagnostics + "\n";
    }
    p += "\nStudent Workspace:\n" + code_snip + "\n\n";
    p += "Respond in this exact compact format:\n";
    p += "RIGHT: <1-2 bullets on what is right>\n";
    p += "WRONG: <exact compiler/runtime/spec bugs, or None>\n";
    p += "FIX: <concrete targeted fixes, or None>\n";
    p += "VERDICT: PASS or FIX\n";
    return p;
}

inline bool teacher_wants_fix(const std::string& review) {
    std::string up = review;
    for (char& c : up) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    size_t vp = up.rfind("VERDICT:");
    if (vp != std::string::npos) {
        std::string tail = up.substr(vp + 8, 24);
        if (tail.find("FIX") != std::string::npos) return true;
        if (tail.find("PASS") != std::string::npos) return false;
    }
    return false;
}

inline std::string build_teacher_guided_rectify_prompt(const std::string& orig_user_prompt,
                                                       const WorkspaceState& ws,
                                                       const CompileReport& rep,
                                                       const std::string& teacher_review) {
    std::string p = build_repair_prompt(orig_user_prompt, ws.render_markdown(), rep);
    if (!teacher_review.empty()) {
        p += "\nBigBrain (763B Teacher) Review:\n" + teacher_review + "\n";
    }
    p += "\nOutput complete, clean, runnable files with exact markdown filename headers (`### path/to/file.ext`) and zero repeated blocks or placeholders.\n";
    return p;
}

inline std::string build_targeted_file_fix_prompt(const WorkspaceState& ws,
                                                  const std::vector<std::string>& failing_paths,
                                                  const CompileReport& rep) {
    std::ostringstream oss;
    oss << "CompilerActor verification failed (" << rep.compiler
        << ", compile_exit=" << rep.compile_exit
        << ", run_exit=" << rep.run_exit << ").\n\n";
    oss << "Exact errors to fix:\n```\n"
        << compiler_detail::extract_key_error_lines(rep.diagnostics, 1400)
        << "\n```\n\n";
    oss << ws.render_targeted_context(failing_paths);
    oss << "STRICT RULES:\n"
        << "1. Output ONLY the corrected failing file(s): ";
    for (size_t i = 0; i < failing_paths.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << "`" << failing_paths[i] << "`";
    }
    oss << ".\n"
        << "2. Do NOT rewrite passing headers or untouched files.\n"
        << "3. Match the exact class names, method signatures, and return types in the read-only headers.\n"
        << "4. Use exact markdown filename heading (`### " << failing_paths.front()
        << "`) before each fenced code block. Zero placeholders, zero prose.\n";
    return oss.str();
}

} // namespace session_detail

inline SessionResult run_student_teacher_session(
    ActorFabric& fabric,
    const SessionHooks& H,
    const SessionHooks::MsgList& msgs,
    const std::string& orig_user_prompt,
    float req_temp,
    int max_tokens) {

    SessionResult res;
    auto is_cancelled = [&]() { return H.cancel_req && H.cancel_req->load(); };

    // STEP 1: TinyBrain (Fast Student SLM) codes first
    H.student_set_temp(req_temp);
    std::string student_fprompt = H.student_format(msgs, false);
    int student_mt = std::min(max_tokens, 6144);
    double pf_tps = 0, dec_tps = 0;
    int gtok = 0, ptok = 0;
    std::string raw_pass1;
    RepeatLoopGuard guard1;

    fabric.dispatch_turn(ActorKind::TinyBrain, "code_first", H.student_label, [&]() {
        raw_pass1 = H.student_gen(student_fprompt, student_mt,
            [&](const std::string& piece, int tc, double live_tps) -> bool {
                bool looped = guard1.feed(piece);
                H.on_stream_piece(piece, tc, live_tps);
                return !is_cancelled() && !looped;
            },
            [&](int pfd, int pft) -> bool {
                H.on_progress(pfd, pft);
                return !is_cancelled();
            }, pf_tps, dec_tps, gtok, &ptok, nullptr);
    });
    res.total_tokens = gtok;
    res.student_tps = dec_tps;
    res.final_text = raw_pass1;
    if (is_cancelled()) return res;

    // Parse initial output into a real structured WorkspaceState
    std::string clean_p1 = H.strip_think(raw_pass1);
    WorkspaceState ws;
    ws.replace_all(extract_code_files(clean_p1));

    // STEP 2: CompilerActor verifies workspace
    H.on_phase("verify");
    CompileReport rep = fabric.dispatch_turn(ActorKind::Compiler, "verify", "pass 1", [&]() {
        return ws.empty() ? verify_code_output(clean_p1, 6) : verify_workspace_files(ws.files, 6);
    });
    res.report = rep;
    if (!rep.has_code || is_cancelled()) return res;

    // STEP 3: BigBrain (763B Teacher) reviews WorkspaceState + CompilerReport (fresh message)
    H.on_phase("review");
    SessionHooks::MsgList tmsgs = {
        {"system", "You are BigBrain (763B Teacher) inside MOLOCH AI-on-SoC. Give sharp, concise code reviews telling the fast Student Actor exactly what is right, what is wrong, and what to fix."},
        {"user", session_detail::build_teacher_review_prompt(orig_user_prompt, ws, clean_p1, rep)}
    };
    std::string tprompt = H.teacher_format(tmsgs, false);
    H.teacher_set_temp(0.15f);
    double t_pf = 0, t_dec = 0; int t_gtok = 0, t_ptok = 0;
    RepeatLoopGuard t_guard;
    std::string raw_review = fabric.dispatch_turn(ActorKind::BigBrain, "teacher_review", "763B critique", [&]() {
        return H.teacher_gen(tprompt, 320,
            [&](const std::string& p, int tc, double) -> bool {
                H.on_progress(tc, 320);
                return !is_cancelled() && !t_guard.feed(p);
            },
            [&](int pfd, int pft) -> bool {
                H.on_progress(pfd, pft);
                return !is_cancelled();
            }, t_pf, t_dec, t_gtok, &t_ptok, nullptr);
    });
    res.teacher_review = H.strip_think(raw_review);
    if (is_cancelled()) return res;

    // STEP 4: Teacher-guided Student rectify pass (ONLY once, using TeacherReview + current CompileReport)
    const bool need_teacher_pass = (!rep.verified || session_detail::teacher_wants_fix(res.teacher_review));
    WorkspaceState best_ws = ws;
    CompileReport best_rep = rep;

    if (need_teacher_pass && !is_cancelled()) {
        H.on_phase("repair");
        SessionHooks::MsgList rmsgs = {
            {"system", "You are TinyBrain (Student Actor) inside MOLOCH AI-on-SoC. Apply the CompilerActor and BigBrain Teacher fixes cleanly. Output complete, valid, runnable files with exact markdown filename headers and zero placeholders."},
            {"user", session_detail::build_teacher_guided_rectify_prompt(orig_user_prompt, ws, rep, res.teacher_review)}
        };
        std::string rprompt = H.student_format(rmsgs, false);
        H.student_set_temp(std::max(0.15f, req_temp));
        std::string rect_raw;
        bool first_piece = true;
        double r_pf = 0, r_dec = 0; int r_gtok = 0, r_ptok = 0;
        int base_tok = res.total_tokens;
        RepeatLoopGuard r_guard;

        fabric.dispatch_turn(ActorKind::TinyBrain, "rectify", "teacher_guided", [&]() {
            rect_raw = H.student_gen(rprompt, student_mt,
                [&](const std::string& piece, int tc, double live_tps) -> bool {
                    bool looped = r_guard.feed(piece);
                    if (first_piece) { H.on_replace_text(piece, base_tok + tc, live_tps); first_piece = false; }
                    else             { H.on_stream_piece(piece, base_tok + tc, live_tps); }
                    return !is_cancelled() && !looped;
                },
                [&](int, int) -> bool { return !is_cancelled(); },
                r_pf, r_dec, r_gtok, &r_ptok, nullptr);
        });
        res.total_tokens += r_gtok;
        if (r_dec > 0.0) res.student_tps = r_dec;

        if (!is_cancelled() && !rect_raw.empty()) {
            auto updated = extract_code_files(H.strip_think(rect_raw));
            if (!updated.empty()) {
                WorkspaceState cand_ws = ws;
                cand_ws.merge(updated);
                H.on_phase("verify");
                CompileReport rep2 = fabric.dispatch_turn(ActorKind::Compiler, "verify", "post-teacher-rectify", [&]() {
                    return verify_workspace_files(cand_ws.files, 6);
                });
                if (rep2.verified) {
                    rep2.repaired = true;
                    ws = std::move(cand_ws);
                    best_ws = ws;
                    best_rep = rep2;
                    rep = std::move(rep2);
                } else if (!best_rep.verified && rep2.has_code) {
                    ws = std::move(cand_ws);
                    best_ws = ws;
                    best_rep = rep2;
                    rep = std::move(rep2);
                }
            }
        }
    }

    // STEP 5: Surgical Compiler-Guided Targeted File Fix turns (up to 3 fast passes)
    // Strictly keyed to CURRENT WorkspaceState + CURRENT CompileReport (ZERO stale TeacherReview!).
    for (int spass = 1; !rep.verified && spass <= 3 && !is_cancelled(); ++spass) {
        auto failing_files = identify_failing_files(rep);
        const bool is_subset = (!failing_files.empty() && failing_files.size() < ws.files.size());

        H.on_phase("repair");
        std::string fix_prompt = is_subset
            ? session_detail::build_targeted_file_fix_prompt(ws, failing_files, rep)
            : build_repair_prompt(orig_user_prompt, ws.render_markdown(), rep);

        SessionHooks::MsgList fmsgs = {
            {"system", is_subset
                ? "You are TinyBrain (Student Actor) inside MOLOCH AI-on-SoC. Fix ONLY the failing file(s) so g++/compiler exits 0 and all tests pass. Match the read-only headers exactly. Output ONLY the fixed file(s) with exact markdown filename headers."
                : "You are TinyBrain (Student Actor) inside MOLOCH AI-on-SoC. Fix every compiler and runtime error cleanly. Output complete, valid, runnable files with exact markdown filename headers and zero placeholders."},
            {"user", fix_prompt}
        };
        std::string fprompt = H.student_format(fmsgs, false);
        H.student_set_temp(std::max(0.15f, req_temp));
        std::string fix_raw;
        double f_pf = 0, f_dec = 0; int f_gtok = 0, f_ptok = 0;
        int base_tok = res.total_tokens;
        RepeatLoopGuard f_guard;
        std::string detail = (is_subset ? ("targeted_file:" + failing_files.front() + " ") : "compiler_fix ") +
                             std::to_string(spass) + "/3";

        int fix_mt = is_subset ? std::min(max_tokens, 3072) : student_mt;
        fabric.dispatch_turn(ActorKind::TinyBrain, "rectify", detail, [&]() {
            fix_raw = H.student_gen(fprompt, fix_mt,
                [&](const std::string& piece, int tc, double live_tps) -> bool {
                    bool looped = f_guard.feed(piece);
                    // Keep full workspace clean on screen during targeted file patch; update token/speed live
                    H.on_progress(tc, fix_mt);
                    if (!is_subset) {
                        if (tc == 1) H.on_replace_text(piece, base_tok + tc, live_tps);
                        else         H.on_stream_piece(piece, base_tok + tc, live_tps);
                    }
                    return !is_cancelled() && !looped;
                },
                [&](int, int) -> bool { return !is_cancelled(); },
                f_pf, f_dec, f_gtok, &f_ptok, nullptr);
        });
        res.total_tokens += f_gtok;
        if (f_dec > 0.0) res.student_tps = f_dec;
        if (is_cancelled() || fix_raw.empty()) break;

        auto patch_files = extract_code_files(H.strip_think(fix_raw));
        // If Student returned a single unnamed fenced block during a single-file targeted fix, bind it cleanly to that target path!
        if (is_subset && failing_files.size() == 1 && patch_files.size() == 1) {
            std::string fbase = std::filesystem::path(failing_files[0]).filename().string();
            std::string pbase = std::filesystem::path(patch_files[0].path).filename().string();
            if (pbase != fbase && patch_files[0].path.rfind("main.", 0) == 0) {
                patch_files[0].path = failing_files[0];
            }
        }
        if (patch_files.empty()) continue;

        WorkspaceState cand_ws = ws;
        cand_ws.merge(patch_files);

        H.on_phase("verify");
        CompileReport rep_next = fabric.dispatch_turn(ActorKind::Compiler, "verify", "post-fix " + std::to_string(spass), [&]() {
            return verify_workspace_files(cand_ws.files, 6);
        });
        if (rep_next.verified) {
            rep_next.repaired = true;
            ws = std::move(cand_ws);
            best_ws = ws;
            best_rep = rep_next;
            rep = std::move(rep_next);
            break;
        }
        if (rep_next.has_code) {
            ws = std::move(cand_ws);
            best_ws = ws;
            best_rep = rep_next;
            rep = std::move(rep_next);
        }
    }

    res.report = best_rep;
    if (!best_ws.empty() && (best_rep.repaired || need_teacher_pass)) {
        res.final_text = best_ws.render_markdown();
        H.on_replace_text(res.final_text, res.total_tokens, res.student_tps);
    }
    return res;
}

} // namespace orochi::moloch
