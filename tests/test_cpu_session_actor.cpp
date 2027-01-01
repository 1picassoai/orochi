// test_cpu_session_actor.cpp — Unit tests for Virtual Actor Session Supervisor
// Verifies FIFO, LRU, custom ISessionEvictionPolicy DI injection, O(1) passivation/reactivation,
// persistent discovered-token FIFO ring retention, and opaque ISpecSlotState preservation!
#include "engine/cpu_session_actor.hpp"

#include <cassert>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace orochi::cpu_moe;

struct FakeSpecState final : public ISpecSlotState {
    int last_pos = -1;
    std::vector<float> anchor_hidden;
    int* destroy_counter = nullptr;

    FakeSpecState(int p, std::vector<float> h, int* dc = nullptr)
        : last_pos(p), anchor_hidden(std::move(h)), destroy_counter(dc) {}

    ~FakeSpecState() override {
        if (destroy_counter) ++(*destroy_counter);
    }

    void reset() override {
        last_pos = -1;
        anchor_hidden.clear();
    }
};

// Custom DI eviction policy: evict session with the FEWEST synced_tokens first!
class SmallestContextEvictionPolicy final : public ISessionEvictionPolicy {
public:
    const char* name() const override { return "smallest_ctx"; }
    SessionEvictionPolicy id() const override { return SessionEvictionPolicy::LRU; }
    uint64_t eviction_score(const SessionEvictionKeyInput& in) const override {
        return static_cast<uint64_t>(in.synced_tokens);
    }
};

struct FakeSlot {
    int slot_id = 0;
    std::string session_id;
    uint64_t created_seq = 0;
    uint64_t last_active_ms = 0;
    std::vector<TieredKvLayerCache> kv_layers;
    std::vector<float> dn_ssm_state;
    std::vector<float> dn_conv_state;
    RecurrentSnapshot auto_base_snap;
    std::vector<CpuMoeEngine::DnReplayStep> dn_replay_log;
    size_t dn_replay_len = 0;
    bool dn_save_pending = false;
    int cur_pos = 0;
    std::vector<int32_t> synced_tokens;
    std::string synced_prefix_text;
    std::vector<float> last_logits;
    std::vector<int32_t> discovered_tokens;
    std::unique_ptr<ISpecSlotState> spec_state;
    bool allocated = false;
    bool attached = false;
    bool in_use = false;
};

static void test_fifo_lru_and_spec_state_preservation() {
    CpuSessionActorSupervisor sup;
    sup.configure(SessionEvictionPolicy::FIFO, /*max_warm_actors=*/2, /*max_discovered_tokens=*/512);

    std::vector<FakeSlot> slots(2);
    slots[0].slot_id = 0;
    slots[1].slot_id = 1;

    int spec_a_destroyed = 0;
    int spec_b_destroyed = 0;

    // Activate Session A (seq 1) with opaque ISpecSlotState and Session B (seq 2)
    slots[0].allocated = true;
    slots[0].session_id = "sess-A";
    slots[0].created_seq = sup.next_discovery_seq(); // 1
    slots[0].last_active_ms = 5000; // More recently used than B!
    slots[0].cur_pos = 42;
    slots[0].synced_tokens = {10, 20, 30};
    slots[0].last_logits = {0.1f, 0.9f};
    slots[0].spec_state = std::make_unique<FakeSpecState>(41, std::vector<float>{1.25f, -2.5f, 3.75f}, &spec_a_destroyed);
    const ISpecSlotState* raw_spec_a = slots[0].spec_state.get();
    int32_t a_disc[] = {10, 20, 30, 99, 100};
    sup.append_discovered_tokens(slots[0].discovered_tokens, a_disc, 5);

    slots[1].allocated = true;
    slots[1].session_id = "sess-B";
    slots[1].created_seq = sup.next_discovery_seq(); // 2
    slots[1].last_active_ms = 1000; // Older timestamp than A!
    slots[1].cur_pos = 15;
    slots[1].synced_tokens = {40, 50};
    slots[1].spec_state = std::make_unique<FakeSpecState>(14, std::vector<float>{9.0f}, &spec_b_destroyed);

    // Under FIFO, oldest discovered (sess-A, seq=1) MUST be selected even though last_active_ms is newer!
    int evict_fifo = sup.select_evict_slot(slots);
    assert(evict_fifo == 0);

    // Passivate sess-A into WARM pool -> O(1) moves spec_state without destroying it!
    assert(sup.passivate_slot(slots[0]));
    assert(!slots[0].allocated);
    assert(slots[0].session_id.empty());
    assert(slots[0].spec_state == nullptr);
    assert(spec_a_destroyed == 0);
    assert(sup.has_warm_actor("sess-A"));
    assert(sup.warm_count() == 1);

    // Slot 0 now hosts sess-C (seq 3)
    slots[0].allocated = true;
    slots[0].session_id = "sess-C";
    slots[0].created_seq = sup.next_discovery_seq(); // 3
    slots[0].last_active_ms = 6000;
    slots[0].cur_pos = 8;
    slots[0].synced_tokens = {70, 80};

    // Next FIFO victim between sess-B (seq 2) and sess-C (seq 3) MUST be sess-B (slot 1)!
    assert(sup.select_evict_slot(slots) == 1);
    assert(sup.passivate_slot(slots[1]));
    assert(slots[1].spec_state == nullptr);
    assert(spec_b_destroyed == 0);
    assert(sup.warm_count() == 2);

    // Reactivate sess-A into slot 1 -> MUST recover exact cur_pos, synced_tokens, last_logits,
    // discovered_tokens, original created_seq=1, AND the EXACT O(1) moved spec_state pointer + payload!
    assert(sup.try_reactivate_into_slot("sess-A", slots[1]));
    assert(slots[1].allocated);
    assert(slots[1].session_id == "sess-A");
    assert(slots[1].created_seq == 1);
    assert(slots[1].cur_pos == 42);
    assert(slots[1].synced_tokens.size() == 3 && slots[1].synced_tokens[2] == 30);
    assert(slots[1].discovered_tokens.size() == 5 && slots[1].discovered_tokens[4] == 100);
    assert(slots[1].last_logits.size() == 2 && slots[1].last_logits[1] == 0.9f);
    assert(slots[1].spec_state.get() == raw_spec_a);
    {
        // -fno-rtti safe static_cast in test harness
        const auto* st = static_cast<const FakeSpecState*>(slots[1].spec_state.get());
        assert(st->last_pos == 41);
        assert(st->anchor_hidden.size() == 3 && st->anchor_hidden[0] == 1.25f && st->anchor_hidden[2] == 3.75f);
    }
    assert(!sup.has_warm_actor("sess-A"));
    assert(sup.warm_count() == 1);

    // Verify LRU switch picks smallest last_active_ms instead
    sup.set_policy(SessionEvictionPolicy::LRU);
    assert(std::string(sup.policy_name()) == "lru");
    slots[0].last_active_ms = 9000; // sess-C
    slots[1].last_active_ms = 2000; // sess-A
    assert(sup.select_evict_slot(slots) == 1);
    slots[1].last_active_ms = 9999;
    assert(sup.select_evict_slot(slots) == 0);

    // Verify warm pool FIFO eviction when exceeding max_warm_actors=2 (and clean spec_state destruction!)
    sup.set_policy(SessionEvictionPolicy::FIFO);
    assert(sup.passivate_slot(slots[1])); // sess-A (seq 1) -> warm now has {sess-B(2), sess-A(1)}
    assert(sup.warm_count() == 2);
    assert(spec_a_destroyed == 0);
    assert(sup.passivate_slot(slots[0])); // sess-C (seq 3) -> warm overflows, FIFO MUST evict sess-A (seq 1)!
    assert(sup.warm_count() == 2);
    assert(!sup.has_warm_actor("sess-A"));
    assert(spec_a_destroyed == 1); // Evicted actor's spec_state cleanly destroyed (zero leaks!)
    assert(sup.has_warm_actor("sess-B"));
    assert(sup.has_warm_actor("sess-C"));
    assert(sup.metrics(slots).evictions == 1);

    sup.clear_warm();
    assert(spec_b_destroyed == 1);
}

static void test_custom_eviction_policy_di() {
    // Inject custom SmallestContextEvictionPolicy via constructor DI!
    CpuSessionActorSupervisor sup(std::make_unique<SmallestContextEvictionPolicy>());
    sup.configure(std::make_unique<SmallestContextEvictionPolicy>(), /*max_warm_actors=*/2, /*max_discovered_tokens=*/512);
    assert(std::string(sup.policy_name()) == "smallest_ctx");

    std::vector<FakeSlot> slots(3);
    for (int i = 0; i < 3; ++i) {
        slots[(size_t)i].slot_id = i;
        slots[(size_t)i].allocated = true;
        slots[(size_t)i].created_seq = sup.next_discovery_seq();
    }
    // Slot 0: oldest seq=1, oldest ts=100, LARGE context (10 tokens)
    slots[0].session_id = "large-old";
    slots[0].last_active_ms = 100;
    slots[0].synced_tokens.assign(10, 1);
    slots[0].cur_pos = 10;

    // Slot 1: newest seq=2, newest ts=9000, SMALLEST context (2 tokens) -> MUST BE EVICTED!
    slots[1].session_id = "tiny-new";
    slots[1].last_active_ms = 9000;
    slots[1].synced_tokens.assign(2, 2);
    slots[1].cur_pos = 2;

    // Slot 2: middle seq=3, middle ts=5000, MEDIUM context (5 tokens)
    slots[2].session_id = "mid-ctx";
    slots[2].last_active_ms = 5000;
    slots[2].synced_tokens.assign(5, 3);
    slots[2].cur_pos = 5;

    // Neither FIFO (would pick slot 0) nor LRU (would pick slot 0) would choose slot 1;
    // custom DI policy MUST choose slot 1!
    assert(sup.select_evict_slot(slots) == 1);
    assert(sup.eviction_score(slots[1]) == 2);
    assert(sup.eviction_score(slots[0]) == 10);

    // JSON reports custom policy name
    const std::string js = sup.build_sessions_json(slots);
    assert(js.find("\"policy\":\"smallest_ctx\"") != std::string::npos);

    // Warm pool overflow also honors custom DI policy:
    // Passivate all 3 into max_warm_actors=2 -> tiny-new (2 tokens) MUST be evicted!
    assert(sup.passivate_slot(slots[0])); // large-old (10)
    assert(sup.passivate_slot(slots[1])); // tiny-new (2)
    assert(sup.passivate_slot(slots[2])); // mid-ctx (5) -> overflows, evicts tiny-new (2)!
    assert(sup.warm_count() == 2);
    assert(!sup.has_warm_actor("tiny-new"));
    assert(sup.has_warm_actor("large-old"));
    assert(sup.has_warm_actor("mid-ctx"));
}

static void test_discovered_token_fifo_ring() {
    CpuSessionActorSupervisor sup;
    sup.configure(SessionEvictionPolicy::FIFO, 4, /*max_discovered_tokens=*/256);
    std::vector<int32_t> bank;
    std::vector<int32_t> batch1(200), batch2(100);
    for (int i = 0; i < 200; ++i) batch1[(size_t)i] = i + 1;
    for (int i = 0; i < 100; ++i) batch2[(size_t)i] = 200 + i + 1;
    sup.append_discovered_tokens(bank, batch1.data(), batch1.size());
    assert(bank.size() == 200 && bank.front() == 1 && bank.back() == 200);
    // Adding 100 more overflows 256 -> oldest 44 tokens evicted FIFO!
    sup.append_discovered_tokens(bank, batch2.data(), batch2.size());
    assert(bank.size() == 256);
    assert(bank.front() == 45);
    assert(bank.back() == 300);
}

int main() {
    test_fifo_lru_and_spec_state_preservation();
    test_custom_eviction_policy_di();
    test_discovered_token_fifo_ring();
    std::printf("ALL test_cpu_session_actor TESTS PASSED!\n");
    return 0;
}
