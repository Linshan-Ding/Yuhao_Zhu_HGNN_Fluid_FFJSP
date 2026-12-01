// The frozen second-round kernel supplies the exact same event rules and
// continuation experts. This library adds a second, conditional dispatch choice.
#include "recourse_kernel.cpp"
#include <array>
#include <map>

namespace {
constexpr int tree_metrics = 9;

bool same(Action a, Action b) {
    return a.order == b.order && a.machine == b.machine;
}

struct Choice {
    Action move{};
    double count_gain = 0.0;
    bool changed = false, valid = false;
};
using Continuations = std::array<Choice, experts>;
using PrefixCache = std::map<std::vector<double>, Continuations>;

// Independent jobs on independent machines can both start at this event. Branch
// only if an order has alternatives, a machine has rivals, or a wait is legal.
bool contest(const Inputs& in, const std::vector<Order>& jobs, const std::vector<double>& free, double now) {
    std::vector<bool> used(in.machines, false);
    for (const auto& job : jobs) {
        if (job.stage == in.stages || job.ready > now + eps) continue;
        const auto* d = times(in, job.product, job.stage);
        double idle_finish = infinity, busy_finish = infinity;
        int idle = 0;
        for (int m = in.stage_offset[job.stage]; m < in.stage_offset[job.stage + 1]; ++m) {
            if (d[m] <= 0.0) continue;
            if (free[m] <= now + eps) {
                if (used[m] || ++idle > 1) return true;
                used[m] = true;
                idle_finish = std::min(idle_finish, now + d[m]);
            } else busy_finish = std::min(busy_finish, free[m] + d[m]);
        }
        if (in.allow_wait && idle > 0 && busy_finish + eps < idle_finish) return true;
    }
    return false;
}

std::vector<Action> available(const Inputs& in, const std::vector<Order>& jobs,
                              const std::vector<double>& free) {
    std::vector<Action> actions;
    bool offer_wait = false;
    for (int k = 0; k < static_cast<int>(jobs.size()); ++k) {
        const auto& job = jobs[k];
        if (job.ready > eps) continue;
        const auto* d = times(in, job.product, job.stage);
        double idle_finish = infinity, busy_finish = infinity;
        for (int m = in.stage_offset[job.stage]; m < in.stage_offset[job.stage + 1]; ++m) {
            if (d[m] <= 0.0) continue;
            if (free[m] <= eps) {
                actions.push_back({k, m});
                idle_finish = std::min(idle_finish, d[m]);
            } else busy_finish = std::min(busy_finish, free[m] + d[m]);
        }
        if (in.allow_wait && idle_finish < infinity && busy_finish + eps < idle_finish) offer_wait = true;
    }
    if (offer_wait) actions.push_back(wait);
    return actions;
}

Choice improve(const Inputs& in, const std::vector<Order>& all, const std::vector<double>& free, double now,
               int expert, PrefixCache& cache, int& branch_count) {
    // This reduced problem contains exactly what has been revealed at time now.
    // Running final operations and older successes contribute an action-independent
    // constant. Their still-occupied machines remain in the reduced free vector.
    std::vector<Order> known;
    std::vector<int> parent_order;
    std::vector<double> reduced_free, key;
    for (double end : free) reduced_free.push_back(std::max(end - now, 0.0));
    key = reduced_free;
    for (int k = 0; k < static_cast<int>(all.size()); ++k) {
        const auto& job = all[k];
        if (job.arrival > now + eps || job.stage == in.stages) continue;
        const double ready = std::max(job.ready - now, 0.0);
        known.push_back({job.product, job.stage, ready, job.due - now, 0.0});
        parent_order.push_back(k);
        key.insert(key.end(), {double(job.product), double(job.stage), ready, job.due - now});
    }
    auto& saved = cache[key][expert];
    if (!saved.valid) {
        Inputs sub = in;
        sub.known = static_cast<int>(known.size());
        sub.base_free = reduced_free.data();
        auto options = available(sub, known, reduced_free);
        auto anchor_jobs = known;
        const Action anchor = choose(sub, anchor_jobs, reduced_free, 0.0, expert);
        std::vector<int> orders, machines;
        for (auto action : options) {
            orders.push_back(action.order);
            machines.push_back(action.machine);
        }
        sub.first_order = orders.data();
        sub.first_machine = machines.data();
        std::tuple<double, double, bool> best{-infinity, -infinity, false};
        double anchor_count = -1.0;
        for (int a = 0; a < static_cast<int>(options.size()); ++a) {
            double out[metrics];
            rollout(sub, known, a, expert, out, nullptr, 0);
            ++branch_count;
            const bool original = same(options[a], anchor);
            if (original) anchor_count = out[0];
            const auto score = std::make_tuple(out[0], out[1], original);
            if (score > best) {
                best = score;
                saved.move = options[a];
            }
        }
        saved.count_gain = std::get<0>(best) - anchor_count;
        saved.changed = !same(saved.move, anchor);
        saved.valid = anchor_count >= 0.0;
    }
    Choice actual = saved;
    if (actual.move.order >= 0) actual.move.order = parent_order[actual.move.order];
    return actual;
}

int tree_rollout(const Inputs& in, const std::vector<Order>& initial, int a, int expert, double* out,
                 PrefixCache& cache, int& branches, double* trace, int trace_limit) {
    auto jobs = initial;
    std::vector<double> free(in.base_free, in.base_free + in.machines);
    double now = 0.0, prompt = 0.0, consumed = 0.0;
    int trace_length = 0;
    Choice conditional;
    for (auto& job : jobs) {
        if (job.stage == in.stages && job.ready <= job.due + eps) {
            job.success = true;
            prompt += in.scale / (in.scale + job.ready);
        }
    }
    Action action{in.first_order[a], in.first_machine[a]};
    for (;;) {
        if (trace && action.order != advance.order) {
            if (trace_length >= trace_limit) return -1;
            trace[3 * trace_length] = now;
            trace[3 * trace_length + 1] = action.order;
            trace[3 * trace_length + 2] = action.machine;
            ++trace_length;
        }
        if (action.order < 0) {
            double event = infinity;
            for (double release : free) if (release > now + eps) event = std::min(event, release);
            for (int k = in.known; k < static_cast<int>(jobs.size()); ++k)
                if (jobs[k].arrival > now + eps) event = std::min(event, jobs[k].arrival);
            if (event == infinity) break;
            now = event;
        } else {
            auto& job = jobs[action.order];
            const int machine = action.machine;
            const double d = times(in, job.product, job.stage)[machine];
            free[machine] = job.ready = now + d;
            const double cost = in.price[machine] * d;
            consumed += cost;
            job.cost += cost;
            ++job.stage;
            if (job.stage == in.stages && job.ready <= job.due + eps) {
                job.success = true;
                prompt += in.scale / (in.scale + job.ready);
            }
        }
        action = choose(in, jobs, free, now, expert);
        if (!conditional.valid && action.order != advance.order && contest(in, jobs, free, now)) {
            conditional = improve(in, jobs, free, now, expert, cache, branches);
            if (!conditional.valid) return -2;
            action = conditional.move;
        }
    }
    double count = 0.0, future_good = 0.0, wasted = 0.0, clearance = 0.0;
    for (int k = 0; k < static_cast<int>(jobs.size()); ++k) {
        count += jobs[k].success;
        future_good += k >= in.known && jobs[k].success;
        if (!jobs[k].success) wasted += jobs[k].cost;
    }
    for (int m = 0; m < in.machines; ++m) clearance += in.price[m] * free[m];
    out[0] = count;
    out[1] = count + 0.12 * prompt - in.pressure * (0.8 * consumed + 0.2 * clearance);
    out[2] = wasted;
    out[3] = consumed;
    out[4] = future_good;
    out[5] = clearance;
    out[6] = conditional.count_gain;
    out[7] = conditional.changed;
    out[8] = conditional.valid;
    return trace_length;
}
}

extern "C" FLOW_API int tree_evaluate(const Inputs* input, double* out, int audit_draw,
                                      int audit_action, int audit_expert, double* trace, int limit,
                                      int* unique_prefixes, int* inner_branches) {
    const auto& in = *input;
    PrefixCache cache;
    int length = 0, branches = 0;
    for (int s = 0; s < in.draws; ++s) {
        std::vector<Order> initial;
        for (int k = 0; k < in.known; ++k)
            initial.push_back({in.known_product[k], in.known_stage[k], in.known_ready[k], in.known_due[k], 0.0});
        for (int f = 0; f < in.future_count[s]; ++f) {
            const int i = s * in.future_limit + f;
            initial.push_back({in.future_product[i], 0, in.future_arrival[i], in.future_due[i], in.future_arrival[i]});
        }
        for (int a = 0; a < in.actions; ++a) {
            for (int e = 0; e < experts; ++e) {
                const bool audit = s == audit_draw && a == audit_action && e == audit_expert;
                const int row = (s * in.actions + a) * experts + e;
                const int n = tree_rollout(in, initial, a, e, out + row * tree_metrics, cache, branches,
                                           audit ? trace : nullptr, limit);
                if (n < 0) return n;
                if (audit) length = n;
            }
        }
    }
    *unique_prefixes = static_cast<int>(cache.size());
    *inner_branches = branches;
    return length;
}
