// Deterministic search over exactly the known orders, without optional rejection
// or arbitrary idle time. The three frozen experts provide feasible incumbents.
#include "recourse_kernel.cpp"
#include <array>
#include <map>

namespace {
constexpr int beam_metrics = 20;

struct Position {
    double now = 0.0, prompt = 0.0, consumed = 0.0;
    int good = 0;
    std::vector<Order> jobs;
    std::vector<double> free;
};

struct Terminal { double value; int good; double effort, clearance; };
struct Bound { int good; double value; };
struct SearchCount { int children=0, forced=0, pruned=0, merged=0, dropped=0, depth=0, tails=0; };

Terminal score(const Inputs& in, const Position& pos) {
    double clear = 0.0;
    for (int m = 0; m < in.machines; ++m) clear += in.price[m] * pos.free[m];
    return {pos.good + 0.12 * pos.prompt - in.pressure * (0.8 * pos.consumed + 0.2 * clear),
            pos.good, pos.consumed, clear};
}

bool step(const Inputs& in, Position& pos, Action action) {
    if (action.order < 0) {
        double event = infinity;
        for (double t : pos.free) if (t > pos.now + eps) event = std::min(event, t);
        if (event == infinity) return false;
        pos.now = event;
    } else {
        auto& job = pos.jobs[action.order];
        const double d = times(in, job.product, job.stage)[action.machine];
        job.ready = pos.free[action.machine] = pos.now + d;
        pos.consumed += d * in.price[action.machine];
        ++job.stage;
        if (job.stage == in.stages && job.ready <= job.due + eps) {
            ++pos.good;
            pos.prompt += in.scale / (in.scale + job.ready);
        }
    }
    return true;
}

Terminal complete(const Inputs& in, Position pos, int e, SearchCount& counts) {
    ++counts.tails;
    while (step(in, pos, choose(in, pos.jobs, pos.free, pos.now, e))) {}
    return score(in, pos);
}

// Return the next genuine competition. If every start uses a distinct job and
// machine and waiting is illegal, all of them must start at this clock tick;
// committing one canonical start avoids enumerating their permutations.
std::vector<Action> normalize(const Inputs& in, Position& pos, SearchCount& counts) {
    for (;;) {
        std::vector<Action> actions;
        std::vector<bool> used(in.machines, false);
        bool conflict = false, can_wait = false;
        for (int k = 0; k < static_cast<int>(pos.jobs.size()); ++k) {
            auto& job = pos.jobs[k];
            if (job.stage == in.stages || job.ready > pos.now + eps) continue;
            const int tail = job.product * (in.stages + 1) + job.stage;
            if (pos.now + in.remaining[tail] > job.due) {
                job.stage = in.stages;
                continue;
            }
            const auto* d = times(in, job.product, job.stage);
            double idle = infinity, busy = infinity;
            int n = 0;
            for (int m = in.stage_offset[job.stage]; m < in.stage_offset[job.stage + 1]; ++m) {
                if (d[m] <= 0.0) continue;
                if (pos.free[m] <= pos.now + eps) {
                    if (used[m] || n > 0) conflict = true;
                    ++n;
                    used[m] = true;
                    idle = std::min(idle, pos.now + d[m]);
                    actions.push_back({k, m});
                } else busy = std::min(busy, pos.free[m] + d[m]);
            }
            can_wait |= in.allow_wait && idle < infinity && busy + eps < idle;
        }
        if (can_wait) actions.push_back(wait);
        if (conflict || can_wait) return actions;
        if (actions.empty()) {
            if (!step(in, pos, advance)) return {};
        } else {
            step(in, pos, actions.front());
            ++counts.forced;
        }
    }
}

// Per-deadline compulsory processing is a relaxation: for stages a job still
// needs, grant its fastest duration and permit fractional use of all stage
// machines. Any overloaded deadline prefix requires at least as many discards
// as are needed after optimistically removing its longest operations.
Bound optimistic(const Inputs& in, const Position& pos) {
    std::vector<int> possible;
    std::vector<double> credits;
    for (int k = 0; k < static_cast<int>(pos.jobs.size()); ++k) {
        const auto& job = pos.jobs[k];
        if (job.stage == in.stages) continue;
        const double end = finish_alone(in, job.product, job.stage, std::max(pos.now, job.ready), pos.free);
        if (end > job.due + eps) continue;
        possible.push_back(k);
        double cost = in.cost_tail[job.product * (in.stages + 1) + job.stage];
        credits.push_back(1.0 + 0.12 * in.scale / (in.scale + end) - in.pressure * 0.8 * cost);
    }
    int losses = 0;
    for (int j = 0; j < in.stages; ++j) {
        std::vector<std::pair<double,double>> demands;
        for (int k : possible) {
            const auto& job = pos.jobs[k];
            if (job.stage > j) continue;
            const int p = job.product * (in.stages + 1) + j;
            demands.emplace_back(job.due + eps - in.remaining[p + 1], in.remaining[p] - in.remaining[p + 1]);
        }
        std::sort(demands.begin(), demands.end());
        double work = 0.0;
        std::vector<double> durations;
        for (auto [deadline, d] : demands) {
            work += d;
            durations.push_back(d);
            double capacity = 0.0;
            for (int m = in.stage_offset[j]; m < in.stage_offset[j + 1]; ++m)
                capacity += std::max(deadline - std::max(pos.now, pos.free[m]), 0.0);
            if (work <= capacity + eps) continue;
            auto largest = durations;
            std::sort(largest.rbegin(), largest.rend());
            double removed = 0.0;
            int must_drop = 0;
            while (work - removed > capacity + eps && must_drop < static_cast<int>(largest.size()))
                removed += largest[must_drop++];
            losses = std::max(losses, must_drop);
        }
    }
    const int admitted = static_cast<int>(possible.size()) - losses;
    std::sort(credits.rbegin(), credits.rend());
    double value = score(in, pos).value;
    for (int i = 0; i < admitted; ++i) value += std::max(0.0, credits[i]);
    return {pos.good + admitted, value};
}

struct Node {
    Position pos;
    std::vector<Action> actions;
    Bound ub;
    Terminal lb;
};

// Past work affects future shaped return only through its additive accrued
// value. The machine dates also retain each idle machine's clearance cost.
std::vector<double> signature(const Inputs& in, const Position& pos) {
    std::vector<double> key{pos.now, double(pos.good)};
    key.insert(key.end(), pos.free.begin(), pos.free.end());
    for (const auto& job : pos.jobs) {
        key.push_back(job.stage);
        key.push_back(job.stage < in.stages && job.ready > pos.now + eps ? job.ready : 0.0);
    }
    return key;
}

void search(const Inputs& in, const Position& initial, int a, int width, int depth_limit, double* out) {
    SearchCount costs;
    Position after = initial;
    step(in, after, {in.first_order[a], in.first_machine[a]});
    std::array<Terminal, experts> shallow;
    for (int e = 0; e < experts; ++e) shallow[e] = complete(in, after, e, costs);
    std::sort(shallow.begin(), shallow.end(), [](auto left, auto right) {
        return std::tie(left.value, left.good) < std::tie(right.value, right.good);
    });
    Terminal best = shallow.back();
    int best_good = 0;
    for (auto v : shallow) best_good = std::max(best_good, v.good);
    const int shallow_good = best_good;
    auto accept = [&](Terminal v) {
        if (std::tie(v.value, v.good) > std::tie(best.value, best.good)) best = v;
        best_good = std::max(best_good, v.good);
    };
    Bound skipped{0, -infinity};
    auto retain_bound = [&](Bound ub) {
        skipped.good = std::max(skipped.good, ub.good);
        skipped.value = std::max(skipped.value, ub.value);
    };
    auto dominated = [&](Bound ub) {
        return ub.good <= best_good && ub.value + 1e-10 < best.value;
    };

    auto actions = normalize(in, after, costs);
    std::vector<Node> beam;
    if (!actions.empty()) beam.push_back({after, actions, optimistic(in, after), best});
    else accept(score(in, after));
    for (int level = 1; level <= depth_limit && !beam.empty(); ++level) {
        std::vector<Node> pool;
        std::map<std::vector<double>, size_t> seen;
        for (const auto& parent : beam) {
            if (dominated(parent.ub)) { ++costs.pruned; continue; }
            costs.depth = level;
            for (auto act : parent.actions) {
                ++costs.children;
                Position child = parent.pos;
                step(in, child, act);
                auto moves = normalize(in, child, costs);
                if (moves.empty()) { accept(score(in, child)); continue; }
                const Bound ub = optimistic(in, child);
                if (dominated(ub)) { ++costs.pruned; continue; }
                auto key = signature(in, child);
                auto it = seen.find(key);
                if (it != seen.end()) {
                    ++costs.merged;
                    if (score(in, pool[it->second].pos).value >= score(in, child).value) continue;
                }
                Terminal lb = complete(in, child, 1, costs);
                accept(lb);
                Node node{std::move(child), std::move(moves), ub, lb};
                if (it == seen.end()) {
                    seen.emplace(std::move(key), pool.size());
                    pool.push_back(std::move(node));
                } else pool[it->second] = std::move(node);
            }
        }
        auto priority = [](const Node& n) {
            const double potential = std::clamp(n.ub.value - n.lb.value, 0.0, 2.0);
            return std::make_tuple(n.lb.value + 0.25 * potential, n.lb.good, n.ub.good, n.ub.value);
        };
        std::stable_sort(pool.begin(), pool.end(), [&](const Node& l, const Node& r) {
            return priority(l) > priority(r);
        });
        beam.clear();
        for (auto& n : pool) {
            if (dominated(n.ub)) { ++costs.pruned; continue; }
            if (static_cast<int>(beam.size()) >= width) {
                retain_bound(n.ub);
                ++costs.dropped;
                continue;
            }
            accept(complete(in, n.pos, 0, costs));
            accept(complete(in, n.pos, 2, costs));
            beam.push_back(std::move(n));
        }
    }
    for (const auto& n : beam) retain_bound(n.ub);
    const double ub = std::max(best.value, skipped.value);
    const int upper_count = std::max(best_good, skipped.good);
    const double prior = 0.75 * best.value + 0.25 * shallow[1].value;
    const double old = 0.75 * shallow[2].value + 0.25 * shallow[1].value;
    const double result[beam_metrics] = {
        prior, old, best.value, ub, double(best_good), double(upper_count), double(shallow_good),
        best.effort, best.clearance, shallow[2].value - shallow[0].value,
        double(costs.children), double(costs.forced), double(costs.pruned), double(costs.merged),
        double(costs.dropped), double(costs.depth), double(costs.tails), double(best.good),
        shallow[2].value, shallow[1].value
    };
    std::copy(result, result + beam_metrics, out);
}
}

extern "C" FLOW_API void beam_evaluate(const Inputs* input, int width, int depth, double* results) {
    const auto& in = *input;
    Position pos;
    pos.free.assign(in.base_free, in.base_free + in.machines);
    for (int k = 0; k < in.known; ++k) {
        pos.jobs.push_back({in.known_product[k], in.known_stage[k], in.known_ready[k], in.known_due[k], 0.0});
        if (in.known_stage[k] == in.stages && in.known_ready[k] <= in.known_due[k] + eps) {
            ++pos.good;
            pos.prompt += in.scale / (in.scale + in.known_ready[k]);
        }
    }
    for (int a = 0; a < in.actions; ++a) search(in, pos, a, width, depth, results + a * beam_metrics);
}
