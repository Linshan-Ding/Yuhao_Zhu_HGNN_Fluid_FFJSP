// Legal event rollouts for paired, publicly generated short arrival scenarios.
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <vector>

#ifdef _WIN32
#define FLOW_API __declspec(dllexport)
#else
#define FLOW_API
#endif

struct Inputs {
    int products, stages, machines, known, future_limit, draws, actions, allow_wait;
    double scale, pressure;
    const int *stage_offset, *known_product, *known_stage, *first_order, *first_machine;
    const int *future_count, *future_product;
    const double *proc, *remaining, *price, *cost_tail, *known_ready, *known_due, *base_free;
    const double *future_arrival, *future_due;
};

namespace {
constexpr double eps = 1e-9;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr int experts = 3;
constexpr int metrics = 6;

struct Order {
    int product, stage;
    double ready, due, arrival, cost = 0.0;
    bool success = false;
};

struct Action {
    int order, machine;
};
constexpr Action advance{-2, -1};
constexpr Action wait{-1, -1};

const double* times(const Inputs& in, int product, int stage) {
    return in.proc + (product * in.stages + stage) * in.machines;
}

double finish_alone(const Inputs& in, int product, int stage, double end,
                    const std::vector<double>& free) {
    for (int j = stage; j < in.stages; ++j) {
        const auto* duration = times(in, product, j);
        double next = infinity;
        for (int m = in.stage_offset[j]; m < in.stage_offset[j + 1]; ++m)
            if (duration[m] > 0.0)
                next = std::min(next, std::max(end, free[m]) + duration[m]);
        end = next;
    }
    return end;
}

Action choose(const Inputs& in, std::vector<Order>& jobs, const std::vector<double>& free,
              double now, int expert) {
    bool wait_legal = false, have_best = false, have_fallback = false;
    std::tuple<bool, double, double, double, int, int> best;
    std::tuple<bool, double, double, int, int> fallback;
    for (int k = 0; k < static_cast<int>(jobs.size()); ++k) {
        auto& job = jobs[k];
        const int stage = job.stage;
        if (stage == in.stages || job.ready > now + eps) continue;
        const int tail = job.product * (in.stages + 1) + stage;
        if (now + in.remaining[tail] > job.due) {
            job.stage = in.stages;
            continue;
        }
        const auto* duration = times(in, job.product, stage);
        double ideal = infinity, best_idle = infinity;
        const int left = in.stage_offset[stage], right = in.stage_offset[stage + 1];
        for (int m = left; m < right; ++m) {
            if (duration[m] <= 0.0) continue;
            ideal = std::min(ideal, std::max(now, free[m]) + duration[m]);
            if (free[m] <= now + eps) best_idle = std::min(best_idle, now + duration[m]);
        }
        if (best_idle == infinity) continue;
        if (in.allow_wait && ideal + eps < best_idle) wait_legal = true;
        for (int m = left; m < right; ++m) {
            const double d = duration[m];
            if (d <= 0.0 || free[m] > now + eps) continue;
            const double end = now + d;
            const double finish = finish_alone(in, job.product, stage + 1, end, free);
            const double margin = (job.due - finish) / in.scale;
            const double cost = d * in.price[m];
            const auto rescue = std::make_tuple(margin < -eps, cost, d, k, m);
            if (!have_fallback || rescue < fallback) {
                have_fallback = true;
                fallback = rescue;
            }
            if (margin < -eps) continue;
            const double excess = std::max(end - ideal, 0.0) / in.scale;
            const double remaining = (finish - now) / in.scale;
            double score;
            if (expert == 0) score = margin + 2.0 * excess + 0.25 * cost;
            else if (expert == 1) score = remaining + excess + 0.25 * cost;
            else score = cost + in.cost_tail[tail + 1] + 0.4 * remaining + excess;
            const bool delayed = expert != 0 && end > ideal + eps;
            const auto key = std::make_tuple(delayed, score, job.due, d, k, m);
            if (!have_best || key < best) {
                have_best = true;
                best = key;
            }
        }
    }
    if (have_best && (!std::get<0>(best) || !wait_legal))
        return {std::get<4>(best), std::get<5>(best)};
    if (wait_legal) return wait;
    if (have_fallback) return {std::get<3>(fallback), std::get<4>(fallback)};
    return advance;
}

int rollout(const Inputs& in, const std::vector<Order>& initial, int action_index, int expert,
            double* out, double* trace, int trace_limit) {
    auto jobs = initial;
    std::vector<double> free(in.base_free, in.base_free + in.machines);
    double now = 0.0, prompt = 0.0, consumed = 0.0;
    int trace_length = 0;
    for (auto& job : jobs) {
        if (job.stage == in.stages && job.ready <= job.due + eps) {
            job.success = true;
            prompt += in.scale / (in.scale + job.ready);
        }
    }
    Action action{in.first_order[action_index], in.first_machine[action_index]};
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
            for (double release : free)
                if (release > now + eps) event = std::min(event, release);
            // Unrevealed jobs affect only the next event, never choose().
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
    return trace_length;
}
}

extern "C" FLOW_API int recourse_evaluate(const Inputs* input, double* out, int audit_draw,
                                          int audit_action, int audit_expert, double* trace,
                                          int trace_limit) {
    const auto& in = *input;
    int length = 0;
    for (int draw = 0; draw < in.draws; ++draw) {
        std::vector<Order> initial;
        initial.reserve(in.known + in.future_count[draw]);
        for (int k = 0; k < in.known; ++k)
            initial.push_back({in.known_product[k], in.known_stage[k], in.known_ready[k], in.known_due[k], 0.0});
        for (int f = 0; f < in.future_count[draw]; ++f) {
            const int idx = draw * in.future_limit + f;
            initial.push_back({in.future_product[idx], 0, in.future_arrival[idx], in.future_due[idx], in.future_arrival[idx]});
        }
        for (int a = 0; a < in.actions; ++a) {
            for (int e = 0; e < experts; ++e) {
                const bool audit = draw == audit_draw && a == audit_action && e == audit_expert;
                const int row = (draw * in.actions + a) * experts + e;
                const int recorded = rollout(in, initial, a, e, out + row * metrics,
                                             audit ? trace : nullptr, trace_limit);
                if (recorded < 0) return recorded;
                if (audit) length = recorded;
            }
        }
    }
    return length;
}
