// The shared legal-event implementation is frozen. This library observes the
// work remaining on each machine at the instant a hypothetical order arrives.
#include "recourse_kernel.cpp"

namespace {
constexpr int frontier_metrics = 11;

void observe_arrival(const Inputs& in, const Order& job, const std::vector<double>& free, double* out) {
    const double now = job.arrival;
    const auto* processing = times(in, job.product, 0);
    double fastest = infinity, first = infinity;
    for (int m = in.stage_offset[0]; m < in.stage_offset[1]; ++m) {
        if (processing[m] <= 0.0) continue;
        fastest = std::min(fastest, processing[m]);
        first = std::min(first, std::max(now, free[m]) + processing[m]);
    }
    const double finish = finish_alone(in, job.product, 1, first, free);
    const double route = in.remaining[job.product * (in.stages + 1)];
    const double first_delay = std::max(first - now - fastest, 0.0);
    out[6] += first_delay / in.scale;
    out[7] += std::max(finish - now - route - first_delay, 0.0) / in.scale;
    out[8] += (job.due - finish) / in.scale;
    for (int m = 0; m < in.machines; ++m)
        out[9] += in.price[m] * std::max(free[m] - now, 0.0);
    out[10] += 1.0;
}

int frontier_rollout(const Inputs& in, const std::vector<Order>& initial, int a, int expert,
                     double* out, double* trace, int limit) {
    auto jobs = initial;
    std::vector<double> free(in.base_free, in.base_free + in.machines);
    double now = 0.0, prompt = 0.0, consumed = 0.0;
    int recorded = 0, next_probe = in.known;
    std::fill(out, out + frontier_metrics, 0.0);
    for (auto& job : jobs) {
        if (job.stage == in.stages && job.ready <= job.due + eps) {
            job.success = true;
            prompt += in.scale / (in.scale + job.ready);
        }
    }
    Action action{in.first_order[a], in.first_machine[a]};
    for (;;) {
        if (trace && action.order != advance.order) {
            if (recorded >= limit) return -1;
            trace[3 * recorded] = now;
            trace[3 * recorded + 1] = action.order;
            trace[3 * recorded + 2] = action.machine;
            ++recorded;
        }
        if (action.order < 0) {
            double event = infinity;
            for (double release : free) if (release > now + eps) event = std::min(event, release);
            if (next_probe < static_cast<int>(jobs.size())) event = std::min(event, jobs[next_probe].arrival);
            if (event == infinity) break;
            now = event;
            while (next_probe < static_cast<int>(jobs.size()) && jobs[next_probe].arrival <= now + eps)
                observe_arrival(in, jobs[next_probe++], free, out);
        } else {
            auto& job = jobs[action.order];
            const double d = times(in, job.product, job.stage)[action.machine];
            free[action.machine] = job.ready = now + d;
            const double cost = in.price[action.machine] * d;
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
    if (out[10] > 0.0) for (int k = 6; k < 10; ++k) out[k] /= out[10];
    return recorded;
}
}

extern "C" FLOW_API int frontier_evaluate(const Inputs* input, double* out, int audit_draw,
                                          int audit_action, int audit_expert, double* trace, int limit) {
    const auto& in = *input;
    int recorded = 0;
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
                const int n = frontier_rollout(in, initial, a, e, out + row * frontier_metrics,
                                              audit ? trace : nullptr, limit);
                if (n < 0) return n;
                if (audit) recorded = n;
            }
        }
    }
    return recorded;
}
