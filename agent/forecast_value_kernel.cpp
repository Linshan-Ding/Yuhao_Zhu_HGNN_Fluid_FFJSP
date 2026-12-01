// Feasible schedules for each legal root action under each hypothetical stream.
// The beam may inspect this model calendar, but every operation must await its
// release and every concurrent dispatch must respect machine occupancy.
#include "beam_with_arrivals.hpp"

extern "C" FLOW_API void forecast_beam(const Inputs* ptr, int width, int depth, double* values) {
    const auto& in = *ptr;
    Position known;
    known.free.assign(in.base_free, in.base_free + in.machines);
    for (int k = 0; k < in.known; ++k) {
        known.jobs.push_back({in.known_product[k], in.known_stage[k], in.known_ready[k], in.known_due[k], 0.0});
        // A final operation already underway cannot be displaced.
        if (in.known_stage[k] == in.stages && in.known_ready[k] <= in.known_due[k] + eps) {
            ++known.good;
            known.prompt += in.scale / (in.scale + in.known_ready[k]);
        }
    }
    for (int s = 0; s < in.draws; ++s) {
        Position initial = known;
        for (int j = 0; j < in.future_count[s]; ++j) {
            const int index = s * in.future_limit + j;
            initial.jobs.push_back({in.future_product[index], 0, in.future_arrival[index],
                                    in.future_due[index], in.future_arrival[index]});
        }
        for (int a = 0; a < in.actions; ++a) {
            search(in, initial, a, width, depth, values + (s * in.actions + a) * beam_metrics);
        }
    }
}
