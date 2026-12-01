// The build copies the frozen planner to a temporary header and adds two
// profiling increments to its step function. Scores and transitions are the
// original implementation. The outer clocks are absolute, as in SchedulingEnv.
#include "closed_instrumented_beam.hpp"
#include <cstdint>
#include <numeric>

namespace closed_return_backend {
using Key = std::vector<double>;
enum Work { branches, physical_steps, logical_steps, conflicts, beam_calls, decision_hits,
            expanded, tails, joins, skipped_steps, forced, beam_dispatches, beam_waits, total_work_fields };

struct Job { int id, product, stage; double ready, due; };
struct Arrival { double time; Job job; };
struct Visible {
    double now;
    int seen, good = 0;
    std::vector<Job> jobs;
    std::vector<double> free;
};
struct Choice { int id, machine; };
struct Menus { std::vector<Choice> actions; bool contested; };
struct Rules {
    // Only static machine/route data can reach the inner planner. Its Inputs
    // struct is freshly zeroed, including every pointer to a future calendar.
    Inputs model{};
    double first_arrival, takt, threshold;
    int width, depth;
    bool hopeful, use_cache;
    std::map<Key, Choice> decisions;
    std::int64_t* work;

    Rules(const Inputs& source, double first, double takt_, double threshold_, int width_, int depth_,
          bool hopeful_, bool cache_, std::int64_t* work_):
        first_arrival(first), takt(takt_), threshold(threshold_), width(width_), depth(depth_),
        hopeful(hopeful_), use_cache(cache_), work(work_) {
        model.products=source.products; model.stages=source.stages; model.machines=source.machines;
        model.allow_wait=source.allow_wait; model.scale=source.scale; model.stage_offset=source.stage_offset;
        model.proc=source.proc; model.remaining=source.remaining; model.price=source.price; model.cost_tail=source.cost_tail;
    }
};

// At an event, SchedulingEnv releases every machine due by now + epsilon and
// credits the actual event clock. A nearby arrival can share that event; use
// the same clock here even when the stored scheduled finish is slightly later.
void release(Visible& pos, const Inputs& in) {
    auto resolved = [&](const Job& j) {
        if (j.ready > pos.now + eps) return false;
        if (j.stage == in.stages) {
            if (pos.now <= j.due + eps) ++pos.good;
            return true;
        }
        return pos.now + in.remaining[j.product*(in.stages+1)+j.stage] > j.due;
    };
    pos.jobs.erase(std::remove_if(pos.jobs.begin(),pos.jobs.end(),resolved),pos.jobs.end());
}

void reveal(Visible& pos, const std::vector<Arrival>& calendar, size_t& next) {
    while (next < calendar.size() && calendar[next].time <= pos.now + eps) {
        const auto& j = calendar[next++].job;
        auto it = std::lower_bound(pos.jobs.begin(),pos.jobs.end(),j.id,
                                   [](const Job& v,int id) { return v.id<id; });
        pos.jobs.insert(it,j);
        ++pos.seen;
    }
}

// This physical event function is the only post-root code allowed to examine a
// not-yet-revealed arrival. Its product and due date remain outside the policy.
bool advance_clock(Visible& pos, const std::vector<Arrival>& calendar, size_t next) {
    double when = next<calendar.size() ? calendar[next].time : infinity;
    for (double free : pos.free) if (free>pos.now+eps) when=std::min(when,free);
    if (when==infinity) return false;
    pos.now=when;
    return true;
}

Menus legal(const Visible& pos, const Rules& rules) {
    const auto& in=rules.model;
    using Rank=std::tuple<int,int,double,int,int>;
    std::vector<std::pair<Rank,Choice>> ranked;
    std::vector<bool> used(in.machines,false);
    bool contested=false, can_wait=false;
    for (const auto& j : pos.jobs) {
        if (j.ready>pos.now+eps || j.stage==in.stages) continue;
        const int task=j.product*in.stages+j.stage;
        const double slack=j.due-pos.now;
        const double remain=in.remaining[j.product*(in.stages+1)+j.stage];
        const int group=rules.hopeful && slack/std::max(remain,1e-9)<rules.threshold;
        const auto* duration=times(in,j.product,j.stage);
        double idle=infinity,busy=infinity;
        int count=0;
        for (int m=in.stage_offset[j.stage]; m<in.stage_offset[j.stage+1]; ++m) {
            if (duration[m]<=0) continue;
            if (pos.free[m]<=pos.now+eps) {
                contested |= count>0 || used[m];
                used[m]=true; ++count;
                idle=std::min(idle,pos.now+duration[m]);
                ranked.push_back({{task,group,slack,j.id,m},{j.id,m}});
            } else busy=std::min(busy,pos.free[m]+duration[m]);
        }
        can_wait |= in.allow_wait && busy+eps<idle && idle<infinity;
    }
    std::sort(ranked.begin(),ranked.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    Menus result{{},contested||can_wait};
    result.actions.reserve(ranked.size()+can_wait);
    for (const auto& entry:ranked) result.actions.push_back(entry.second);
    if (can_wait) result.actions.push_back({-1,-1});
    return result;
}

Key public_key(const Visible& pos) {
    Key key{pos.now, static_cast<double>(pos.seen)};
    key.reserve(2+pos.free.size()+5*pos.jobs.size());
    for (double f:pos.free) key.push_back(std::max(f-pos.now,0.0));
    for (const auto& j:pos.jobs) {
        key.push_back(j.id); key.push_back(j.product); key.push_back(j.stage);
        key.push_back(j.ready>pos.now+eps ? j.ready-pos.now : 0.0);
        key.push_back(j.due);
    }
    return key;
}

// NumPy float64's pairwise reduction for the mean, followed by the float32
// centering used in encode_beam. Action exposure order breaks exact ties.
double array_sum(const double* x,int n) {
    if (n<8) { double sum=-0.0; for (int i=0;i<n;++i) sum+=x[i]; return sum; }
    if (n>128) { int split=(n/2)/8*8; return array_sum(x,split)+array_sum(x+split,n-split); }
    double s[8]; std::copy(x,x+8,s);
    int i=8;
    for (;i+8<=n;i+=8) for (int j=0;j<8;++j) s[j]+=x[i+j];
    double sum=((s[0]+s[1])+(s[2]+s[3]))+((s[4]+s[5])+(s[6]+s[7]));
    for (;i<n;++i) sum+=x[i];
    return sum;
}

Choice choose_visible(const Visible& pos,const Menus& menu,const Key& key,Rules& rules) {
    if (!menu.contested) { ++rules.work[forced]; return menu.actions.front(); }
    ++rules.work[conflicts];
    if (rules.use_cache) {
        auto hit=rules.decisions.find(key);
        if (hit!=rules.decisions.end()) { ++rules.work[decision_hits]; return hit->second; }
    }
    ++rules.work[beam_calls];
    Inputs data=rules.model;
    data.known=static_cast<int>(pos.jobs.size()); data.actions=static_cast<int>(menu.actions.size());
    std::vector<int> products,stages,orders,machines;
    std::vector<double> ready,due,free,values(data.actions),out(data.actions*beam_metrics);
    for (const auto& j:pos.jobs) {
        products.push_back(j.product); stages.push_back(j.stage); due.push_back(j.due-pos.now);
        ready.push_back(j.ready>pos.now+eps ? j.ready-pos.now : 0.0);
    }
    for (double f:pos.free) free.push_back(std::max(f-pos.now,0.0));
    for (auto a:menu.actions) {
        const auto it=std::lower_bound(pos.jobs.begin(),pos.jobs.end(),a.id,
                                       [](const Job& j,int id) { return j.id<id; });
        orders.push_back(a.id<0 ? -1 : static_cast<int>(it-pos.jobs.begin())); machines.push_back(a.machine);
    }
    const double rho=(pos.seen+3.0)*rules.takt/(pos.now-rules.first_arrival+4.0*rules.takt);
    data.pressure=0.8*rho/(1.0+rho);
    data.known_product=products.data(); data.known_stage=stages.data(); data.known_ready=ready.data();
    data.known_due=due.data(); data.base_free=free.data(); data.first_order=orders.data();
    data.first_machine=machines.data();
    beam_evaluate(&data,rules.width,rules.depth,out.data());
    for (int i=0;i<data.actions;++i) {
        values[i]=out[i*beam_metrics];
        rules.work[expanded]+=static_cast<std::int64_t>(out[i*beam_metrics+10]);
        rules.work[tails]+=static_cast<std::int64_t>(out[i*beam_metrics+16]);
    }
    const double mean=array_sum(values.data(),data.actions)/data.actions;
    int best=0; float score=static_cast<float>(values[0]-mean);
    for (int i=1;i<data.actions;++i) {
        const float v=static_cast<float>(values[i]-mean);
        if (v>score) { best=i; score=v; }
    }
    const auto chosen=menu.actions[best];
    if (rules.use_cache) rules.decisions.emplace(key,chosen);
    return chosen;
}

bool dispatch(Visible& pos,Choice action,const Inputs& in) {
    auto it=std::lower_bound(pos.jobs.begin(),pos.jobs.end(),action.id,
                             [](const Job& j,int id) { return j.id<id; });
    if (it==pos.jobs.end() || it->id!=action.id || it->stage>=in.stages || it->ready>pos.now+eps ||
        action.machine<0 || action.machine>=in.machines || pos.free[action.machine]>pos.now+eps) return false;
    const double p=times(in,it->product,it->stage)[action.machine];
    if (p<=0.0) return false;
    it->ready=pos.free[action.machine]=pos.now+p;
    ++it->stage;
    return true;
}

using Remaining=std::pair<int,int>;
struct Prefix { Key key; int good, steps; };

// Realized rewards are reusable only inside the identical calendar, policy,
// visible physical state and elapsed step count. Root paths cannot read them.
int branch(Visible pos,const std::vector<Arrival>& calendar,Choice first,Rules& rules,
           std::map<Key,Remaining>& same_world,bool memo,int horizon,int& count,double* trace,int limit) {
    size_t next=0;
    int steps=0;
    std::vector<Prefix> prefixes;
    Choice action=first;
    for (;;) {
        if (trace) {
            if (steps>=limit) return -2;
            trace[steps*3]=pos.now; trace[steps*3+1]=action.id; trace[steps*3+2]=action.machine;
        }
        ++steps; ++rules.work[physical_steps];
        if (action.id<0) { if (!advance_clock(pos,calendar,next)) return -3; }
        else if (!dispatch(pos,action,rules.model)) return -3;
        Menus menu;
        for (;;) {
            reveal(pos,calendar,next); release(pos,rules.model); menu=legal(pos,rules);
            if (!menu.actions.empty() || !advance_clock(pos,calendar,next)) break;
        }
        if (menu.actions.empty()) break;
        if (steps>=horizon) return -1;
        Key key=public_key(pos);
        if (memo) {
            Key suffix=key; suffix.push_back(steps);
            auto hit=same_world.find(suffix);
            if (!trace && hit!=same_world.end()) {
                ++rules.work[joins]; rules.work[skipped_steps]+=hit->second.second;
                pos.good+=hit->second.first; steps+=hit->second.second;
                break;
            }
            prefixes.push_back({std::move(suffix),pos.good,steps});
        }
        action=choose_visible(pos,menu,key,rules);
    }
    for (auto& v:prefixes) same_world.emplace(std::move(v.key),Remaining{pos.good-v.good,steps-v.steps});
    count=pos.good;
    ++rules.work[branches]; rules.work[logical_steps]+=steps;
    return steps;
}
} // namespace closed_return_backend

extern "C" FLOW_API int closed_beam_batch(const Inputs* params,const int* known_ids,int root_seen,double root_now,
        double first_arrival,double takt,int hopeful,double threshold,int max_steps,int width,int depth,
        int cache,int memo,int audit_draw,int audit_action,int* counts,std::int64_t* work,double* trace,int limit) {
    using namespace closed_return_backend;
    const auto& in=*params;
    std::fill(work,work+total_work_fields,0);
    closed_return_meter::dispatches=closed_return_meter::waits=0;
    Rules rules(in,first_arrival,takt,threshold,width,depth,hopeful!=0,cache!=0,work);
    Visible root{root_now,root_seen,0,{},std::vector<double>(in.base_free,in.base_free+in.machines)};
    for (int k=0;k<in.known;++k) {
        root.jobs.push_back({known_ids[k],in.known_product[k],in.known_stage[k],in.known_ready[k],in.known_due[k]});
    }
    int recorded=0;
    for (int s=0;s<in.draws;++s) {
        std::vector<Arrival> calendar;
        for (int j=0;j<in.future_count[s];++j) {
            const int i=s*in.future_limit+j;
            calendar.push_back({in.future_arrival[i],{root_seen+j,in.future_product[i],0,
                                                     in.future_arrival[i],in.future_due[i]}});
        }
        std::stable_sort(calendar.begin(),calendar.end(),[](const Arrival& a,const Arrival& b){return a.time<b.time;});
        std::map<Key,Remaining> same_world;
        for (int a=0;a<in.actions;++a) {
            const int id=in.first_order[a]<0 ? -1 : known_ids[in.first_order[a]];
            const bool audited=s==audit_draw && a==audit_action;
            int steps=branch(root,calendar,{id,in.first_machine[a]},rules,same_world,memo!=0,max_steps,
                             counts[s*in.actions+a],audited?trace:nullptr,limit);
            if (steps<0) return steps;
            if (audited) recorded=steps;
        }
    }
    work[beam_dispatches]=closed_return_meter::dispatches;
    work[beam_waits]=closed_return_meter::waits;
    return recorded;
}
