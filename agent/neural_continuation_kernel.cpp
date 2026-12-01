// Learned legal dispatch continuation. Frozen rules use exactly the same event
// clock, first move, processing catalog, revealed orders, and paired arrivals.
#include "recourse_kernel.cpp"
#include <array>

namespace {
constexpr int local_dim=14, hidden_dim=12, policies=4, neural_metrics=10;

float logit(const float* x, const float* weights) {
    const float* bias = weights + hidden_dim * local_dim;
    const float* readout = bias + hidden_dim;
    float score = readout[hidden_dim];
    for (int h=0; h<hidden_dim; ++h) {
        float v = bias[h];
        for (int j=0; j<local_dim; ++j) v += x[j] * weights[h * local_dim + j];
        score += readout[h] * std::tanh(v);
    }
    return score;
}

struct Demand {
    int order, stage, product, best_machine;
    double ready, due, best, second, best_idle;
};

struct Frame {
    const Inputs& in;
    const std::vector<double>& free;
    double now, wake=0.0, wait_gain=0.0, held_cost=0.0, ready_per_idle=0.0;
    int ready_count=0;
    std::vector<Demand> jobs;
    std::vector<int> index;
    std::vector<Action> legal;

    Frame(const Inputs& model, std::vector<Order>& all, const std::vector<double>& dates, double time):
        in(model), free(dates), now(time), index(all.size(), -1) {
        std::vector<bool> useful(in.machines, false);
        double next=infinity;
        int idle_count=0;
        for (double t:free) {
            if (t <= now+eps) ++idle_count;
            else next=std::min(next,t);
        }
        if (next < infinity) wake=next-now;
        for (int k=0; k<static_cast<int>(all.size()); ++k) {
            auto& o=all[k];
            if (o.arrival > now+eps || o.stage==in.stages) continue;
            const double release=std::max(now,o.ready);
            const int p=o.product*(in.stages+1)+o.stage;
            if (o.ready <= now+eps && now+in.remaining[p]>o.due) {
                o.stage=in.stages;
                continue;
            }
            Demand d{k,o.stage,o.product,-1,release,o.due,infinity,infinity,infinity};
            const auto* proc=times(in,o.product,o.stage);
            for (int m=in.stage_offset[o.stage]; m<in.stage_offset[o.stage+1]; ++m) {
                if (proc[m]<=0) continue;
                const double end=std::max(release,free[m])+proc[m];
                if (end<d.best) {d.second=d.best;d.best=end;d.best_machine=m;}
                else d.second=std::min(d.second,end);
                if (o.ready<=now+eps && free[m]<=now+eps) {
                    d.best_idle=std::min(d.best_idle,now+proc[m]);
                    legal.push_back({k,m});
                    useful[m]=true;
                }
            }
            if (o.ready<=now+eps) ++ready_count;
            if (d.best_idle<infinity) wait_gain=std::max(wait_gain,d.best_idle-d.best);
            index[k]=static_cast<int>(jobs.size());
            jobs.push_back(d);
        }
        if (in.allow_wait && wait_gain>eps) legal.push_back(wait);
        for (int m=0; m<in.machines; ++m) if (useful[m]) held_cost+=wake*in.price[m];
        ready_per_idle=double(ready_count)/std::max(idle_count,1);
    }

    void features(Action a, float* x) const {
        std::fill(x,x+local_dim,0.0f);
        x[11]=float(wake/in.scale);
        x[13]=float(ready_per_idle);
        if (a.order<0) {
            x[0]=1;
            x[2]=float(wake/in.scale);
            x[7]=float(held_cost);
            x[9]=float(std::log1p(ready_count));
            x[12]=float(wait_gain/in.scale);
            double delay=0;
            for (const auto& o:jobs) {
                if (o.ready>now+eps) continue;
                const auto* d=times(in,o.product,o.stage);
                double end=infinity;
                for (int m=in.stage_offset[o.stage];m<in.stage_offset[o.stage+1];++m)
                    if (d[m]>0) end=std::min(end,std::max(now+wake,free[m])+d[m]);
                delay+=std::max(end-o.best,0.0);
            }
            x[10]=float(delay/in.scale);
        } else {
            const auto& o=jobs[index[a.order]];
            const int m=a.machine, p=o.product*(in.stages+1)+o.stage;
            const double duration=times(in,o.product,o.stage)[m], end=now+duration;
            const double finish=finish_alone(in,o.product,o.stage+1,end,free);
            x[1]=float(double(o.stage)/std::max(in.stages-1,1));
            x[2]=float(duration/in.scale);
            x[3]=float(in.remaining[p]/in.scale);
            x[4]=float((o.due-now)/in.scale);
            x[5]=float((o.due-finish)/in.scale);
            x[6]=float(std::max(end-o.best,0.0)/in.scale);
            x[7]=float(duration*in.price[m]);
            x[8]=float(in.cost_tail[p+1]);
            int rivals=0;
            double delay=0;
            for (const auto& other:jobs) {
                if (other.order==o.order || other.stage!=o.stage) continue;
                const double alternative=times(in,other.product,other.stage)[m];
                if (alternative<=0) continue;
                if (other.ready<=now+eps) ++rivals;
                if (other.best_machine!=m) continue;
                const double held=std::min(other.second,std::max(other.ready,end)+alternative);
                delay+=std::max(held-other.best,0.0);
            }
            x[9]=float(std::log1p(rivals));
            x[10]=float(delay/in.scale);
            x[12]=float(std::max(o.best_idle-o.best,0.0)/in.scale);
        }
        for (int j=0;j<local_dim;++j) x[j]=std::clamp(x[j],-8.0f,8.0f);
    }

    // Reproduce the official raw-action order for exact logit ties, including a
    // zero-initialized network. Ties in a task's exposure rank preserve order IDs.
    auto tie_key(Action a, bool hopeful, double threshold) const {
        if (a.order<0) return std::make_tuple(1,0,0,0.0,0,0);
        const auto& o=jobs[index[a.order]];
        const int task=o.product*in.stages+o.stage;
        const double remain=in.remaining[o.product*(in.stages+1)+o.stage];
        const int group=hopeful && (o.due-now)/std::max(remain,1e-9)<threshold;
        return std::make_tuple(0,task,group,o.due,a.order,a.machine);
    }

    Action select(const float* weights, bool hopeful, double threshold, double* counters) const {
        if (legal.empty()) return advance;
        if (legal.size()==1) return legal.front();
        ++counters[8];
        counters[9]+=legal.size();
        float best=-std::numeric_limits<float>::infinity();
        Action selected=legal.front();
        for (auto a:legal) {
            float x[local_dim];
            features(a,x);
            const float s=logit(x,weights);
            if (s>best || (s==best && tie_key(a,hopeful,threshold)<tie_key(selected,hopeful,threshold))) {
                best=s;
                selected=a;
            }
        }
        return selected;
    }
};

std::vector<Order> make_jobs(const Inputs& in,int draw) {
    std::vector<Order> jobs;
    for (int k=0;k<in.known;++k)
        jobs.push_back({in.known_product[k],in.known_stage[k],in.known_ready[k],in.known_due[k],0.0});
    if (draw>=0) {
        for (int k=0;k<in.future_count[draw];++k) {
            const int i=draw*in.future_limit+k;
            jobs.push_back({in.future_product[i],0,in.future_arrival[i],in.future_due[i],in.future_arrival[i]});
        }
    }
    return jobs;
}

int trajectory(const Inputs& in,const std::vector<Order>& initial,int root,int policy,
               const float* weights,bool hopeful,double threshold,double* out,double* trace,int limit) {
    std::fill(out,out+neural_metrics,0.0);
    auto jobs=initial;
    std::vector<double> free(in.base_free,in.base_free+in.machines);
    double now=0,prompt=0,consumed=0;
    int recorded=0;
    bool first=true;
    for (auto& o:jobs)
        if (o.stage==in.stages && o.ready<=o.due+eps) {
            o.success=true;
            prompt+=in.scale/(in.scale+o.ready);
        }
    Action action{in.first_order[root],in.first_machine[root]};
    for (;;) {
        if (action.order!=advance.order) {
            if (!first) {
                ++out[6];
                if (action.order<0) ++out[7];
            }
            first=false;
            if (trace) {
                if (recorded>=limit) return -1;
                trace[3*recorded]=now;
                trace[3*recorded+1]=action.order;
                trace[3*recorded+2]=action.machine;
                ++recorded;
            }
        }
        if (action.order<0) {
            double event=infinity;
            for (double t:free) if (t>now+eps) event=std::min(event,t);
            for (int k=in.known;k<static_cast<int>(jobs.size());++k)
                if (jobs[k].arrival>now+eps) event=std::min(event,jobs[k].arrival);
            if (event==infinity) break;
            now=event;
        } else {
            auto& o=jobs[action.order];
            const double d=times(in,o.product,o.stage)[action.machine];
            free[action.machine]=o.ready=now+d;
            o.cost+=d*in.price[action.machine];
            consumed+=d*in.price[action.machine];
            ++o.stage;
            if (o.stage==in.stages && o.ready<=o.due+eps) {
                o.success=true;
                prompt+=in.scale/(in.scale+o.ready);
            }
        }
        if (policy==experts) action=Frame(in,jobs,free,now).select(weights,hopeful,threshold,out);
        else action=choose(in,jobs,free,now,policy);
    }
    for (int k=0;k<static_cast<int>(jobs.size());++k) {
        out[0]+=jobs[k].success;
        out[4]+=k>=in.known && jobs[k].success;
        if (!jobs[k].success) out[2]+=jobs[k].cost;
    }
    for (int m=0;m<in.machines;++m) out[5]+=in.price[m]*free[m];
    out[3]=consumed;
    out[1]=out[0]+0.12*prompt-in.pressure*(0.8*consumed+0.2*out[5]);
    return recorded;
}
}

extern "C" FLOW_API void continuation_local(const Inputs* input,const float* weights,float* rows,float* logits) {
    const auto& in=*input;
    auto jobs=make_jobs(in,-1);
    std::vector<double> free(in.base_free,in.base_free+in.machines);
    Frame frame(in,jobs,free,0.0);
    for (int a=0;a<in.actions;++a) {
        float* row=rows+a*local_dim;
        frame.features({in.first_order[a],in.first_machine[a]},row);
        if (logits) logits[a]=logit(row,weights);
    }
}

extern "C" FLOW_API int continuation_evaluate(const Inputs* input,const float* weights,int hopeful,
                                               double threshold,double* out,int audit_draw,int audit_action,
                                               int audit_policy,double* trace,int limit) {
    const auto& in=*input;
    int n=0;
    for (int s=0;s<in.draws;++s) {
        const auto jobs=make_jobs(in,s);
        for (int a=0;a<in.actions;++a) for (int e=0;e<policies;++e) {
            const bool audited=s==audit_draw && a==audit_action && e==audit_policy;
            const int row=(s*in.actions+a)*policies+e;
            const int count=trajectory(in,jobs,a,e,weights,hopeful!=0,threshold,out+row*neural_metrics,
                                       audited?trace:nullptr,limit);
            if (count<0) return count;
            if (audited) n=count;
        }
    }
    return n;
}
