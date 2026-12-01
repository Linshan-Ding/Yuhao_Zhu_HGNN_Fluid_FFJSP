// Closed-loop option search. Both the learned scorer and its fixed ablation use
// exactly the same node generator, option budget, event rules, and MLP kernel.
#include "neural_continuation_kernel.cpp"
#include <map>

namespace {
constexpr int option_policy=4, option_policies=5;
struct Work {
    long long unique=0,hits=0,options=0,inner_rollouts=0,inner_steps=0;
    long long inner_net_calls=0,inner_net_actions=0,searches=0,move_changes=0,controller_changes=0;
    long long proposal_net_calls=0,proposal_net_actions=0;
};

struct Play {
    std::vector<Order> jobs;
    std::vector<double> free;
    double now=0.0,prompt=0.0,consumed=0.0;
};

bool equal_move(Action a,Action b) {return a.order==b.order && a.machine==b.machine;}

bool play(const Inputs& in,Play& x,Action move,int known) {
    if (move.order<0) {
        double event=infinity;
        for (double t:x.free) if (t>x.now+eps) event=std::min(event,t);
        for (int k=known;k<static_cast<int>(x.jobs.size());++k)
            if (x.jobs[k].arrival>x.now+eps) event=std::min(event,x.jobs[k].arrival);
        if (event==infinity) return false;
        x.now=event;
    } else {
        auto& o=x.jobs[move.order];
        const double d=times(in,o.product,o.stage)[move.machine];
        o.ready=x.free[move.machine]=x.now+d;
        o.cost+=d*in.price[move.machine];
        x.consumed+=d*in.price[move.machine];
        ++o.stage;
        if (o.stage==in.stages && o.ready<=o.due+eps) {
            o.success=true;
            x.prompt+=in.scale/(in.scale+o.ready);
        }
    }
    return true;
}

void outcome(const Inputs& in,const Play& x,int known,double* out) {
    double good=0,future=0,waste=0,clear=0;
    for (int k=0;k<static_cast<int>(x.jobs.size());++k) {
        good+=x.jobs[k].success;
        future+=k>=known && x.jobs[k].success;
        if (!x.jobs[k].success) waste+=x.jobs[k].cost;
    }
    for(int m=0;m<in.machines;++m) clear+=in.price[m]*x.free[m];
    out[0]=good;
    out[1]=good+0.12*x.prompt-in.pressure*(0.8*x.consumed+0.2*clear);
    out[2]=waste;out[3]=x.consumed;out[4]=future;out[5]=clear;
}

struct Scorer {
    const float* weights;
    bool hopeful;
    double threshold;
};

Action follow(const Inputs& in,Play& x,int policy,Scorer scorer,double* counts) {
    if (policy<experts) return choose(in,x.jobs,x.free,x.now,policy);
    return Frame(in,x.jobs,x.free,x.now).select(scorer.weights,scorer.hopeful,scorer.threshold,counts);
}

struct Return {double count, value;};

Return visible_rollout(const Inputs& in,const Play& prefix,Action first,int policy,Scorer scorer,Work& work) {
    Play x=prefix;
    double totals[neural_metrics]={};
    Action a=first;
    for (;;) {
        if (a.order!=advance.order) ++work.inner_steps;
        if (!play(in,x,a,static_cast<int>(x.jobs.size()))) break;
        a=follow(in,x,policy,scorer,totals);
    }
    outcome(in,x,static_cast<int>(x.jobs.size()),totals);
    work.inner_net_calls+=static_cast<long long>(totals[8]);
    work.inner_net_actions+=static_cast<long long>(totals[9]);
    ++work.inner_rollouts;
    return {totals[0],totals[1]};
}

bool competes(const Frame& frame) {
    if (frame.legal.size()<2) return false;
    std::vector<bool> used(frame.in.machines,false);
    int previous=-1;
    for (auto a:frame.legal) {
        if (a.order<0 || a.order==previous || used[a.machine]) return true;
        used[a.machine]=true;
        previous=a.order;
    }
    return false;
}

struct Selection {Action move;int policy;bool move_changed;};
struct Node {std::array<Selection,policies> selected;};
using Cache=std::map<std::vector<double>,Node>;

Node solve_visible(const Inputs& in,Play& prefix,int width,Scorer scorer,Work& work) {
    Frame frame(in,prefix.jobs,prefix.free,prefix.now);
    std::array<Action,policies> proposal;
    std::vector<Action> moves;
    auto add=[&](Action a) {
        if (std::none_of(moves.begin(),moves.end(),[&](Action b){return equal_move(a,b);}))
            moves.push_back(a);
    };
    double counts[neural_metrics]={};
    for (int e=0;e<policies;++e) {
        proposal[e]=(e==experts) ? frame.select(scorer.weights,scorer.hopeful,scorer.threshold,counts)
                                 : choose(in,prefix.jobs,prefix.free,prefix.now,e);
        add(proposal[e]);
    }
    work.proposal_net_calls+=static_cast<long long>(counts[8]);
    work.proposal_net_actions+=static_cast<long long>(counts[9]);
    if (frame.legal.back().order<0) add(wait);
    // Fill any unoccupied slots by physically feasible, low-delay starts.
    // Eligibility and the wait rule have already been checked by Frame.
    std::vector<std::pair<std::tuple<bool,double,double,int,int>,Action>> other;
    for (auto a:frame.legal) if (a.order>=0) {
        float row[local_dim];
        frame.features(a,row);
        other.push_back({{row[5]<0.0f,row[6]+row[10]+row[7],row[4],a.order,a.machine},a});
    }
    std::sort(other.begin(),other.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    for (const auto& entry:other) {
        if (static_cast<int>(moves.size())>=width) break;
        add(entry.second);
    }
    work.options+=moves.size();
    std::vector<std::array<Return,policies>> values(moves.size());
    for (size_t b=0;b<moves.size();++b)
        for (int p=0;p<policies;++p) values[b][p]=visible_rollout(in,prefix,moves[b],p,scorer,work);
    Node node;
    for (int incumbent=0;incumbent<policies;++incumbent) {
        size_t anchor=0;
        while (!equal_move(moves[anchor],proposal[incumbent])) ++anchor;
        const Return baseline=values[anchor][incumbent];
        size_t best=anchor;
        int policy=incumbent;
        for (size_t b=0;b<moves.size();++b) for(int p=0;p<policies;++p) {
            const Return trial=values[b][p], prior=values[best][policy];
            if (trial.count>=baseline.count &&
                (trial.value>prior.value+1e-10 ||
                 (trial.value>=prior.value && trial.count>prior.count))) {best=b;policy=p;}
        }
        node.selected[incumbent]={moves[best],policy,!equal_move(moves[best],proposal[incumbent])};
    }
    return node;
}

Selection improve_visible(const Inputs& in,const Play& world,int incumbent,int width,
                          Scorer scorer,Cache& cache,Work& work) {
    // Only revealed unfinished orders enter the key and evaluator. Keep the
    // root clock for the promptness and machine-clearance terms in every return.
    Play observed;
    observed.free=world.free;observed.now=world.now;
    std::vector<int> original;
    std::vector<double> key{world.now};
    key.insert(key.end(),world.free.begin(),world.free.end());
    for (int k=0;k<static_cast<int>(world.jobs.size());++k) {
        const auto& o=world.jobs[k];
        if (o.arrival>world.now+eps || o.stage==in.stages) continue;
        const double ready=std::max(o.ready,world.now);
        observed.jobs.push_back({o.product,o.stage,ready,o.due,0.0});
        original.push_back(k);
        key.insert(key.end(),{double(o.product),double(o.stage),ready,o.due});
    }
    auto it=cache.find(key);
    if (it==cache.end()) {
        auto node=solve_visible(in,observed,width,scorer,work);
        it=cache.emplace(std::move(key),std::move(node)).first;
        ++work.unique;
    } else ++work.hits;
    Selection decision=it->second.selected[incumbent];
    if (decision.move.order>=0) decision.move.order=original[decision.move.order];
    ++work.searches;
    work.move_changes+=decision.move_changed;
    work.controller_changes+=decision.policy!=incumbent;
    return decision;
}

int executed(const Inputs& in,const std::vector<Order>& jobs,int root,int start_policy,int width,int depth,
             Scorer scorer,Cache& cache,Work& work,double* out,double* trace,int limit) {
    Play x;
    x.jobs=jobs;x.free.assign(in.base_free,in.base_free+in.machines);
    for (auto& o:x.jobs) if (o.stage==in.stages && o.ready<=o.due+eps) {
        o.success=true;
        x.prompt+=in.scale/(in.scale+o.ready);
    }
    Action a{in.first_order[root],in.first_machine[root]};
    int used=0,policy=start_policy,recorded=0;
    bool first=true;
    std::fill(out,out+neural_metrics,0.0);
    for (;;) {
        if (a.order!=advance.order) {
            if (!first) {++out[6];if(a.order<0) ++out[7];}
            first=false;
            if (trace) {
                if (recorded>=limit) return -1;
                trace[3*recorded]=x.now;trace[3*recorded+1]=a.order;trace[3*recorded+2]=a.machine;
                ++recorded;
            }
        }
        if (!play(in,x,a,in.known)) break;
        if (used<depth) {
            Frame frame(in,x.jobs,x.free,x.now);
            if (competes(frame)) {
                const auto selected=improve_visible(in,x,policy,width,scorer,cache,work);
                a=selected.move;policy=selected.policy;++used;
            } else if (frame.legal.empty()) a=advance;
            else if (frame.legal.size()==1) a=frame.legal.front();
            else if (policy==experts) a=frame.select(scorer.weights,scorer.hopeful,scorer.threshold,out);
            else a=choose(in,x.jobs,x.free,x.now,policy);
        } else a=follow(in,x,policy,scorer,out);
    }
    outcome(in,x,in.known,out);
    return recorded;
}
}

extern "C" FLOW_API int option_evaluate(const Inputs* input,const float* weights,int hopeful,double threshold,
                                        int width,int depth,double* out,long long* totals,int audit_draw,
                                        int audit_action,int audit_policy,double* trace,int limit) {
    const auto& in=*input;
    Scorer scorer{weights,hopeful!=0,threshold};
    Cache cache;
    Work work;
    int recorded=0;
    std::vector<int> initial_policy(in.actions,0);
    for (int s=0;s<in.draws;++s) {
        const auto jobs=make_jobs(in,s);
        for (int a=0;a<in.actions;++a) {
            double* row=out+(s*in.actions+a)*option_policies*neural_metrics;
            for (int p=0;p<policies;++p) {
                bool audit=s==audit_draw && a==audit_action && p==audit_policy;
                double* v=row+p*neural_metrics;
                int n=trajectory(in,jobs,a,p,weights,hopeful!=0,threshold,v,audit?trace:nullptr,limit);
                if (n<0) return n;
                if (audit) recorded=n;
                if (s==0) {
                    const double* best=row+initial_policy[a]*neural_metrics;
                    if (std::tie(v[1],v[0])>std::tie(best[1],best[0])) initial_policy[a]=p;
                }
            }
            bool audit=s==audit_draw && a==audit_action && audit_policy==option_policy;
            int n=executed(in,jobs,a,initial_policy[a],width,depth,scorer,cache,work,
                           row+option_policy*neural_metrics,audit?trace:nullptr,limit);
            if (n<0) return n;
            if (audit) recorded=n;
        }
    }
    const long long counts[]={work.unique,work.hits,work.options,work.inner_rollouts,work.inner_steps,
                              work.inner_net_calls,work.inner_net_actions,work.searches,work.move_changes,
                              work.controller_changes,work.proposal_net_calls,work.proposal_net_actions};
    std::copy(counts,counts+12,totals);
    return recorded;
}
