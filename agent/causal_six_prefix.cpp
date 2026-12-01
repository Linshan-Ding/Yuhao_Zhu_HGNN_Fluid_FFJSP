// Nonanticipativity before first revelation. The entire pre-arrival path is
// generated once per legal root, with no pointer to a scenario's future.
#include "future_beam.hpp"
#include <cstdint>

namespace six_prefix {
struct Snapshot { Position position; };
struct Menu { std::vector<Action> actions; bool conflict=false; };

Menu visible_menu(const Inputs& in, Position& p) {
    using Rank=std::tuple<int,double,int,int>;
    std::vector<std::pair<Rank,Action>> ordered;
    std::vector<bool> used(in.machines,false);
    Menu result;
    bool can_wait=false;
    for(int i=0;i<(int)p.jobs.size();++i) {
        auto& j=p.jobs[i];
        if(j.stage==in.stages || j.ready>p.now+eps) continue;
        if(p.now+in.remaining[j.product*(in.stages+1)+j.stage]>j.due) {j.stage=in.stages;continue;}
        const auto* d=times(in,j.product,j.stage);
        double idle=infinity,busy=infinity;int count=0;
        for(int m=in.stage_offset[j.stage];m<in.stage_offset[j.stage+1];++m) {
            if(d[m]<=0.)continue;
            if(p.free[m]<=p.now+eps) {
                result.conflict |= used[m] || count>0;used[m]=true;++count;
                idle=std::min(idle,p.now+d[m]);
                ordered.push_back({{j.product*in.stages+j.stage,j.due,i,m},{i,m}});
            } else busy=std::min(busy,p.free[m]+d[m]);
        }
        can_wait |= in.allow_wait && idle<infinity && busy+eps<idle;
    }
    std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    for(auto& x:ordered)result.actions.push_back(x.second);
    if(can_wait){result.actions.push_back(wait);result.conflict=true;}
    return result;
}

Action choose_public(const Inputs& original,const Position& p,const Menu& menu,int* calls) {
    if(!menu.conflict)return menu.actions.front();
    Inputs in=original;
    // The known-only solver may read its static route table, root workload
    // price and the menu below. No sampled release calendar can reach it.
    in.draws=0;in.future_limit=0;in.future_count=nullptr;in.future_product=nullptr;
    in.future_arrival=nullptr;in.future_due=nullptr;
    std::vector<int> jobs,machines;
    for(auto a:menu.actions){jobs.push_back(a.order);machines.push_back(a.machine);}
    in.actions=(int)jobs.size();in.first_order=jobs.data();in.first_machine=machines.data();
    double best=-infinity;int chosen=0;double out[beam_metrics];
    for(int k=0;k<in.actions;++k){
        search(in,p,k,4,2,out);++*calls;
        if(out[0]>best){best=out[0];chosen=k;}
    }
    return menu.actions[chosen];
}

std::vector<Snapshot> prearrival(const Inputs& in,const Position& start,Action first,int* calls) {
    auto p=start;
    bool waiting=first.order<0;
    if(!waiting)step(in,p,first);
    std::vector<Snapshot> path;
    for(;;) {
        while(!waiting){
            auto menu=visible_menu(in,p);
            if(menu.actions.empty())break;
            auto action=choose_public(in,p,menu,calls);
            if(action.order<0){waiting=true;break;}
            step(in,p,action);
        }
        path.push_back({p});
        double next=infinity;
        for(auto t:p.free)if(t>p.now+eps)next=std::min(next,t);
        if(next==infinity)break;
        p.now=next;waiting=false;
    }
    return path;
}

void append(const Inputs& in,int draw,Position& pos) {
    for(int j=0;j<in.future_count[draw];++j) {
        int i=draw*in.future_limit+j;
        pos.jobs.push_back({in.future_product[i],0,in.future_arrival[i],in.future_due[i],in.future_arrival[i]});
    }
}
}

extern "C" FLOW_API void prefix_forecast(const Inputs* ptr,double* values,std::int64_t* work) {
    const auto& in=*ptr;using namespace six_prefix;
    meter::dispatches=meter::waits=meter::advances=0;
    std::fill(work,work+5,0);
    Position root;root.free.assign(in.base_free,in.base_free+in.machines);
    for(int j=0;j<in.known;++j){
        root.jobs.push_back({in.known_product[j],in.known_stage[j],in.known_ready[j],in.known_due[j],0.});
        if(in.known_stage[j]==in.stages && in.known_ready[j]<=in.known_due[j]+eps){
            ++root.good;root.prompt+=in.scale/(in.scale+in.known_ready[j]);
        }
    }
    for(int a=0;a<in.actions;++a) {
        int calls=0;std::vector<Snapshot> history;
        history=prearrival(in,root,{in.first_order[a],in.first_machine[a]},&calls);
        work[3]+=calls;work[4]+=(int)history.size();
        for(int s=0;s<in.draws;++s){
            Position p=root;
            {
                const double reveal=in.future_count[s] ? in.future_arrival[s*in.future_limit] : infinity;
                int k=(int)history.size()-1;
                while(k>0 && history[k].position.now>=reveal-eps)--k;
                p=history[k].position;
                if(reveal<infinity)p.now=reveal;
            }
            append(in,s,p);
            search(in,p,-1,4,3,values+(s*in.actions+a)*beam_metrics);
        }
    }
    work[0]=meter::dispatches;work[1]=meter::waits;work[2]=meter::advances;
}
