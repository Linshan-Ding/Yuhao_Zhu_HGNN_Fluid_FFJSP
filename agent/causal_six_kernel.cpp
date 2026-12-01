// Exact differences of a fully causal known-only beam on one shared sampled
// stream. Once two strong continuations reach identical physics their later
// dispatches and rewards cancel, even if their elapsed action counts differ.
#include "closed_return_kernel.cpp"

namespace causal_six_backend {
using namespace closed_return_backend;

struct Cursor {
    Visible pos;
    Menus menu;
    size_t next=0;
    int steps=0;
};

struct Offsets {
    std::vector<int> parent,offset;
    explicit Offsets(int n):parent(n),offset(n,0) {
        std::iota(parent.begin(),parent.end(),0);
    }
    int root(int i) {
        if(parent[i]==i)return i;
        int old=parent[i];parent[i]=root(old);offset[i]+=offset[old];
        return parent[i];
    }
    // All path returns obey R[a]-R[b]=d after this equality is observed.
    bool join(int a,int b,int d) {
        int ra=root(a),rb=root(b);
        if(ra==rb)return offset[a]-offset[b]==d;
        parent[ra]=rb;offset[ra]=d-offset[a]+offset[b];
        return true;
    }
};

bool move(Cursor& c,Choice action,const std::vector<Arrival>& calendar,Rules& rule) {
    ++c.steps;++rule.work[physical_steps];
    if(action.id<0) { if(!advance_clock(c.pos,calendar,c.next))return false; }
    else if(!dispatch(c.pos,action,rule.model))return false;
    for(;;) {
        reveal(c.pos,calendar,c.next);release(c.pos,rule.model);
        c.menu=legal(c.pos,rule);
        if(!c.menu.actions.empty() || !advance_clock(c.pos,calendar,c.next))return true;
    }
}

int differences(const Inputs& in,const int* ids,const Visible& origin,const std::vector<Arrival>& calendar,
                Rules& rule,int limit,int* margins,std::int64_t* audit) {
    const int n=in.actions,terminal=n;
    std::vector<Cursor> cursors(n,Cursor{origin,{}});
    Offsets outcome(n+1);
    // For a single sampled calendar, a public state already determines which
    // releases remain. The continuation uses no elapsed decision budget. The
    // outer Python caller checks a conservative bound before allowing joins
    // across unequal decision counts.
    std::map<Key,std::pair<int,int>> visited;
    auto record=[&](int i)->bool {
        Cursor& c=cursors[i];
        if(c.menu.actions.empty()) {
            ++audit[0];return outcome.join(i,terminal,c.pos.good);
        }
        auto entry=visited.emplace(public_key(c.pos),std::make_pair(i,c.pos.good));
        if(!entry.second) {
            const auto previous=entry.first->second;
            if(outcome.root(i)!=outcome.root(previous.first))++audit[1];
            return outcome.join(i,previous.first,c.pos.good-previous.second);
        }
        return true;
    };
    for(int i=0;i<n;++i) {
        Choice first{in.first_order[i]<0?-1:ids[in.first_order[i]],in.first_machine[i]};
        if(!move(cursors[i],first,calendar,rule))return -3;
        if(!record(i))return -4;
    }
    for(;;) {
        bool all=true;
        for(int i=1;i<n;++i)if(outcome.root(i)!=outcome.root(0)){all=false;break;}
        if(all)break;
        std::vector<int> active;
        for(int i=0;i<n;++i) {
            const int r=outcome.root(i);
            if(r==outcome.root(terminal))continue;
            bool taken=false;
            for(int other:active)if(outcome.root(other)==r){taken=true;break;}
            if(!taken)active.push_back(i);
        }
        for(int i:active) {
            if(outcome.root(i)==outcome.root(terminal))continue;
            Cursor& c=cursors[i];
            if(c.steps>=limit)return -1;
            const Key key=public_key(c.pos);
            const Choice selected=choose_visible(c.pos,c.menu,key,rule);
            if(!move(c,selected,calendar,rule))return -3;
            if(!record(i))return -4;
        }
    }
    outcome.root(0);
    for(int i=0;i<n;++i) {
        outcome.root(i);margins[i]=outcome.offset[i]-outcome.offset[0];
        audit[3]=std::max(audit[3],static_cast<std::int64_t>(cursors[i].steps));
    }
    if(outcome.root(0)!=outcome.root(terminal))++audit[2];
    return 0;
}

}

extern "C" FLOW_API int coupled_differences(const Inputs* params,const int* known_ids,int seen,double now,
        double first,double takt,int hopeful,double threshold,int limit,int width,int depth,
        int* output,std::int64_t* dispatch_wait) {
    using namespace causal_six_backend;
    const Inputs& in=*params;
    std::int64_t work[total_work_fields]{};
    std::int64_t audit[4]{};
    closed_return_meter::dispatches=closed_return_meter::waits=0;
    Rules rule(in,first,takt,threshold,width,depth,hopeful!=0,true,work);
    Visible origin{now,seen,0,{},std::vector<double>(in.base_free,in.base_free+in.machines)};
    for(int i=0;i<in.known;++i)
        origin.jobs.push_back({known_ids[i],in.known_product[i],in.known_stage[i],in.known_ready[i],in.known_due[i]});
    for(int s=0;s<in.draws;++s) {
        std::vector<Arrival> calendar;
        for(int j=0;j<in.future_count[s];++j) {
            const int k=s*in.future_limit+j;
            calendar.push_back({in.future_arrival[k],{seen+j,in.future_product[k],0,
                in.future_arrival[k],in.future_due[k]}});
        }
        std::stable_sort(calendar.begin(),calendar.end(),[](const Arrival& a,const Arrival& b){return a.time<b.time;});
        int result=differences(in,known_ids,origin,calendar,rule,limit,output+s*in.actions,audit);
        if(result<0)return result;
    }
    *dispatch_wait=closed_return_meter::dispatches+closed_return_meter::waits;
    return 0;
}
