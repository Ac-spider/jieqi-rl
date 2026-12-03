// Build with the project's native and .deps/jqe/native/include on the include path,
// linking .deps/jqe/native/{rules,repetition,chase}.cpp. With -DOLD_SEARCH, print
// the same disabled-mode fingerprint from the previous version's headers.
#include "selfplay_search.hpp"
#include <bit>
#include <cmath>
#include <iostream>

namespace {
using namespace selfplay;
int16_t move(int from,int to) { return static_cast<int16_t>(from*90+to); }
void check(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
std::string layout() {
    std::string b(90,'.'); b[4]='K'; b[85]='k';
    constexpr std::string_view kinds="RRNNBBAACCPPPPP";
    for(int c=0;c<2;++c) for(size_t i=0;i<kinds.size();++i)
        b[game_detail::starts[c][i]]=kinds[i]+(c?'a'-'A':0);
    return b;
}
Game fixture(int player,bool alternate) {
    auto board=layout();
    if (alternate) std::swap(board[player ? 82 : 1],board[player ? 88 : 7]);
    Game g(board);
    if (player) {
        for(auto a:{move(19,82),move(54,45),move(25,88)}) g.step(a);
    } else {
        for(auto a:{move(27,36),move(64,1),move(35,44),move(70,7)}) g.step(a);
    }
    return g;
}
bool same_observation(const Game& a,const Game& b,int viewer) {
    const auto x=a.encode(viewer),y=b.encode(viewer);
    return a.packed(viewer)==b.packed(viewer) && a.packed_hash(viewer)==b.packed_hash(viewer)
           && x.board==y.board && x.global==y.global && x.history==y.history && x.legal==y.legal;
}
void mix(uint64_t& h,uint64_t v){h^=v;h*=1099511628211ULL;}
uint64_t search(const Game& g,int seed,bool h2) {
    Config c;c.selfplay=false;c.full={192,8};c.stratified_reveals=true;c.gumbel_scale=.35;
#ifndef OLD_SEARCH
    c.paired_private_histories=h2;
#else
    (void)h2;
#endif
    Engine e(c,seed);e.add_search(g,c.full);uint64_t fingerprint=14695981039346656037ULL;
    while(auto n=e.request(64)) {
        size_t w=0;for(size_t i=0;i<n;++i)w=std::max(w,e.row(i).legal.size());
        std::vector<float> logits(n*w),values(n);
        for(size_t i=0;i<n;++i){
            const auto& row=e.row(i);uint64_t obs=1234567;
            for(auto v:row.history)mix(obs,v);
            for(auto v:row.board)mix(obs,v);
            for(auto f:row.global)mix(obs,std::bit_cast<uint32_t>(f));
            mix(fingerprint,obs);
            // Depends on what the real viewer knows, including its private captures.
            values[i]=float(int(obs%1501)-750)/1000.f;
            for(size_t j=0;j<row.legal.size();++j)logits[i*w+j]=float((row.legal[j]*17)%19)/18.f;
        }
        e.respond(logits.data(),n,w,w,1,values.data(),1,0);
    }
    const auto& p=e.positions.at(0);
    check(std::accumulate(p.visits.begin(),p.visits.end(),0)==192,"incorrect visits");
    mix(fingerprint,p.selected);
    for(size_t i=0;i<p.visits.size();++i){
        mix(fingerprint,p.visits[i]);mix(fingerprint,std::bit_cast<uint32_t>(p.policy[i]));
        if(p.visits[i])mix(fingerprint,std::bit_cast<uint64_t>(p.action_q[i]));
    }
    return fingerprint;
}
#ifndef OLD_SEARCH
unsigned kind(const Game& g,int sq) {
    char p=g.truth().at(sq); if(p>='a' && p<='z')p-=32;
    const size_t id=game_detail::piece_codes.find(p);
    check(id>=1 && id<=6,"expected an unrevealed, non-royal piece");
    return static_cast<unsigned>(id-1);
}
void sampler(const Game& root,const Game& altered) {
    Rng rng(84501),moves(55681);
    unsigned distinct=0,no_live=0,changed_from_truth=0;
    for(int seed=0;seed<1024;++seed){
        Rng a(seed),b(seed);
        const auto anchor=root.redeal(a),other=altered.redeal(b);
        check(anchor.truth()==other.truth() && same_observation(anchor,other,0) && same_observation(anchor,other,1),
              "redeal depends on actual secret captured identities");
        changed_from_truth+=anchor.packed(1-root.turn())!=root.packed(1-root.turn());
        Game next=anchor.reshuffle_live(rng);
        check(same_observation(anchor,next,0) && same_observation(anchor,next,1),"reshuffle changed observed history");
        distinct+=anchor.truth()!=next.truth();
        for(int sq:game_detail::starts[root.turn()]) {
            if(!next.hidden(sq))continue;
            for(unsigned id=0;id<6;++id) {
                auto conditioned=next;
                if(!next.live_mover_identities()[id]){
                    // A kind can exist in the mover's belief only through past losses.
                    if(!next.own_hidden_identities()[id])continue;
                    bool threw=false;
                    try {conditioned.assign_dark(sq,id+1,moves,true);}
                    catch(const std::logic_error&) {threw=true;}
                    check(threw && same_observation(next,conditioned,1-root.turn()),"fixed past supplied a non-live identity");
                    ++no_live;continue;
                }
                conditioned.assign_dark(sq,id+1,moves,true);
                check(kind(conditioned,sq)==id && same_observation(next,conditioned,1) &&
                      same_observation(next,conditioned,0),"mover reveal changed fixed private history");
            }
            break;
        }
    }
    check(distinct>1000 && changed_from_truth>900 && no_live>0,"fixture missed important cases");
    // On one anchor, check two live squares' joint law in each color (without replacement),
    // and the independence of a red-black square pair under the conditional shuffle.
    const Game anchor=root.redeal(rng);
    std::array<std::vector<int>,2> squares;
    std::array<std::array<int,6>,2> counts{};
    std::array<std::array<std::array<int,6>,6>,3> hits{};
    for(int c=0;c<2;++c) for(int sq:game_detail::starts[c]) if(anchor.hidden(sq)){
        squares[c].push_back(sq);++counts[c][kind(anchor,sq)];
    }
    constexpr int trials=8192;
    for(int i=0;i<trials;++i) {
        auto g=anchor.reshuffle_live(rng);
        for(int c=0;c<2;++c) ++hits[c][kind(g,squares[c][0])][kind(g,squares[c][1])];
        ++hits[2][kind(g,squares[0][0])][kind(g,squares[1][0])];
    }
    for(int group=0;group<3;++group)for(int a=0;a<6;++a)for(int b=0;b<6;++b) {
        double p;
        if(group==2) p=double(counts[0][a])*counts[1][b]/(squares[0].size()*squares[1].size());
        else p=double(counts[group][a])*(counts[group][b]-(a==b))/
                (squares[group].size()*(squares[group].size()-1));
        check(std::abs(hits[group][a][b]-trials*p)<=1+6*std::sqrt(trials*p*(1-p)),"live shuffle failed frequency check");
    }
    std::cout<<"player="<<root.turn()<<" belief samples=1024 different private pasts from truth="<<changed_from_truth
             <<" changed live layouts="<<distinct<<" forbidden captured-only type checks="<<no_live
             <<" joint-distribution trials="<<trials<<"\n";
}
#endif
}
int main(){
 try{
    uint64_t fingerprint=14695981039346656037ULL;
    for(int player=0;player<2;++player){
        auto g=fixture(player,false),changed=fixture(player,true);
        check(g.turn()==player && same_observation(g,changed,player) && g.packed(1-player)!=changed.packed(1-player),
              "privacy fixture");
#ifndef OLD_SEARCH
        check(g.own_unseen_losses()==2,"two losses required");
        sampler(g,changed);
        unsigned active=0;
        Game ineligible(layout());
        if(player) ineligible.step(move(19,82));
        else {ineligible.step(move(27,36));ineligible.step(move(64,1));}
#endif
        for(int seed=0;seed<32;++seed){
            const auto old=search(g,seed,false);mix(fingerprint,old);
#ifndef OLD_SEARCH
            const auto h2=search(g,seed,true);
            check(h2==search(changed,seed,true),"active search leaks the actual private truth");
            check(search(ineligible,seed,false)==search(ineligible,seed,true),"H2 altered an ineligible root");
            active+=old!=h2;
#endif
        }
#ifndef OLD_SEARCH
        check(active>0,"eligible histories never changed search");std::cout<<"eligible active seeds="<<active<<"/32\n";
#endif
    }
    std::cout<<"disabled fingerprint="<<std::hex<<fingerprint<<"\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
