// Check that a dark victim's identity is absent from the opponent's successor observation.
// Test both movers and compare the predicted history and hash against the actual referee step.
#include "selfplay_search.hpp"
#include <iostream>
using namespace selfplay;
int main() {
  std::string b(90,'.'); b[4]='K'; b[85]='k'; constexpr std::string_view types="RRNNBBAACCPPPPP";
  for (int c=0;c<2;++c) for (int i=0;i<15;++i) b[game_detail::starts[c][i]]=types[i]+(c?'a'-'A':0);
  Rng walk(121),redeals(615),swaps(932);
  int cases=0, red=0,black=0,different=0,old_private=0,after_mover_swap=0;
  for(int game=0;game<30;++game){
    Game g(b);
    for(int ply=0;ply<55 && g.outcome()==2;ply++){
      const int v=1-g.turn();
      for(const auto a:g.legal()){
        if(!g.hidden(a%90))continue;
        auto hyp=g.redeal(redeals);
        if(hyp.hidden(a/90)){ const auto& own=hyp.own_hidden_identities();uint8_t kind=1+swaps.below(6);
          if(own[kind-1]){hyp.assign_dark(a/90,kind,swaps);++after_mover_swap;}
        }
        auto event=hyp.victim_blind_event(a);
        std::string predicted=hyp.packed(v);
        predicted.append(reinterpret_cast<const char*>(event.data()),event.size());
        auto hash=hyp.packed_hash(v)*game_detail::event_multiplier+game_detail::event_key(event);
        if(hyp.packed(0)!=hyp.packed(1))++old_private;
        const auto& enemy = hyp.opponent_hidden_identities();
        std::string first_visible;
        for(uint8_t id=1;id<=6;++id) if(enemy[id-1]) {
          auto changed=hyp; changed.assign_dark_target(a%90,id,swaps);
          if(changed.victim_blind_event(a)!=event)return 21;
          changed.step(a);
          if(changed.packed(v)!=predicted || changed.packed_hash(v)!=hash)return 23;
          if(changed.packed(g.turn()).back()!=1 || changed.packed(g.turn()).at(predicted.size()-2)!=id)return 24;
          if(!first_visible.empty() && first_visible!=changed.packed(g.turn()))++different;
          first_visible=changed.packed(g.turn());
          cases++;red+=g.turn()==0;black+=g.turn()==1;
        }
      }
      auto a=g.legal()[walk.below(g.legal().size())];g.step(a);
    }
  }
  std::cout<<"checked="<<cases<<" red="<<red<<" black="<<black<<" differing_root_private_outcomes="<<different<<" prior_privacy_roots="<<old_private<<" after_mover_swap="<<after_mover_swap<<"\n";
  if(!old_private||!after_mover_swap||!different||!red||!black)return 1;
}
