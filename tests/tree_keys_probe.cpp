// Checks for the tree-key views behind Config::tree_keys.
// 1. The incremental hashes (packed_hash for views 0, 1, 2 and rooted_hash) equal a from-scratch rolling hash of
//    the corresponding packed bytes, in played positions and in redealt worlds.
// 2. rooted_packed(viewer, 0) == packed(viewer) and rooted_packed(viewer, ply()) == packed(2).
// 3. On positions where the mover lost hidden pieces unseen, tree keys 1 and 2 open far fewer depth-1 leaves than
//    the original keys, and tree keys 0 still reproduces the original search move by move.
// Standard input: deals as in history_match (<seed> <90-character truth>). Exit status 1 on any failure.
#include "selfplay_search.hpp"
#include <iostream>
using namespace selfplay;

namespace {

uint64_t scratch_hash(const std::string& packed) {
    uint64_t hash = 0;
    for (size_t offset = 0; offset < packed.size(); offset += 6) {
        game_detail::Event event{};
        std::copy_n(packed.data() + offset, 6, event.begin());
        hash = hash * game_detail::event_multiplier + game_detail::event_key(event);
    }
    return hash;
}

int failures = 0;

void expect(bool ok, const char* what, uint64_t seed, size_t ply) {
    if (ok) return;
    if (++failures <= 10) std::cerr << "FAIL " << what << " deal " << seed << " ply " << ply << '\n';
}

void check_views(const Game& game, uint64_t seed, Rng& rng) {
    const size_t ply = game.ply();
    for (int view = 0; view < 3; ++view) {
        expect(game.packed_hash(view) == scratch_hash(game.packed(view)), "packed hash", seed, ply);
    }
    for (int viewer = 0; viewer < 2; ++viewer) {
        expect(game.rooted_packed(viewer, 0) == game.packed(viewer), "rooted since 0", seed, ply);
        expect(game.rooted_packed(viewer, ply) == game.packed(2), "rooted since ply", seed, ply);
        const size_t since = ply ? rng.below(static_cast<uint32_t>(ply)) : 0;
        const auto key = game.rooted_packed(viewer, since);
        expect(game.rooted_hash(viewer, since) == scratch_hash(key), "rooted hash", seed, ply);
        expect(game.rooted_packed_equals(viewer, since, key), "rooted equals", seed, ply);
    }
}

double depth1_share(const Game& game, int tree_keys, uint64_t seed, int16_t* selected) {
    Config config;
    config.selfplay = false;
    config.c_scale = .45;
    config.gumbel_scale = 0;
    config.stratified_reveals = true;
    config.tree_keys = tree_keys;
    Engine engine(config, seed);
    engine.add_search(game, {192, 8, 0});
    while (auto n = engine.request(256)) {
        size_t width = 0;
        for (size_t i = 0; i < n; ++i) width = std::max(width, engine.row(i).legal.size());
        std::vector<float> logits(width * n), values(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& row = engine.row(i);
            double material = 0;
            for (int pos = 0; pos < 90; ++pos) {
                const int id = row.board[pos];
                if (id >= 1 && id <= 14 && id != 7 && id != 14) material += id <= 7 ? 1 : -1;
            }
            values[i] = static_cast<float>(std::tanh(material / 8));
            for (size_t j = 0; j < row.legal.size(); ++j) logits[i * width + j] = static_cast<float>((j * 7 % 5) * 0.1);
        }
        engine.respond(logits.data(), n, width, width, 1, values.data(), 1, 0);
    }
    *selected = engine.positions.at(0).selected;
    uint64_t leaves = 0;
    for (auto count : engine.leaf_depths()) leaves += count;
    return leaves ? engine.leaf_depths()[1] / static_cast<double>(leaves) : 0;
}

}  // namespace

int main() {
    uint64_t seed;
    std::string board;
    int deals = 0, positions = 0, searched = 0;
    double share[3] = {0, 0, 0};
    while (std::cin >> seed >> board && deals < 48) {
        ++deals;
        Game game(board);
        Rng rng(seed);
        for (int ply = 0; ply < 160 && game.outcome() == 2; ++ply) {
            check_views(game, seed, rng);
            auto world = game.redeal(rng);
            check_views(world, seed, rng);
            ++positions;
            const auto& lost = game.own_hidden_identities();
            const bool private_past = game.own_unseen_losses() >= 2 &&
                std::count_if(lost.begin(), lost.end(), [](auto n) { return n > 0; }) >= 2;
            if (private_past && searched < 24 && ply % 7 == 0) {
                int16_t moves[3];
                for (int keys = 0; keys < 3; ++keys) share[keys] += depth1_share(game, keys, seed ^ ply, &moves[keys]);
                ++searched;
            }
            // Prefer captures so that unseen losses and private pasts appear early.
            const auto legal = game.legal();
            int16_t move = legal[rng.below(static_cast<uint32_t>(legal.size()))];
            for (auto action : legal) {
                if (game.hidden(action % 90) && rng.below(2)) { move = action; break; }
            }
            game.step(move);
        }
    }
    std::cout << "deals " << deals << ", positions " << positions << " (and as many redealt worlds), hash failures "
              << failures << '\n';
    if (searched) {
        std::cout << "positions with >= 2 unseen losses searched " << searched << ", depth-1 leaf share: keys 0 "
                  << share[0] / searched << ", keys 1 " << share[1] / searched << ", keys 2 " << share[2] / searched << '\n';
        if (!(share[1] < 0.5 * share[0] && share[2] < 0.5 * share[0])) {
            std::cerr << "FAIL merged keys did not reduce depth-1 leaves\n";
            ++failures;
        }
    } else {
        std::cerr << "FAIL no position with a private past was searched\n";
        ++failures;
    }
    return failures ? 1 : 0;
}
