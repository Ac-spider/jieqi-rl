// Paired arena for tree-key experiments with the fixed material evaluator of history_match.cpp.
// Standard input: whitespace-separated <uint64_seed> <90-character truth_board> rows.
// Output CSV: seed, trial color (0 red/1 black), twice trial score, plies, cap flag.
// stderr at the end: per-side search diagnostics (network rows, leaf depth histogram).
// Modes: 0 original keys, 3 paired private histories, 4 public opponent keys, 5 root-relative keys.
#include "selfplay_search.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
using namespace selfplay;

constexpr double material[7] = {0, 9, 4, 2, 2, 4.5, 1};

struct Score {
    double value;
    double dark;
};
Score position_value(const Encoded& row, bool positional) {
    double value = 0, enemy_dark = 0;
    for (int side = 0; side < 2; ++side) {
        const auto* features = row.global.data() + 8 * side;
        double weight = 0, pieces = 0;
        for (int k = 0; k < 6; ++k) {
            double count = features[k] * game_detail::pool_inventory[k];
            pieces += count;
            weight += count * material[k + 1];
        }
        const double mean = weight / std::max(1., pieces);
        value += (side ? -1 : 1) * mean * features[6] * 15.;
        if (side) enemy_dark = mean;
    }
    for (int pos = 0; pos < 90; ++pos) {
        int id = row.board[pos];
        if (id < 1 || id > 14) continue;
        int side = id > 7, k = id - 7 * side;
        if (k == 7) continue;
        double amount = material[k];
        if (positional) {
            int advance = side ? 9 - pos / 9 : pos / 9;
            int center = 4 - std::abs(4 - pos % 9);
            if (k == 6) amount += .15 * advance + .30 * (advance > 4);
            else if (k == 2 || k == 5) amount += .07 * center;
        }
        value += (side ? -1 : 1) * amount;
    }
    return {std::tanh(value / 12), enemy_dark};
}

struct Player {
    int mode = 0;
    int sims = 192;
    int candidates = 8;
    double fpu = -1;
    double c_puct = 1.5;
    bool world_per_sim = false;
};

struct Stats {
    uint64_t searches = 0, rows = 0, simulations = 0;
    std::array<uint64_t, 16> leaves{}, terminals{};
    double seconds = 0;
};

int select_move(const Game& game, const Player& player, bool positional, uint64_t seed, Stats& stats) {
    const auto start = std::chrono::steady_clock::now();
    Config config;
    config.selfplay = false;
    config.c_scale = .45;
    config.gumbel_scale = 0;
    config.c_puct = player.c_puct;
    config.stratified_reveals = true;
    config.paired_private_histories = player.mode == 3;
    config.tree_keys = player.mode == 4 ? 1 : player.mode == 5 ? 2 : 0;
    config.fpu_reduction = player.fpu;
    config.world_per_simulation = player.world_per_sim;
    Engine engine(config, seed);
    engine.add_search(game, {player.sims, player.candidates, 0});
    while (auto n = engine.request(256)) {
        size_t width = 0;
        for (size_t i = 0; i < n; ++i) width = std::max(width, engine.row(i).legal.size());
        std::vector<float> logits(width * n), values(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& row = engine.row(i);
            auto score = position_value(row, positional);
            values[i] = score.value;
            for (size_t j = 0; j < row.legal.size(); ++j) {
                int dest = row.legal[j] % 90, from = row.legal[j] / 90;
                if (row.black) {
                    dest = game_detail::flip(dest);
                    from = game_detail::flip(from);
                }
                const int id = row.board[dest];
                double gain = id >= 21 ? score.dark : (id >= 8 && id <= 13 ? material[id - 7] : 0.);
                double prior = gain / 5;
                if (positional) {
                    prior += .022 * (dest / 9 - from / 9);
                    prior += .015 * (std::abs(4 - from % 9) - std::abs(4 - dest % 9));
                    prior += .05 * (row.board[from] >= 15);
                }
                logits[i * width + j] = prior;
            }
        }
        stats.rows += n;
        engine.respond(logits.data(), n, width, width, 1, values.data(), 1, 0);
    }
    if (engine.simulations() != static_cast<uint64_t>(player.sims)) throw std::runtime_error("wrong search budget");
    ++stats.searches;
    stats.simulations += engine.simulations();
    for (int d = 0; d < 16; ++d) {
        stats.leaves[d] += engine.leaf_depths()[d];
        stats.terminals[d] += engine.terminal_depths()[d];
    }
    stats.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return engine.positions.at(0).selected;
}

void report(const char* name, const Stats& s) {
    uint64_t leaves = 0;
    double depth = 0;
    for (int d = 0; d < 16; ++d) {
        leaves += s.leaves[d];
        depth += d * static_cast<double>(s.leaves[d]);
    }
    std::cerr << name << ": searches " << s.searches << ", sims " << s.simulations << ", rows " << s.rows
              << ", seconds " << std::fixed << std::setprecision(1) << s.seconds << std::setprecision(4)
              << ", leaves " << leaves << ", mean leaf depth " << (leaves ? depth / leaves : 0)
              << ", depth1 share " << (leaves ? s.leaves[1] / static_cast<double>(leaves) : 0) << "\n  leaf depth";
    for (int d = 1; d < 16; ++d) std::cerr << ' ' << s.leaves[d];
    std::cerr << "\n  terminal depth";
    for (int d = 1; d < 16; ++d) std::cerr << ' ' << s.terminals[d];
    std::cerr << '\n';
}

int main(int argc, char** argv) {
    // Options: --{base,trial}-{mode,sims,k,fpu,cpuct} VALUE, --positional 0|1, --shard I --count N.
    std::map<std::string, std::string> options;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string name = argv[i];
        if (name.rfind("--", 0) != 0) {
            std::cerr << "options are --name value pairs\n";
            return 2;
        }
        options[name.substr(2)] = argv[i + 1];
    }
    if (argc % 2 == 0) {
        std::cerr << "usage: key_match [--base-mode M] [--trial-mode M] [--base-sims N] [--trial-sims N] [--base-k K]"
                     " [--trial-k K] [--base-fpu F] [--trial-fpu F] [--base-cpuct C] [--trial-cpuct C]"
                     " [--positional 0|1] [--shard I --count N] < deals.txt\n"
                  << "modes: 0 original keys, 3 paired private histories, 4 public opponent keys, 5 root-relative keys\n";
        return 2;
    }
    const auto get = [&](const std::string& name, const std::string& fallback) {
        const auto it = options.find(name);
        return it == options.end() ? fallback : it->second;
    };
    Player base, trial;
    for (auto [player, prefix] : std::initializer_list<std::pair<Player*, std::string>>{{&base, "base-"}, {&trial, "trial-"}}) {
        player->mode = std::stoi(get(prefix + "mode", "0"));
        player->sims = std::stoi(get(prefix + "sims", "192"));
        player->candidates = std::stoi(get(prefix + "k", "8"));
        player->fpu = std::stod(get(prefix + "fpu", "-1"));
        player->c_puct = std::stod(get(prefix + "cpuct", "1.5"));
        player->world_per_sim = get(prefix + "worlds", "block") == "sim";
    }
    const bool positional = get("positional", "0") != "0";
    const int shard = std::stoi(get("shard", "0"));
    const int count = std::stoi(get("count", "1"));
    Stats base_stats, trial_stats;
    uint64_t seed;
    std::string board;
    for (int index = 0; std::cin >> seed >> board; ++index) {
        if (index % count != shard) continue;
        for (int trial_side : {0, 1}) {
            Game game(board);
            int ply = 0;
            for (; ply < 400 && game.outcome() == 2; ++ply) {
                auto stream = game_detail::mix(game_detail::mix(seed) ^ static_cast<unsigned>(ply));
                const bool trial_turn = game.turn() == trial_side;
                int move = select_move(game, trial_turn ? trial : base, positional, stream,
                                       trial_turn ? trial_stats : base_stats);
                game.step(move);
            }
            int outcome = game.outcome();
            bool capped = outcome == 2;
            int score2 = capped ? 1 : 1 + (trial_side ? -outcome : outcome);
            std::cout << seed << ',' << trial_side << ',' << score2 << ',' << ply << ',' << capped << std::endl;
        }
    }
    report("base", base_stats);
    report("trial", trial_stats);
}
