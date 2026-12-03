// Run two search settings on the same deals, exchanging colors for the second game.
// Standard input: whitespace-separated <uint64_seed> <90-character truth_board> rows.
// Output CSV: seed, trial color (0 red/1 black), twice trial score, plies, cap flag.
// Modes: 0 reference, 1 focal captures, 2 revisited captures, 3 paired private histories.
#include "selfplay_search.hpp"
#include <iostream>
#include <iomanip>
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

struct Mode {int capture; int sims;};
int select_move(const Game& game, Mode mode, int candidates, bool positional, uint64_t seed) {
    Config config;
    config.selfplay = false;
    config.c_scale = .45;
    config.gumbel_scale = 0;
    config.stratified_reveals = true;
    config.stratified_captures = mode.capture == 1;
    config.capture_revisits_only = mode.capture == 2;
    config.paired_private_histories = mode.capture == 3;
    Engine engine(config, seed);
    engine.add_search(game, {mode.sims, candidates, 0});
    while (auto n = engine.request(256)) {
        size_t width = 0;
        for (size_t i = 0; i < n; ++i) width = std::max(width, engine.row(i).legal.size());
        std::vector<float> logits(width * n), values(n);
        for (size_t i = 0; i < n; ++i) {
            const auto& row = engine.row(i);
            auto score = position_value(row, positional);
            values[i] = score.value;
            for(size_t j = 0; j < row.legal.size(); ++j) {
                int dest = row.legal[j] % 90, from = row.legal[j] / 90;
                if (row.black) {dest = game_detail::flip(dest); from = game_detail::flip(from);}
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
        engine.respond(logits.data(), n, width, width, 1, values.data(), 1, 0);
    }
    if (engine.simulations() != static_cast<uint64_t>(mode.sims)) throw std::runtime_error("wrong search budget");
    return engine.positions.at(0).selected;
}
int main(int argc, char** argv) {
    if (argc != 7) {
        std::cerr << "usage: history_match BASE_SIMS TRIAL_SIMS CANDIDATES BASE_MODE TRIAL_MODE POSITIONAL < deals.txt\n"
                  << "modes: 0 reference, 1 focal capture, 2 revisited capture, 3 paired private histories; positional: 0 or 1\n";
        return 2;
    }
    Mode base{std::stoi(argv[4]), std::stoi(argv[1])};
    Mode trial{std::stoi(argv[5]), std::stoi(argv[2])};
    int k = std::stoi(argv[3]); bool positional = std::stoi(argv[6]) != 0;
    uint64_t seed; std::string board;
    while (std::cin >> seed >> board) {
        for (int trial_side : {0, 1}) {
            Game game(board);
            int ply = 0;
            for (; ply < 400 && game.outcome() == 2; ++ply) {
                auto stream = game_detail::mix(game_detail::mix(seed) ^ static_cast<unsigned>(ply));
                int move = select_move(game, game.turn() == trial_side ? trial : base, k, positional, stream);
                game.step(move);
            }
            int outcome = game.outcome(); bool capped = outcome == 2;
            int score2 = capped ? 1 : 1 + (trial_side ? -outcome : outcome);
            std::cout << seed << ',' << trial_side << ',' << score2 << ',' << ply << ',' << capped << '\n';
        }
    }
}
