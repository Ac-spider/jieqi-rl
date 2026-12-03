// Build from the project root (C++20), then run the binary with an optional number of seeds:
// c++ -O2 -std=c++20 -Inative -I.deps/jqe/native/include tests/hidden_capture_probe.cpp .deps/jqe/native/{rules,chase,repetition}.cpp -o /tmp/hidden_capture_probe
#include "selfplay_search.hpp"

#include <array>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {

using selfplay::Budget;
using selfplay::Config;
using selfplay::Encoded;
using selfplay::Engine;
using selfplay::Game;
using selfplay::Rng;
using selfplay::game_detail::flip;
using selfplay::game_detail::pool_inventory;

constexpr int16_t move(int from, int to) { return static_cast<int16_t>(from * 90 + to); }
constexpr auto capture = move(19, 82);   // b2 takes b9
constexpr auto capture2 = move(25, 88);  // h2 takes h9
constexpr auto quiet = move(19, 28);     // b2 goes to b3
constexpr int black_king_move = move(85, 76);

void require(bool condition, const char* context) {
    if (!condition) throw std::runtime_error(context);
}

std::string setup() {
    std::string board(90, '.');
    board[4] = 'K';
    board[85] = 'k';
    constexpr std::string_view inventory = "RRNNBBAACCPPPPP";
    for (int side = 0; side < 2; ++side) {
        for (size_t i = 0; i < inventory.size(); ++i) {
            board[selfplay::game_detail::starts[side][i]] = inventory[i] + (side ? 'a' - 'A' : 0);
        }
    }
    return board;
}

int kind(const Game& world, int square) {
    const char piece = static_cast<char>(std::toupper(world.truth().at(square)));
    const auto i = selfplay::game_detail::piece_codes.find(piece);
    require(i >= 1 && i <= 6, "expected a sampled hidden identity");
    return static_cast<int>(i) - 1;
}

void check_private_step(const Game& world, int16_t action) {
    Game next = world;
    const int capturer = next.turn();
    const int victim = kind(next, action % 90);
    const int reveal = next.hidden(action / 90) ? kind(next, action / 90) + 1 : 0;
    next.step(action);
    for (int viewer = 0; viewer < 2; ++viewer) {
        const auto history = next.packed(viewer);
        const auto event = history.size() - 6;
        require(history[event + 3] == reveal, "both sides must see the reveal");
        require(history[event + 5] == 1, "capture must be marked as face down");
        require(history[event + 4] == (viewer == capturer ? victim + 1 : selfplay::game_detail::unknown_capture),
                "a capture must be visible only to the capturer");
    }
}

// Directly measure the conditional sampler on a legal double-dark opening. A single
// simulation block has one physical world, so two different black targets are sampled
// without replacement while the red mover belongs to the other, independent pool.
void check_sampler(const Game& root, int blocks, int seeds) {
    constexpr std::array<int16_t, 2> targets{82, 88};
    std::array<std::array<int, 6>, 6> victims{}, mover_victim{};
    std::array<double, 2> squared_errors{}, same_kind_errors{}, category_errors{};
    for (int seed = 0; seed < seeds; ++seed) {
        Rng rng(320000 + seed);
        selfplay::search_detail::CaptureStrata strata(990000 + seed);
        strata.begin(root, targets[0], blocks);
        std::array<std::array<int, 6>, 2> counts{};
        std::array<int, 2> same_kind{};
        for (int block = 0; block < blocks; ++block) {
            Game world = root.redeal(rng);
            const int raw = kind(world, targets[0]), mover = kind(world, 19);
            ++counts[0][raw];
            same_kind[0] += raw == kind(world, targets[1]);
            strata.apply(world);
            const int first = kind(world, targets[0]), second = kind(world, targets[1]);
            ++counts[1][first];
            same_kind[1] += first == second;
            require(kind(world, 19) == mover, "capture schedule changed the mover's identity");
            if (block == 0) {
                ++victims[first][second];
                ++mover_victim[mover][first];
                if (seed < 16) {
                    check_private_step(world, capture);
                    check_private_step(world, capture2);
                }
            }
        }
        for (size_t i = 0; i < pool_inventory.size(); ++i) {
            // Ticket intervals have integer endpoints even when 15 is not a
            // multiple of the chunk size. Every intersected stratum can contribute
            // one draw, and each stratum fully inside this type must contribute one.
            const int start = blocks * std::accumulate(pool_inventory.begin(), pool_inventory.begin() + i, 0);
            const int end = start + blocks * pool_inventory[i];
            int minimum = 0, maximum = 0;
            for (int b = 0; b < blocks; ++b) {
                minimum += b * 15 >= start && (b + 1) * 15 <= end;
                maximum += b * 15 < end && (b + 1) * 15 > start;
            }
            require(counts[1][i] >= minimum && counts[1][i] <= maximum,
                    "complete chunk missed the allowed independent-stratum coverage");
            for (int arm = 0; arm < 2; ++arm) {
                const double error = static_cast<double>(counts[arm][i]) / blocks - pool_inventory[i] / 15.;
                squared_errors[arm] += error * error;
            }
        }
        // 5 kinds with two copies and one kind with five give 30 matching ordered
        // pairs among the 15*14 pairs from two distinct squares.
        for (int arm = 0; arm < 2; ++arm) {
            const double error = static_cast<double>(same_kind[arm]) / blocks - 30. / 210;
            same_kind_errors[arm] += error * error;
            const int alternating = counts[arm][0] + counts[arm][2] + counts[arm][4];
            category_errors[arm] += std::pow(static_cast<double>(alternating) / blocks - 6. / 15, 2);
        }
    }
    // A shared phase can lock the non-adjacent rook/elephant/cannon type intervals
    // together, giving this simple 4-block payoff greater variance than IID.
    require(category_errors[1] <= 1.2 * category_errors[0],
            "stratification inflated the variance for a non-contiguous identity payoff");
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            const double victim_prob = pool_inventory[i] * (pool_inventory[j] - (i == j)) / 210.;
            const double independent_prob = pool_inventory[i] * pool_inventory[j] / 225.;
            auto in_range = [seeds](int observed, double prob) {
                return std::abs(observed - seeds * prob) < 6 * std::sqrt(seeds * prob * (1 - prob)) + 1;
            };
            require(in_range(victims[i][j], victim_prob), "victim pair inconsistent with sampling without replacement");
            require(in_range(mover_victim[i][j], independent_prob), "victim and mover show unexpected dependence");
        }
    }
    // A rejected multi-target scheme preserved per-square frequencies while locking
    // relative inventory ranks across the round. Regress that specific failure.
    require(same_kind_errors[1] <= 1.2 * same_kind_errors[0],
            "stratification inflated the variance of the two-victim comparison");
    std::cout << "victim_frequency_rmse " << blocks << " blocks " << seeds << " seeds"
              << " iid=" << std::sqrt(squared_errors[0] / (seeds * 6))
              << " stratified=" << std::sqrt(squared_errors[1] / (seeds * 6))
              << " two_victims_same_kind_rmse_iid=" << std::sqrt(same_kind_errors[0] / seeds)
              << " two_victims_same_kind_rmse_stratified=" << std::sqrt(same_kind_errors[1] / seeds)
              << " alternating_kind_rmse_iid=" << std::sqrt(category_errors[0] / seeds)
              << " alternating_kind_rmse_stratified=" << std::sqrt(category_errors[1] / seeds) << '\n';
}

// Prior red action privately removed an identity from black's inventory. Subsequent
// draws must respect that observation and all earlier history bytes of both viewers.
void check_midgame(const Game& initial) {
    Game root = initial;
    const int removed = kind(root, 82);
    root.step(capture);
    root.step(black_king_move);
    require(root.turn() == 0, "midgame fixture turn");
    Rng rng(771);
    selfplay::search_detail::CaptureStrata strata(659);
    strata.begin(root, 88, 14);
    std::array<int, 6> histogram{};
    for (int block = 0; block < 14; ++block) {
        auto world = root.redeal(rng);
        const auto red = world.packed(0), black = world.packed(1);
        strata.apply(world);
        ++histogram[kind(world, 88)];
        require(kind(world, 81) != removed || kind(world, 88) != removed,
                "two victims both got the single remaining rook");
        require(world.packed(0) == red && world.packed(1) == black,
                "stratifying a future capture rewrote an existing private observation");
    }
    for (int i = 0; i < 6; ++i) {
        require(histogram[i] == pool_inventory[i] - (i == removed),
                "midgame sampler used an incorrect remaining inventory");
    }
}

// Reach a position with two public cannons attacking the same dark man. Trying either
// move in one world must give the same privately captured identity to the mover.
void check_shared_target(const Game& initial) {
    Game root = initial;
    for (const auto a : {move(25, 22), move(85, 76), move(19, 55), move(64, 1)}) root.step(a);
    constexpr std::array<int16_t, 2> captures{move(55, 58), move(22, 58)};
    for (const auto a : captures) {
        require(std::find(root.legal().begin(), root.legal().end(), a) != root.legal().end(),
                "shared-target fixture needs two legal attacks");
    }
    Rng rng(411);
    selfplay::search_detail::CaptureStrata strata(407);
    strata.begin(root, 58, 8);
    for (int block = 0; block < 8; ++block) {
        auto world = root.redeal(rng);
        strata.apply(world);
        for (auto a : captures) check_private_step(world, a);
    }
}

struct Result {
    std::vector<int16_t> actions;
    std::vector<int32_t> visits;
    std::vector<double> q;
    int16_t selected;
    double first_round_q;
    size_t leaves;
};

Result masked_search(const Game& root, Budget b, bool stratified, bool capture_fixture, int seed) {
    Config config;
    config.full = b;
    config.selfplay = false;
    config.stratified_reveals = true;
    config.stratified_captures = stratified;
    config.gumbel_scale = 0;
    Engine engine(config, seed);
    engine.add_search(root, b, {}, true);
    // Candidate count is real in both budgets. Root priors are equal over the named
    // candidates. Low-valued alternatives make the victim-sensitive move and quiet
    // comparison relevant to halving. Leaf evaluators never see the game truth.
    std::vector<int16_t> active{capture_fixture ? capture : move(25,34), quiet};
    for (const int16_t a : root.legal()) {
        if (active.size() == size_t(b.candidates)) break;
        if (!root.hidden(a % 90) && std::find(active.begin(), active.end(), a) == active.end()) active.push_back(a);
    }
    size_t leaves = 0;
    while (size_t n = engine.request(128)) {
        size_t width = 0;
        for (size_t i = 0; i < n; ++i) width = std::max(width, engine.row(i).legal.size());
        std::vector<float> logits(n * width), values(n);
        for (size_t i = 0; i < n; ++i) {
            const Encoded& row = engine.row(i);
            if (!row.history_count) {
                for (size_t j = 0; j < row.legal.size(); ++j) {
                    if (std::find(active.begin(), active.end(), row.legal[j]) == active.end()) {
                        logits[i * width + j] = -std::numeric_limits<float>::infinity();
                    }
                }
                continue;
            }
            ++leaves;
            const auto& event = row.history;
            const auto a = move(row.black ? flip(event[0]) : event[0], row.black ? flip(event[1]) : event[1]);
            double red_score = -0.75;
            if (a == active[0]) {
                red_score = 0.035;
                if (capture_fixture) {
                    require(event[5] == 1, "fixture expected a face-down capture");
                    if (row.black) {
                        require(event[4] == selfplay::game_detail::unknown_capture, "opponent saw the hidden victim");
                    } else {
                        require(event[4] >= 1 && event[4] <= 6, "capturer lost its private information");
                        // Synthetic benefit from taking a rook or cannon. Prior probability is 4/15.
                        red_score += (event[4] == 1 || event[4] == 5) - 4. / 15;
                    }
                }
            } else if (a == quiet) {
                red_score = 0;
            }
            values[i] = static_cast<float>(row.black ? -red_score : red_score);
        }
        engine.respond(logits.data(), n, width, width, 1, values.data(), 1, 0);
    }
    require(engine.simulations() == static_cast<uint64_t>(b.simulations), "budget changed");
    const auto& p = engine.positions.at(0);
    require(std::accumulate(p.visits.begin(), p.visits.end(), 0) == b.simulations, "visit count changed");
    const auto slot = std::find(p.encoded.legal.begin(), p.encoded.legal.end(), active[0]) - p.encoded.legal.begin();
    double total = 0;
    int blocks = 0;
    for (const auto& trace : p.trace) {
        if (trace.slots.size() != active.size()) break;
        const auto it = std::find(trace.slots.begin(), trace.slots.end(), slot);
        require(it != trace.slots.end(), "candidate missing during first round");
        total += trace.values[it - trace.slots.begin()];
        ++blocks;
    }
    require(blocks == (b.simulations == 32 ? 4 : 8), "unexpected halving schedule");
    return {p.encoded.legal, p.visits, p.action_q, p.selected, total / blocks, leaves};
}

void check_engine(const Game& root, Budget budget, int seeds) {
    for (bool capture_fixture : {false, true}) {
        std::array<double, 2> first_round{}, leaves{};
        std::array<int, 2> picks{};
        int only_iid = 0, only_stratified = 0;
        for (int seed = 0; seed < seeds; ++seed) {
            const auto a = masked_search(root, budget, false, capture_fixture, 110000 + seed);
            const auto b = masked_search(root, budget, true, capture_fixture, 110000 + seed);
            if (!capture_fixture) {
                require(a.selected == b.selected && a.visits == b.visits && a.leaves == b.leaves,
                        "non-capture search changed");
                for (size_t j = 0; j < a.q.size(); ++j) {
                    require(a.visits[j] == 0 || a.q[j] == b.q[j], "non-capture value changed");
                }
            }
            const int16_t designed_best = capture_fixture ? capture : move(25,34);
            only_iid += a.selected == designed_best && b.selected != designed_best;
            only_stratified += a.selected != designed_best && b.selected == designed_best;
            for (int arm = 0; arm < 2; ++arm) {
                const auto& r = arm ? b : a;
                picks[arm] += r.selected == designed_best;
                leaves[arm] += r.leaves;
                first_round[arm] += std::pow(r.first_round_q - 0.035, 2);
            }
        }
        std::cout << "engine " << budget.simulations << '/' << budget.candidates
                  << (capture_fixture ? " private_capture" : " quiet_control") << " seeds=" << seeds;
        for (int arm = 0; arm < 2; ++arm) {
            std::cout << (arm ? " stratified" : " iid") << "_Q_rmse=" << std::sqrt(first_round[arm] / seeds)
                      << " picks=" << picks[arm] << " mean_leaf_rows=" << leaves[arm] / seeds;
        }
        std::cout << " only_iid=" << only_iid << " only_stratified=" << only_stratified << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const int seeds = argc > 1 ? std::stoi(argv[1]) : 256;
        require(seeds > 0 && seeds <= 10000, "pass 1..10000 seeds");
        const Game root(setup());
        std::cout << std::fixed << std::setprecision(6);
        check_midgame(root);
        check_shared_target(root);
        for (int n : {4, 8}) check_sampler(root, n, std::max(2048, seeds));
        for (Budget b : {Budget{32, 4, 0}, Budget{192, 8, 0}}) check_engine(root, b, seeds);
    } catch (const std::exception& e) {
        std::cerr << "failed: " << e.what() << '\n';
        return 1;
    }
}
