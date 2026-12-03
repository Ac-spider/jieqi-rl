#pragma once

#include "selfplay_game.hpp"
#include "root_reveals.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace selfplay {

class Rng {
public:
    explicit Rng(uint64_t seed) {
        for (auto& word : state_) {
            seed += 0x9e3779b97f4a7c15ULL;
            auto mixed = seed;
            mixed = (mixed ^ (mixed >> 30)) * 0xbf58476d1ce4e5b9ULL;
            mixed = (mixed ^ (mixed >> 27)) * 0x94d049bb133111ebULL;
            word = mixed ^ (mixed >> 31);
        }
    }

    uint64_t next() {
        const auto result = std::rotl(state_[1] * 5, 7) * 9;
        const auto shift = state_[1] << 17;
        state_[2] ^= state_[0];
        state_[3] ^= state_[1];
        state_[1] ^= state_[2];
        state_[0] ^= state_[3];
        state_[2] ^= shift;
        state_[3] = std::rotl(state_[3], 45);
        return result;
    }

    uint32_t below(uint32_t bound) {
        // Multiply a uniform 32-bit word, rejecting the incomplete interval.
        // This avoids a division on the common path for these small bounds.
        auto product = uint64_t(static_cast<uint32_t>(next() >> 32)) * bound;
        if (static_cast<uint32_t>(product) < bound) {
            const uint32_t threshold = (uint32_t(0) - bound) % bound;
            while (static_cast<uint32_t>(product) < threshold) {
                product = uint64_t(static_cast<uint32_t>(next() >> 32)) * bound;
            }
        }
        return static_cast<uint32_t>(product >> 32);
    }

    double uniform() { return static_cast<double>(next() >> 11) * 0x1p-53; }

private:
    std::array<uint64_t, 4> state_;
};

struct Budget {
    int32_t simulations = 64;
    int32_t candidates = 4;
    int32_t max_simulations = 0;  // zero selects the nominal budget

    int32_t limit() const { return max_simulations ? max_simulations : simulations; }

    void validate() const {
        if (simulations < 1 || candidates < 1 || limit() < simulations) {
            throw std::invalid_argument("search needs positive simulations and candidates and an adaptive cap at least as large as simulations");
        }
    }
};

struct Config {
    Budget full;
    Budget fast{16, 4, 0};
    int32_t opening_plies = 0;
    int32_t max_plies = 300;
    int32_t batch_size = 128;
    double full_fraction = 1;
    double temperature = 1;
    double c_visit = 50;
    double c_scale = 0.1;
    double gumbel_scale = 1;
    double c_puct = 1.5;
    double adaptive_margin = 0.15;
    bool tactical = false;
    bool selfplay = true;
    // Stratify the identities revealed by root moves of hidden pieces across worlds (see stratify_reveal).
    bool stratified_reveals = false;
    bool stratified_captures = false;  // balance enemy dark victims over each group of root worlds

    // Selects the revisit-only sampler, including when the original sampler is disabled.
    bool capture_revisits_only = false;
    bool paired_private_histories = false;
    // How tree nodes are keyed. The root mover cannot see which of its hidden pieces the opponent took, so with
    // keys 0 (every node keyed by its mover's own view, the original search) each redealt world opens a fresh
    // opponent node below every root move and most simulations stop there.
    //   1: the opponent's nodes use the public history (every captured dark identity masked).
    //   2: every node uses its mover's view with the mover's private captures from before the root masked, so
    //      private captures made inside the tree still split the capturer's later nodes.
    // The network always evaluates a new node from its mover's true view in the world that reached it; only the
    // tree statistics are shared across the private pasts the root mover cannot tell apart.
    int32_t tree_keys = 0;
    // First-play urgency of the interior PUCT. Negative keeps the original value 0 (a draw) for unvisited moves;
    // otherwise an unvisited move scores the node's network value minus fpu_reduction * sqrt(visited prior mass).
    double fpu_reduction = -1;
    // Added to every network value, from its mover's side, before it enters the tree (clamped to [-1, 1]).
    // A value head that is pessimistic for the side to move by b makes leaves an odd number of plies below the
    // root look better than even ones by 2b; an offset of b cancels that, so subtrees of different depths
    // compare fairly. Zero keeps the network's values.
    double value_offset = 0;
    // Experiment: redeal every simulation instead of sharing one world per halving block. Root reveals stay
    // stratified per block, but the candidates of a block no longer see the same hidden identities.
    bool world_per_simulation = false;
    // Reveal expectation (a chance layer for flips inside the tree, as in Stochastic MuZero and jqe): the first
    // simulation through a move that flips one of the mover's hidden pieces, at a node 1..N plies below the
    // root, evaluates the position after every identity the piece can have and backs up their probability-
    // weighted mean, instead of the one identity its world happens to hold. A flip whose first sample was
    // unlucky is otherwise starved by PUCT, so a strong flip reply can stay unseen. 0 turns it off.
    int32_t reveal_expectation = 0;

    void validate() const {
        full.validate();
        if (full_fraction < 1) fast.validate();
        if (opening_plies < 0 || max_plies < 1 || batch_size < 1 ||
            !(0 < full_fraction && full_fraction <= 1) ||
            !(0 <= adaptive_margin && adaptive_margin <= 2)) {
            throw std::invalid_argument("invalid opening, game cap, batch size, full-search fraction or adaptive margin");
        }
        if (tree_keys < 0 || tree_keys > 2 || !std::isfinite(fpu_reduction) ||
            !(std::abs(value_offset) <= 0.5) || reveal_expectation < 0 || reveal_expectation > 64) {
            throw std::invalid_argument("tree keys must be 0, 1 or 2, the first-play reduction finite and "
                                        "the value offset within [-0.5, 0.5]");
        }
        for (double parameter : {temperature, c_visit, c_scale, gumbel_scale, c_puct}) {
            if (!std::isfinite(parameter) || parameter < 0) {
                throw std::invalid_argument("search scales and temperature must be finite and nonnegative");
            }
        }
    }
};

struct BlockTrace {
    uint32_t world;
    std::vector<int32_t> slots;
    std::vector<double> values;
};

struct PositionResult {
    Encoded encoded;
    uint64_t game_id;
    uint32_t ply;
    int32_t checkpoint_step;
    std::vector<float> policy;
    std::vector<int32_t> visits;
    std::vector<double> action_q;
    float value;
    int16_t selected;
    bool full;
    int8_t proven = 2;
    uint8_t turn;
    std::vector<BlockTrace> trace;
};

struct GameResult {
    uint64_t game_id;
    uint64_t seed;
    std::vector<int16_t> actions;
    int8_t outcome;
    bool capped;
};

namespace search_detail {

struct Edge {
    double prior = 0;
    double sum = 0;
    int32_t visits = 0;
    int16_t action;
    bool expecting = false;  // a reveal expectation for this flip is waiting for its evaluations

    double q() const { return visits ? sum / visits : 0; }
};

struct Node {
    uint8_t turn;
    int32_t total = 0;
    float value = 0;  // the network value of this node from its mover's side, set when it is evaluated
    bool evaluated = false;
    std::vector<Edge> edges;

    Node(int actor, std::span<const int16_t> actions) : turn(static_cast<uint8_t>(actor)) {
        edges.reserve(actions.size());
        for (auto action : actions) edges.push_back(Edge{.action = action});
    }

    int32_t pick(double c_puct, double fpu_reduction = -1) const {
        const double scale = c_puct * std::sqrt(std::max(1, total));
        double unvisited = 0;
        if (fpu_reduction >= 0) {
            double mass = 0;
            for (const auto& edge : edges) {
                if (edge.visits) mass += edge.prior;
            }
            unvisited = value - fpu_reduction * std::sqrt(mass);
        }
        const auto score = [scale, unvisited](const Edge& edge) {
            return (edge.visits ? edge.sum / edge.visits : unvisited) + scale * edge.prior / (1 + edge.visits);
        };
        int32_t best = 0;
        double best_score = score(edges.front());
        for (int32_t slot = 1; slot < static_cast<int32_t>(edges.size()); ++slot) {
            const auto& edge = edges[slot];
            const auto& leader = edges[best];
            const double current = score(edge);
            if (current > best_score || (current == best_score &&
                (edge.prior > leader.prior || (edge.prior == leader.prior && edge.action < leader.action)))) {
                best = slot;
                best_score = current;
            }
        }
        return best;
    }
};

inline void set_priors(Node& node, std::span<const double> probabilities) {
    for (size_t slot = 0; slot < probabilities.size(); ++slot) {
        node.edges[slot].prior = probabilities[slot];
    }
}

class Halving {
public:
    Halving(const Node& node, Budget budget, const Config& config,
            std::vector<double> logits, std::vector<double> noise, double baseline)
        : node_(node), config_(config), logits_(std::move(logits)), noise_(std::move(noise)),
          baseline_(baseline), remaining_(budget.simulations), extra_(budget.limit() - budget.simulations) {
        for (int32_t slot = 0; slot < static_cast<int32_t>(logits_.size()); ++slot) {
            if (std::isfinite(logits_[slot])) slots_.push_back(slot);
        }
        rank(logits_);
        const auto limit = std::min({budget.simulations, budget.candidates, static_cast<int32_t>(slots_.size())});
        slots_.resize(limit);
        while (true) {
            sizes_.clear();
            for (int32_t width = static_cast<int32_t>(slots_.size()); width > 1; width = (width + 1) / 2) {
                sizes_.push_back(width);
            }
            if (std::accumulate(sizes_.begin(), sizes_.end(), 0) <= remaining_) break;
            slots_.pop_back();
        }
        if (!sizes_.empty()) start_round();
    }

    // Called only after all visits from the previous block have been backed up.
    std::span<const int32_t> next() {
        while (round_ < sizes_.size()) {
            if (samples_) {
                --samples_;
                return slots_;
            }
            const int32_t width = sizes_[round_];
            if (round_ + 1 == sizes_.size() && extra_ >= width &&
                std::abs(node_.edges[slots_[0]].q() - node_.edges[slots_[1]].q()) <= config_.adaptive_margin) {
                extra_ -= width;
                return slots_;
            }
            rank(policy_logits());
            slots_.resize((width + 1) / 2);
            if (++round_ < sizes_.size()) start_round();
        }
        // A non-divisible nominal budget goes to the already fixed winner.
        if (!remaining_) return {};
        --remaining_;
        return slots_;
    }

    int32_t winner() const { return slots_.front(); }
    // After next(), this is the number of additional blocks guaranteed before re-ranking.
    int32_t blocks_left_in_round() const { return sizes_.empty() ? remaining_ : samples_; }

    // Scores that complete unvisited actions with the raw network value. Halving
    // ranks only visited candidates, where this common baseline cancels, and
    // opening self-play samples from these scores.
    std::vector<double> policy_logits() const { return completed_logits(baseline_); }

    // The training target: unvisited actions take v_mix, the network value mixed
    // with the prior-weighted mean of visited Q (Danihelka et al. 2022, eq. 33).
    std::vector<double> target_logits() const {
        double visits = 0, mass = 0, weighted = 0, total = 0;
        for (const auto& edge : node_.edges) {
            if (!edge.visits) continue;
            visits += edge.visits;
            mass += edge.prior;
            weighted += edge.prior * edge.q();
            total += edge.sum;
        }
        if (!visits) return completed_logits(baseline_);
        // Priors of visited actions underflow to zero only for absurd logits; use their visit-weighted mean then.
        const double mean = mass > 0 ? weighted / mass : total / visits;
        return completed_logits((baseline_ + visits * mean) / (1 + visits));
    }

private:
    std::vector<double> completed_logits(double completion) const {
        int32_t visits = 0;
        for (const auto& edge : node_.edges) visits = std::max(visits, edge.visits);
        const double scale = (config_.c_visit + visits) * config_.c_scale * 0.5;
        if (!std::isfinite(scale)) throw std::invalid_argument("Gumbel Q transformation scale must be finite");

        auto scores = logits_;
        for (size_t slot = 0; slot < scores.size(); ++slot) {
            const auto& edge = node_.edges[slot];
            if (edge.visits) scores[slot] += (edge.q() - completion) * scale;
        }
        return scores;
    }

    void rank(std::span<const double> scores) {
        std::sort(slots_.begin(), slots_.end(), [&](int32_t lhs, int32_t rhs) {
            const double left = scores[lhs] + noise_[lhs];
            const double right = scores[rhs] + noise_[rhs];
            return left == right ? node_.edges[lhs].action < node_.edges[rhs].action : left > right;
        });
    }

    void start_round() {
        const auto minimum_later = std::accumulate(sizes_.begin() + round_ + 1, sizes_.end(), 0);
        const auto width = sizes_[round_];
        const auto rounds_left = static_cast<int32_t>(sizes_.size() - round_);
        const auto round_budget = std::max(width, remaining_ / rounds_left);
        samples_ = std::min(round_budget, remaining_ - minimum_later) / width;
        remaining_ -= width * samples_;
    }

    const Node& node_;
    const Config& config_;
    std::vector<double> logits_;
    std::vector<double> noise_;
    double baseline_;
    int32_t remaining_;
    int32_t extra_;
    int32_t samples_ = 0;
    size_t round_ = 0;
    std::vector<int32_t> slots_;
    std::vector<int32_t> sizes_;
};

struct TreeEntry {
    std::string key;
    Node node;
};

// Balance one dark target across the current group of worlds. Other enemy
// pieces are freshly redealt conditional on that target on every visit.
// This keeps the joint distribution within a world and avoids locking two
// targets into the same relative inventory ranks throughout a round.
class CaptureStrata {
public:
    explicit CaptureStrata(uint64_t seed) : rng_(seed) {}
    static constexpr unsigned max_blocks = 32;

    void begin(const Game& root, int16_t target, unsigned blocks) {
        if (!blocks || blocks > max_blocks) throw std::invalid_argument("invalid capture block count");
        std::array<uint8_t, 15> inventory{};
        const auto& counts = root.opponent_hidden_identities();
        unsigned size = 0;
        for (unsigned i = 0; i < counts.size(); ++i) {
            std::fill_n(inventory.begin() + size, counts[i], static_cast<uint8_t>(i + 1));
            size += counts[i];
        }
        if (!size) throw std::invalid_argument("empty dark target inventory");
        target_ = target;
        blocks_ = blocks;
        for (unsigned i = 0; i < blocks; ++i) {
            // Stratum i owns `size` consecutive integer tickets. Each identity
            // rank owns `blocks` tickets globally. Independent draws avoid
            // phase locking between non-adjacent high-valued piece types.
            const unsigned rank = (i * size + rng_.below(size)) / blocks;
            kinds_[i] = inventory[rank];
        }
        // One random order per group, independent of the mover reveal sequence.
        for (unsigned i = blocks; i > 1; --i) std::swap(kinds_[i - 1], kinds_[rng_.below(i)]);
        index_ = 0;
    }

    bool active() const { return index_ < blocks_; }

    void apply(Game& world) {
        if (!active()) throw std::logic_error("capture plan exhausted");
        world.assign_dark_target(target_, kinds_[index_++], rng_);
    }

private:
    Rng rng_;
    std::array<uint8_t, max_blocks> kinds_{};
    int16_t target_ = 0;
    unsigned blocks_ = 0, index_ = 0;
};

struct Root {
    Encoded encoded;
    std::string key;
    Node node;
    Budget budget;
    bool full;
    std::optional<Halving> halving;
    std::optional<Game> world;
    std::unique_ptr<Game> private_anchor;
    size_t anchor_width = 0;
    bool fix_past = false;
    std::unique_ptr<CaptureStrata> captures;
    size_t capture_width = 0;
    unsigned capture_remaining = 0;
    int32_t capture_slot = -1;
    bool need_capture_plan = true;
    std::unordered_multimap<uint64_t, TreeEntry> tree;
    std::span<const int32_t> block;
    size_t next_slot = 0;
    uint32_t next_world = 0;
    double reveal_offset = -1;  // drawn on the first stratified reveal
    uint64_t reveal_seed = 0;
    RevealSchedule reveal_schedule;
    std::unordered_map<int32_t, RevealReturns> reveal_returns;
    double baseline = 0;
    int32_t checkpoint_step = -1;
    int32_t shortcut = -1;
    int8_t proof = 2;
    std::vector<BlockTrace> blocks;

    Root(Game& game, Budget root_budget, bool use_full)
        : encoded(game.encode()), key(game.packed(game.turn())),
          node(game.turn(), encoded.legal), budget(root_budget), full(use_full) {}
};

struct Slot {
    Game game;
    uint64_t id;
    uint64_t seed;
    Budget budget;
    std::vector<double> noise;
    bool trace;
    std::vector<int16_t> actions;
    std::unique_ptr<Root> root;
    bool done = false;
    // Side branches (KataGo-style): stop the game, as capped, once it reaches this ply (0 = config max_plies).
    uint32_t ply_limit = 0;
    // Every move made before this ply gets a full search (side branches, and the first moves after a
    // Go-Exploit start, where the position worth learning from sits).
    uint32_t full_until = 0;
};

struct PathStep {
    Node* node;
    int32_t slot;
};

struct RevealGroup;

struct Job {
    Slot* slot;
    Node* leaf;
    std::vector<PathStep> path;
    size_t block_slot = 0;
    uint8_t reveal_kind = 0;
    // Reveal expectation: this leaf is one identity of a flip; its value joins the group's weighted mean.
    std::shared_ptr<RevealGroup> group;
    double weight = 0;

    void backup(double red_value) const {
        for (const auto& [node, index] : path) {
            auto& edge = node->edges[index];
            ++edge.visits;
            ++node->total;
            edge.sum += node->turn ? -red_value : red_value;
        }
        if (reveal_kind) {
            auto& root = *slot->root;
            const auto index = path.front().slot;
            const double value = root.node.turn ? -red_value : red_value;
            const auto mean = root.reveal_returns[index].update(reveal_kind, value, slot->game.own_hidden_identities());
            if (mean) {
                auto& edge = root.node.edges[index];
                edge.sum = edge.visits * *mean;
            }
        }
        if (slot->trace) {
            auto& root = *slot->root;
            root.blocks.back().values[block_slot] = root.node.turn ? -red_value : red_value;
        }
    }
};

// The positions after each identity of one flip. When the last one is evaluated, `job` (the path down to and
// including the flip) is backed up once with the probability-weighted mean of their values (Red's side).
struct RevealGroup {
    Job job;
    int32_t remaining = 0;
    double red_sum = 0;

    void add(double weight, double red_value) {
        red_sum += weight * red_value;
        if (--remaining == 0) job.backup(red_sum);
    }
};

struct PendingRow {
    const std::string* key;
    const Encoded* root;
    std::optional<Encoded> leaf;
    std::vector<Job> jobs;

    const Encoded& encoded() const { return root ? *root : *leaf; }
};

inline uint64_t view_hash(const Game& game) {
    return game.packed_hash(game.turn()) ^ (game.turn() ? 0x9e3779b97f4a7c15ULL : 0);
}

// The tree key of a node reached in a search rooted at ply `since` (Config::tree_keys): the mover's own view
// (kind 0), the public view (kind 1) or the mover's view with its private captures up to `since` masked (kind 2).
struct KeyView {
    int kind;
    int viewer;
    size_t since;

    static KeyView of(int tree_keys, const Game& game, int root_turn, size_t since) {
        const int viewer = game.turn();
        if (tree_keys == 1) return {viewer == root_turn ? 0 : 1, viewer, since};
        return {tree_keys == 2 ? 2 : 0, viewer, since};
    }

    uint64_t hash(const Game& game) const {
        const uint64_t salt = (viewer ? 0x9e3779b97f4a7c15ULL : 0) ^ (kind == 1 ? 0xd1b54a32d192ed03ULL : 0)
                              ^ (kind == 2 ? 0x6a09e667f3bcc909ULL : 0);
        return (kind == 2 ? game.rooted_hash(viewer, since) : game.packed_hash(kind == 1 ? 2 : viewer)) ^ salt;
    }

    std::string key(const Game& game) const {
        return kind == 2 ? game.rooted_packed(viewer, since) : game.packed(kind == 1 ? 2 : viewer);
    }

    bool matches(const Game& game, std::string_view key) const {
        return kind == 2 ? game.rooted_packed_equals(viewer, since, key)
                         : game.packed_equals(kind == 1 ? 2 : viewer, key);
    }
};

}  // namespace search_detail

class Engine {
public:
    Engine(Config config, uint64_t seed) : config_(config), rng_(seed), capture_seed_(seed ^ 0x9731e865ad4c207bULL) { config_.validate(); }

    uint64_t add_game(Game game, uint64_t setup_seed) {
        if (!config_.selfplay) throw std::invalid_argument("this engine runs evaluation searches");
        if (game.ply()) throw std::invalid_argument("self-play requires a fresh setup");
        return add(std::move(game), setup_seed, config_.full, {}, false);
    }

    // Continue a self-play game from a position reached by `prefix` from the setup of `setup_seed`
    // (Go-Exploit start states and game forks). The finished record keeps the prefix, so the game
    // still replays from its seed; only the positions searched from here on are emitted.
    // extra_plies > 0 stops the game, recorded as capped, after that many more moves (a side branch whose
    // value target is then its own search value); the first full_plies moves from here get a full search.
    uint64_t add_game_from(Game game, uint64_t setup_seed, std::span<const int16_t> prefix,
                           uint32_t extra_plies = 0, uint32_t full_plies = 0) {
        if (!config_.selfplay) throw std::invalid_argument("this engine runs evaluation searches");
        if (game.ply() != prefix.size()) throw std::invalid_argument("the prefix must hold every move of the game");
        if (prefix.size() >= static_cast<size_t>(config_.max_plies)) throw std::invalid_argument("prefix reaches max plies");
        const auto id = add(std::move(game), setup_seed, config_.full, {}, false);
        slots_.back()->actions.assign(prefix.begin(), prefix.end());
        if (extra_plies) slots_.back()->ply_limit = static_cast<uint32_t>(prefix.size()) + extra_plies;
        slots_.back()->full_until = static_cast<uint32_t>(prefix.size()) + full_plies;
        return id;
    }

    uint64_t add_search(Game game, Budget budget, std::span<const double> noise = {}, bool trace = false) {
        if (config_.selfplay) throw std::invalid_argument("this engine runs self-play games");
        budget.validate();
        if (!noise.empty() && noise.size() != game.legal().size()) {
            throw std::invalid_argument("root noise must align with the legal actions");
        }
        if (std::any_of(noise.begin(), noise.end(), [](double value) { return !std::isfinite(value); })) {
            throw std::invalid_argument("root noise must be finite");
        }
        return add(std::move(game), 0, budget, noise, trace);
    }

    size_t active() const { return slots_.size(); }
    uint64_t simulations() const { return simulations_; }
    // Diagnostics: plies from the root to each new leaf handed to the network, and to each terminal reached.
    const std::array<uint64_t, 16>& leaf_depths() const { return leaf_depths_; }
    const std::array<uint64_t, 16>& terminal_depths() const { return terminal_depths_; }

    size_t request(size_t capacity, bool yield_for_refill = false) {
        if (requested_) throw std::logic_error("respond to the outstanding request first");
        if (!capacity) throw std::invalid_argument("request capacity must be positive");
        if (pending_offset_ < pending_.size()) return offer(capacity);
        clear_pending();
        while (!slots_.empty()) {
            if (round_.empty()) {
                begin_round();
                return offer(capacity);
            }
            select_blocks();
            if (searching_.empty()) {
                const auto finished_before = games.size();
                finish_round();
                if (yield_for_refill && games.size() != finished_before) return 0;
            } else {
                advance_waves();
                if (!pending_.empty()) return offer(capacity);
            }
        }
        return 0;
    }

    const Encoded& row(size_t index) const {
        if (index >= requested_) throw std::out_of_range("no such requested row");
        return pending_[pending_offset_ + index].encoded();
    }

    void respond(const float* logits, size_t rows, size_t columns, size_t row_stride,
                 size_t col_stride, const float* values, size_t value_stride, int32_t checkpoint_step) {
        if (!requested_ || rows != requested_ || !logits || !values) {
            throw std::invalid_argument("respond requires logits and a value for every requested row");
        }

        // Validate the whole batch before applying any prediction so shape and
        // value errors can be corrected by replying again to the same request.
        for (size_t index = 0; index < rows; ++index) {
            const auto width = row(index).legal.size();
            const auto value = values[index * value_stride];
            if (columns < width || !(value >= -1 && value <= 1)) {
                throw std::invalid_argument("expected a logit per legal action and one value in [-1, 1]");
            }
            maximum_logit(logits + index * row_stride, width, col_stride);
        }

        std::vector<double> normalized;
        std::vector<double> probabilities;
        for (size_t index = 0; index < rows; ++index) {
            auto& pending = pending_[pending_offset_ + index];
            const auto width = pending.encoded().legal.size();
            const auto* scores = logits + index * row_stride;
            const double value = std::clamp(values[index * value_stride] + config_.value_offset, -1.0, 1.0);
            const double maximum = maximum_logit(scores, width, col_stride);
            normalized.resize(width);
            probabilities.resize(width);
            double sum = 0;
            for (size_t slot = 0; slot < width; ++slot) {
                normalized[slot] = scores[slot * col_stride] - maximum;
                probabilities[slot] = std::exp(normalized[slot]);
                sum += probabilities[slot];
            }
            for (auto& p : probabilities) p /= sum;
            for (const auto& job : pending.jobs) {
                if (job.leaf) {
                    search_detail::set_priors(*job.leaf, probabilities);
                    job.leaf->value = value;
                    job.leaf->evaluated = true;
                    if (job.group) {
                        job.group->add(job.weight, job.leaf->turn ? -value : value);
                    } else {
                        job.backup(job.leaf->turn ? -value : value);
                    }
                } else {
                    start_search(*job.slot, normalized, probabilities, value, checkpoint_step);
                }
            }
        }
        pending_offset_ += requested_;
        requested_ = 0;
    }

    std::deque<PositionResult> positions;
    std::deque<GameResult> games;

private:
    using Slot = search_detail::Slot;
    using Job = search_detail::Job;
    using PendingRow = search_detail::PendingRow;

    uint64_t add(Game game, uint64_t seed, Budget budget, std::span<const double> noise, bool trace) {
        if (game.outcome() != 2) throw std::invalid_argument("search requires a nonterminal game");
        const auto id = next_id_++;
        slots_.push_back(std::make_unique<Slot>(Slot{
            .game = std::move(game), .id = id, .seed = seed, .budget = budget,
            .noise = {noise.begin(), noise.end()}, .trace = trace, .actions = {}, .root = {},
        }));
        return id;
    }

    static double maximum_logit(const float* logits, size_t width, size_t stride) {
        double maximum = -std::numeric_limits<double>::infinity();
        for (size_t slot = 0; slot < width; ++slot) {
            const double value = logits[slot * stride];
            if (std::isnan(value) || value == std::numeric_limits<double>::infinity()) {
                throw std::invalid_argument("legal logits must be finite or negative infinity");
            }
            maximum = std::max(maximum, value);
        }
        if (!std::isfinite(maximum)) throw std::invalid_argument("at least one legal logit must be finite");
        return maximum;
    }

    size_t offer(size_t capacity) {
        requested_ = std::min({capacity, pending_.size() - pending_offset_, static_cast<size_t>(config_.batch_size)});
        return requested_;
    }

    void clear_pending() {
        pending_.clear();
        pending_index_.clear();
        pending_offset_ = 0;
    }

    void begin_round() {
        for (const auto& slot_ptr : slots_) {
            auto& slot = *slot_ptr;
            // r11 experiment: JIEQI_FULL_UNTIL_PLY=N makes every self-play move before ply N a full search.
            const bool early = config_.selfplay && static_cast<int64_t>(slot.game.ply()) < full_until_ply_;
            const bool full = !config_.selfplay || config_.full_fraction == 1 || early || slot.game.ply() < slot.full_until ||
                              rng_.uniform() < config_.full_fraction;
            slot.root = std::make_unique<search_detail::Root>(slot.game, full ? slot.budget : config_.fast, full);
            if (config_.tactical) check_tactics(slot);
            round_.push_back(&slot);
            queue(search_detail::view_hash(slot.game), slot.root->key, slot.game,
                  &slot.root->encoded, Job{&slot, nullptr, {}});
            if (slot.root->shortcut < 0) searching_.push_back(&slot);
        }
    }

    static void check_tactics(Slot& slot) {
        const auto outcomes = slot.game.tactical_outcomes();
        const auto first_win = std::find(outcomes.begin(), outcomes.end(), 1);
        auto& root = *slot.root;
        if (first_win != outcomes.end()) {
            root.shortcut = static_cast<int32_t>(first_win - outcomes.begin());
            root.proof = 1;
        } else if (outcomes.size() == 1 ||
                   std::none_of(outcomes.begin(), outcomes.end(), [](int8_t value) { return value == 2; })) {
            const auto best = std::max_element(outcomes.begin(), outcomes.end());
            root.shortcut = static_cast<int32_t>(best - outcomes.begin());
            root.proof = *best;
        }
    }

    void start_search(Slot& slot, const std::vector<double>& logits,
                      const std::vector<double>& probabilities, double value, int32_t checkpoint_step) {
        auto& root = *slot.root;
        root.baseline = value;
        root.node.value = static_cast<float>(value);
        root.checkpoint_step = checkpoint_step;
        if (root.shortcut >= 0) return;
        search_detail::set_priors(root.node, probabilities);
        auto noise = slot.noise;
        if (noise.empty()) {
            noise.resize(logits.size());
            if (config_.gumbel_scale && noise.size() > 1) {
                for (auto& sample : noise) {
                    sample = -config_.gumbel_scale * std::log(-std::log(std::max(rng_.uniform(), 0x1p-53)));
                }
            }
        }
        root.halving.emplace(root.node, root.budget, config_, logits, std::move(noise), value);
    }

    void queue(uint64_t hash, const std::string& key, const Game& game, const Encoded* root, Job job) {
        const auto [start, stop] = pending_index_.equal_range(hash);
        for (auto it = start; it != stop; ++it) {
            auto& candidate = pending_[it->second];
            // A merged key does not pin the private past, so never share such a row with another game.
            if (candidate.encoded().black == game.turn() && *candidate.key == key &&
                (!config_.tree_keys || candidate.jobs.front().slot == job.slot)) {
                candidate.jobs.push_back(std::move(job));
                return;
            }
        }
        const size_t index = pending_.size();
        pending_.push_back(PendingRow{&key, root, {}, {}});
        if (!root) pending_.back().leaf.emplace(game.encode());
        pending_.back().jobs.push_back(std::move(job));
        pending_index_.emplace(hash, index);
    }

    void select_blocks() {
        std::erase_if(searching_, [&](Slot* slot) {
            auto& root = *slot->root;
            if (root.next_slot != root.block.size()) return false;
            root.block = root.halving->next();
            root.next_slot = 0;
            if (root.block.empty()) {
                root.world.reset();
                return true;
            }
            root.world.emplace(slot->game.redeal(rng_));
            const auto world = root.next_world++;
            if (config_.paired_private_histories) pair_history(*slot, world);
            if (config_.capture_revisits_only) {
                stratify_revisits(*slot);
            } else if (config_.stratified_captures) {
                stratify_captures(*slot);
            }
            if (slot->trace) {
                root.blocks.push_back({world, {root.block.begin(), root.block.end()},
                                       std::vector<double>(root.block.size())});
            }
            return false;
        });
    }

    // Only a freshly sampled world can be an anchor. The previous simulation
    // and the referee's actual private history can never supply one.
    void pair_history(Slot& slot, uint32_t world_index) {
        auto& root = *slot.root;
        if (world_index == 0) {
            const auto& counts = slot.game.own_hidden_identities();
            root.fix_past = slot.game.own_unseen_losses() >= 2 &&
                std::count_if(counts.begin(), counts.end(), [](auto n) { return n != 0; }) >= 2;
        }
        if (!root.fix_past) return;
        if (root.block.size() != root.anchor_width) {
            root.private_anchor.reset();
            root.anchor_width = root.block.size();
        }
        // Do not carry a sample across eliminations or adaptive extra blocks.
        if (root.private_anchor) {
            Rng key(capture_seed_ ^ 0xb9bac644e39bf8b5ULL ^ slot.id);
            Rng live(key.next() ^ (uint64_t(slot.game.ply()) << 32) ^ world_index);
            root.world.emplace(root.private_anchor->reshuffle_live(live));
            root.private_anchor.reset();
        } else if (root.halving->blocks_left_in_round() > 0) {
            root.private_anchor = std::make_unique<Game>(*root.world);
        }
    }

    // Condition the shared hypothetical world once, before any action is traversed.
    // The private capture identity reaches the capturer through the referee's ordinary step().
    void stratify_captures(Slot& slot) {
        auto& root = *slot.root;
        if (!root.captures || !root.captures->active()) {
            const auto blocks = std::min(search_detail::CaptureStrata::max_blocks,
                                         1U + static_cast<unsigned>(root.halving->blocks_left_in_round()));
            if (blocks < 2) return;  // single/adaptive tail blocks already have a fresh uniform redeal
            const auto& pool = slot.game.opponent_hidden_identities();
            if (std::count_if(pool.begin(), pool.end(), [](auto n) { return n > 0; }) < 2) return;
            // Halving keeps the currently highest-ranked candidate first. Its
            // dark victim (or the first such victim down the list) is the focus.
            const auto first = std::find_if(root.block.begin(), root.block.end(), [&](int32_t index) {
                return slot.game.hidden(root.node.edges[index].action % 90);
            });
            if (first == root.block.end()) return;
            const int16_t target = root.node.edges[*first].action % 90;
            if (!root.captures) {
                // An independent stream avoids shifting Gumbels, ordinary redeals, or mover reveals.
                Rng seed(capture_seed_ ^ slot.id);
                root.captures = std::make_unique<search_detail::CaptureStrata>(seed.next() ^ slot.game.ply());
            }
            root.captures->begin(slot.game, target, blocks);
        }
        root.captures->apply(*root.world);
    }

    // A first view of a capture is evaluated by the opponent, who never sees the
    // victim. Only repeated visits to that view can reach the capturer's next turn.
    // Match the next player's exact history, including old private captures. This
    // lookup never reads the current victim's type, and costs no second game.step().
    static bool victim_can_reach_capturer(const search_detail::Root& root, const Game& g, int16_t action) {
        const auto viewer = 1 - g.turn();
        const auto event = g.victim_blind_event(action);
        const auto history_hash = g.packed_hash(viewer) * game_detail::event_multiplier + game_detail::event_key(event);
        const auto [b, e] = root.tree.equal_range(history_hash ^ (viewer ? 0x9e3779b97f4a7c15ULL : 0));
        for (auto it = b; it != e; ++it) {
            const auto& entry = it->second;
            const std::string_view key(entry.key);
            if (entry.node.turn == viewer && key.size() == (g.ply() + 1) * event.size() &&
                std::memcmp(key.data() + key.size() - event.size(), event.data(), event.size()) == 0 &&
                g.packed_equals(viewer, key.substr(0, key.size() - event.size()))) return true;
        }
        return false;
    }

    void stratify_revisits(Slot& slot) {
        auto& root = *slot.root;
        if (root.block.size() != root.capture_width) {
            root.capture_width = root.block.size();
            root.capture_remaining = 1U + static_cast<unsigned>(root.halving->blocks_left_in_round());
            root.need_capture_plan = true;
            const auto& pool = slot.game.opponent_hidden_identities();
            root.capture_slot = -1;
            if (root.capture_remaining > 1 && std::count_if(pool.begin(), pool.end(), [](auto n){return n > 0;}) >= 2) {
                for (const int32_t i : root.block) {
                    if (slot.game.hidden(root.node.edges[i].action % 90)) { root.capture_slot = i; break; }
                }
            }
        }
        if (!root.capture_remaining || root.capture_slot < 0) return;
        const unsigned left = root.capture_remaining--;
        const auto& edge = root.node.edges[root.capture_slot];
        if (!edge.visits) return;
        const Game& world = *root.world;
        const int16_t action = edge.action;
        bool known = false;
        if (config_.stratified_reveals && world.hidden(action / 90)) {
            // Avoid any change to the main random stream on a first-ever mover reveal.
            if (root.reveal_offset < 0 &&
                std::accumulate(world.own_hidden_identities().begin(), world.own_hidden_identities().end(), 0U) > 1) return;
            Game preview = world;
            stratify_reveal(root, preview, action);
            known = victim_can_reach_capturer(root, preview, action);
        } else {
            known = victim_can_reach_capturer(root, world, action);
        }
        if (!known) return;
        if (root.need_capture_plan || !root.captures->active()) {
            if (left == 1) return;
            if (!root.captures) {
                Rng seed(capture_seed_ ^ slot.id);
                root.captures = std::make_unique<search_detail::CaptureStrata>(seed.next() ^ slot.game.ply());
            }
            const auto blocks = std::min(search_detail::CaptureStrata::max_blocks, left);
            root.captures->begin(slot.game, action % 90, blocks);
            root.need_capture_plan = false;
        }
        root.captures->apply(*root.world);
    }

    void advance_waves() {
        auto waves = std::numeric_limits<size_t>::max();
        for (auto* slot : searching_) {
            const auto& root = *slot->root;
            waves = std::min(waves, root.block.size() - root.next_slot);
        }
        size_t leaf_count = 0;
        for (size_t wave = 0; wave < waves; ++wave) {
            for (auto* slot : searching_) leaf_count += traverse(*slot);
            if (leaf_count >= 2 * static_cast<size_t>(config_.batch_size)) break;
        }
    }

    bool traverse(Slot& slot) {
        auto& root = *slot.root;
        auto game = config_.world_per_simulation ? slot.game.redeal(rng_) : *root.world;
        auto* node = &root.node;
        const auto block_slot = root.next_slot++;
        int32_t choice = root.block[block_slot];
        Job job{&slot, nullptr, {}, block_slot};
        if (config_.stratified_reveals) job.reveal_kind = stratify_reveal(root, game, node->edges[choice].action);
        job.path.reserve(8);
        ++simulations_;
        while (true) {
            job.path.push_back({node, choice});
            // The root's own flips are stratified (stratify_reveal); flips deeper in the tree take the expectation.
            if (config_.reveal_expectation && node != &root.node && !root.fix_past &&
                job.path.size() - 1 <= static_cast<size_t>(config_.reveal_expectation)) {
                auto& edge = node->edges[choice];
                if (!edge.visits && !edge.expecting && game.hidden(edge.action / 90)) {
                    if (const auto queued = expect_reveal(slot, game, edge, job)) return *queued;
                }
            }
            game.step(node->edges[choice].action);
            const auto outcome = game.outcome();
            if (outcome != 2) {
                ++terminal_depths_[std::min<size_t>(job.path.size(), 15)];
                job.backup(outcome);
                return false;
            }

            const int viewer = game.turn();
            const auto view = search_detail::KeyView::of(config_.tree_keys, game, root.node.turn, slot.game.ply());
            const uint64_t hash = view.hash(game);
            const auto [start, stop] = root.tree.equal_range(hash);
            auto known = std::find_if(start, stop, [&](const auto& candidate) {
                return candidate.second.node.turn == viewer && view.matches(game, candidate.second.key);
            });
            if (known == stop) {
                auto& entry = root.tree.emplace(hash, search_detail::TreeEntry{
                    view.key(game), search_detail::Node(viewer, game.legal()),
                })->second;
                job.leaf = &entry.node;
                ++leaf_depths_[std::min<size_t>(job.path.size(), 15)];
                queue(hash, entry.key, game, nullptr, std::move(job));
                return true;
            }
            node = &known->second.node;
            choice = node->pick(config_.c_puct, config_.fpu_reduction);
        }
    }

    // First visit of a flip below the root: queue the position after every identity the flipped piece can have
    // and back up their weighted mean once (RevealGroup). The probabilities are the root mover's belief: for its
    // own pieces its own pool (pieces the opponent took unseen included, as in stratify_reveal); for the
    // opponent's pieces the dark pieces on the board, which the root mover's world holds exactly. Returns
    // nothing when only one identity is possible (the ordinary path is exact then), otherwise whether a leaf
    // was queued.
    std::optional<bool> expect_reveal(Slot& slot, Game& game, search_detail::Edge& edge, const Job& job) {
        auto& root = *slot.root;
        const int from = edge.action / 90;
        const bool own = game.turn() == root.node.turn;
        const auto pool = own ? game.own_hidden_identities() : game.live_mover_identities();
        unsigned total = 0, kinds = 0;
        for (const auto count : pool) {
            total += count;
            kinds += count > 0;
        }
        if (kinds < 2) return std::nullopt;
        edge.expecting = true;
        auto group = std::make_shared<search_detail::RevealGroup>();
        group->job = Job{&slot, nullptr, job.path, job.block_slot, job.reveal_kind};
        group->remaining = 1;  // released below, after every identity has been queued
        for (unsigned index = 0; index < pool.size(); ++index) {
            if (!pool[index]) continue;
            const double weight = static_cast<double>(pool[index]) / total;
            Game child = game;
            Rng swap(rng_.next());
            child.assign_dark(from, static_cast<uint8_t>(index + 1), swap, !own);
            child.step(edge.action);
            const auto outcome = child.outcome();
            if (outcome != 2) {
                group->red_sum += weight * outcome;
                continue;
            }
            const int viewer = child.turn();
            const auto view = search_detail::KeyView::of(config_.tree_keys, child, root.node.turn, slot.game.ply());
            const uint64_t hash = view.hash(child);
            const auto [start, stop] = root.tree.equal_range(hash);
            auto known = std::find_if(start, stop, [&](const auto& candidate) {
                return candidate.second.node.turn == viewer && view.matches(child, candidate.second.key);
            });
            search_detail::TreeEntry* entry;
            if (known == stop) {
                entry = &root.tree.emplace(hash, search_detail::TreeEntry{
                    view.key(child), search_detail::Node(viewer, child.legal()),
                })->second;
            } else {
                entry = &known->second;
                if (entry->node.evaluated) {
                    group->red_sum += weight * (entry->node.turn ? -entry->node.value : entry->node.value);
                    continue;
                }
            }
            ++group->remaining;
            Job leaf{&slot, &entry->node, {}, job.block_slot};
            leaf.group = group;
            leaf.weight = weight;
            queue(hash, entry->key, child, nullptr, std::move(leaf));
        }
        const bool queued = group->remaining > 1;
        group->add(0, 0);  // drop the guard; backs up now if every identity was already known
        ++expectations_;
        return queued;
    }

    uint8_t stratify_reveal(search_detail::Root& root, Game& game, int16_t action) {
        const int from = action / 90;
        if (!game.hidden(from)) return 0;
        // Paired private histories condition on a sampled live pool, which can differ
        // between worlds. Retain that mode's original conditional sampler and backup.
        if (root.fix_past) {
            stratify_fixed_history_reveal(root, game, action);
            return 0;
        }
        const auto& pool = game.own_hidden_identities();
        if (std::count_if(pool.begin(), pool.end(), [](auto count) { return count > 0; }) < 2) return 0;
        if (root.reveal_offset < 0) {
            root.reveal_offset = rng_.uniform();
            root.reveal_seed = rng_.next();
        }
        const auto kind = root.reveal_schedule.choose(pool, root.next_world, root.reveal_offset);
        Rng swap(root.reveal_seed ^ (static_cast<uint64_t>(root.next_world) << 8) ^ static_cast<uint64_t>(from));
        game.assign_dark(from, kind, swap, false);
        return kind;
    }

    void stratify_fixed_history_reveal(search_detail::Root& root, Game& game, int16_t action) {
        const int from = action / 90;
        const auto& mover_pool = game.own_hidden_identities();
        if (std::accumulate(mover_pool.begin(), mover_pool.end(), 0U) < 2) return;
        const auto& counts = game.live_mover_identities();
        const auto total = std::accumulate(counts.begin(), counts.end(), 0U);
        if (root.reveal_offset < 0) {
            root.reveal_offset = rng_.uniform();
            root.reveal_seed = rng_.next();
        }
        constexpr double golden = 0.6180339887498949;
        const double u = std::fmod(root.reveal_offset + (root.next_world - 1) * golden, 1.0);
        const double target = u * total;
        double cumulative = 0;
        uint8_t kind = 0;
        for (size_t index = 0; index < counts.size(); ++index) {
            if (!counts[index]) continue;
            kind = static_cast<uint8_t>(index + 1);
            cumulative += counts[index];
            if (target < cumulative) break;
        }
        Rng swap(root.reveal_seed ^ (static_cast<uint64_t>(root.next_world) << 8) ^ static_cast<uint64_t>(from));
        game.assign_dark(from, kind, swap, true);
    }

    void finish_round() {
        for (auto* slot : round_) {
            positions.push_back(result(*slot));
            const auto action = positions.back().selected;
            if (config_.selfplay) {
                slot->game.step(action);
                slot->actions.push_back(action);
                const int outcome = slot->game.outcome();
                const bool capped = outcome == 2 && (slot->game.ply() >= static_cast<size_t>(config_.max_plies) ||
                                                     (slot->ply_limit && slot->game.ply() >= slot->ply_limit));
                if (outcome != 2 || capped) {
                    games.push_back({slot->id, slot->seed, std::move(slot->actions),
                                     static_cast<int8_t>(capped ? 0 : outcome), capped});
                    slot->done = true;
                }
            } else {
                slot->done = true;
            }
            slot->root.reset();
        }
        round_.clear();
        std::erase_if(slots_, [](const auto& slot) { return slot->done; });
    }

    PositionResult result(Slot& slot) {
        auto& root = *slot.root;
        const auto& edges = root.node.edges;
        PositionResult result{
            .encoded = std::move(root.encoded), .game_id = slot.id, .ply = static_cast<uint32_t>(slot.game.ply()),
            .checkpoint_step = root.checkpoint_step,
            .policy = std::vector<float>(edges.size()), .visits = {}, .action_q = {},
            .value = 0, .selected = 0, .full = root.full || !root.node.total, .proven = root.proof,
            .turn = root.node.turn, .trace = std::move(root.blocks),
        };
        result.visits.reserve(edges.size());
        result.action_q.reserve(edges.size());
        double sum = 0;
        for (const auto& edge : edges) {
            sum += edge.sum;
            result.visits.push_back(edge.visits);
            result.action_q.push_back(edge.visits ? edge.q() : std::numeric_limits<double>::quiet_NaN());
        }
        if (root.shortcut >= 0) {
            result.policy[root.shortcut] = 1;
            result.selected = edges[root.shortcut].action;
            result.value = static_cast<float>(root.proof == 2 ? root.baseline : root.proof);
            return result;
        }
        result.value = static_cast<float>(sum / root.node.total);
        const auto target = root.halving->target_logits();
        const double peak = *std::max_element(target.begin(), target.end());
        double denominator = 0;
        for (const auto score : target) denominator += std::exp(score - peak);
        for (size_t index = 0; index < target.size(); ++index) {
            result.policy[index] = static_cast<float>(std::exp(target[index] - peak) / denominator);
        }
        // Opening play keeps sampling the raw-value scores, so fixing the label does not also move the openings.
        int32_t selected = root.halving->winner();
        if (config_.selfplay && result.ply < static_cast<uint32_t>(config_.opening_plies) && config_.temperature > 0) {
            const auto scores = root.halving->policy_logits();
            selected = sample_opening(scores, *std::max_element(scores.begin(), scores.end()));
        }
        result.selected = edges[selected].action;
        return result;
    }

    int32_t sample_opening(std::span<const double> scores, double maximum) {
        double total = 0;
        std::vector<double> weights;
        weights.reserve(scores.size());
        for (const auto score : scores) {
            const double weight = std::exp((score - maximum) / config_.temperature);
            weights.push_back(weight);
            total += weight;
        }
        double draw = rng_.uniform() * total;
        int32_t last = 0;
        for (int32_t index = 0; index < static_cast<int32_t>(weights.size()); ++index) {
            if (weights[index] > 0) last = index;
            draw -= weights[index];
            if (draw < 0) return index;
        }
        return last;
    }

    Config config_;
    Rng rng_;
    uint64_t capture_seed_;
    int64_t full_until_ply_ = [] {
        const char* value = std::getenv("JIEQI_FULL_UNTIL_PLY");
        return value ? static_cast<int64_t>(std::atoll(value)) : int64_t{0};
    }();
    uint64_t next_id_ = 0;
    uint64_t simulations_ = 0;
    uint64_t expectations_ = 0;  // reveal expectations started
    std::array<uint64_t, 16> leaf_depths_{};
    std::array<uint64_t, 16> terminal_depths_{};
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<Slot*> round_;
    std::vector<Slot*> searching_;
    std::vector<PendingRow> pending_;
    std::unordered_multimap<uint64_t, size_t> pending_index_;
    size_t pending_offset_ = 0;
    size_t requested_ = 0;
};

}  // namespace selfplay
