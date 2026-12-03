#pragma once

#include "selfplay_game.hpp"
#include "root_reveals.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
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

    void validate() const {
        full.validate();
        if (full_fraction < 1) fast.validate();
        if (opening_plies < 0 || max_plies < 1 || batch_size < 1 ||
            !(0 < full_fraction && full_fraction <= 1) ||
            !(0 <= adaptive_margin && adaptive_margin <= 2)) {
            throw std::invalid_argument("invalid opening, game cap, batch size, full-search fraction or adaptive margin");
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

    double q() const { return visits ? sum / visits : 0; }
};

struct Node {
    uint8_t turn;
    int32_t total = 0;
    std::vector<Edge> edges;

    Node(int actor, std::span<const int16_t> actions) : turn(static_cast<uint8_t>(actor)) {
        edges.reserve(actions.size());
        for (auto action : actions) edges.push_back(Edge{.action = action});
    }

    int32_t pick(double c_puct) const {
        const double scale = c_puct * std::sqrt(std::max(1, total));
        const auto score = [scale](const Edge& edge) {
            return edge.q() + scale * edge.prior / (1 + edge.visits);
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

struct Root {
    Encoded encoded;
    std::string key;
    Node node;
    Budget budget;
    bool full;
    std::optional<Halving> halving;
    std::optional<Game> world;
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
};

struct PathStep {
    Node* node;
    int32_t slot;
};

struct Job {
    Slot* slot;
    Node* leaf;
    std::vector<PathStep> path;
    size_t block_slot = 0;
    uint8_t reveal_kind = 0;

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

}  // namespace search_detail

class Engine {
public:
    Engine(Config config, uint64_t seed) : config_(config), rng_(seed) { config_.validate(); }

    uint64_t add_game(Game game, uint64_t setup_seed) {
        if (!config_.selfplay) throw std::invalid_argument("this engine runs evaluation searches");
        if (game.ply()) throw std::invalid_argument("self-play requires a fresh setup");
        return add(std::move(game), setup_seed, config_.full, {}, false);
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
            const auto value = values[index * value_stride];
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
                    job.backup(job.leaf->turn ? -value : value);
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
            const bool full = !config_.selfplay || config_.full_fraction == 1 ||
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
            if (candidate.encoded().black == game.turn() && *candidate.key == key) {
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
            if (slot->trace) {
                root.blocks.push_back({world, {root.block.begin(), root.block.end()},
                                       std::vector<double>(root.block.size())});
            }
            return false;
        });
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
        auto game = *root.world;
        auto* node = &root.node;
        const auto block_slot = root.next_slot++;
        int32_t choice = root.block[block_slot];
        Job job{&slot, nullptr, {}, block_slot};
        if (config_.stratified_reveals) job.reveal_kind = stratify_reveal(root, game, node->edges[choice].action);
        job.path.reserve(8);
        ++simulations_;
        while (true) {
            job.path.push_back({node, choice});
            game.step(node->edges[choice].action);
            const auto outcome = game.outcome();
            if (outcome != 2) {
                job.backup(outcome);
                return false;
            }

            const int viewer = game.turn();
            const uint64_t hash = search_detail::view_hash(game);
            const auto [start, stop] = root.tree.equal_range(hash);
            auto known = std::find_if(start, stop, [&](const auto& candidate) {
                return candidate.second.node.turn == viewer && game.packed_equals(viewer, candidate.second.key);
            });
            if (known == stop) {
                auto& entry = root.tree.emplace(hash, search_detail::TreeEntry{
                    game.packed(viewer), search_detail::Node(viewer, game.legal()),
                })->second;
                job.leaf = &entry.node;
                queue(hash, entry.key, game, nullptr, std::move(job));
                return true;
            }
            node = &known->second.node;
            choice = node->pick(config_.c_puct);
        }
    }

    uint8_t stratify_reveal(search_detail::Root& root, Game& game, int16_t action) {
        const int from = action / 90;
        if (!game.hidden(from)) return 0;
        const auto& pool = game.own_hidden_identities();
        if (std::count_if(pool.begin(), pool.end(), [](auto count) { return count > 0; }) < 2) return 0;
        if (root.reveal_offset < 0) {
            root.reveal_offset = rng_.uniform();
            root.reveal_seed = rng_.next();
        }
        const auto kind = root.reveal_schedule.choose(pool, root.next_world, root.reveal_offset);
        Rng swap(root.reveal_seed ^ (static_cast<uint64_t>(root.next_world) << 8) ^ static_cast<uint64_t>(from));
        game.assign_dark(from, kind, swap);
        return kind;
    }

    void finish_round() {
        for (auto* slot : round_) {
            positions.push_back(result(*slot));
            const auto action = positions.back().selected;
            if (config_.selfplay) {
                slot->game.step(action);
                slot->actions.push_back(action);
                const int outcome = slot->game.outcome();
                const bool capped = outcome == 2 && slot->game.ply() >= static_cast<size_t>(config_.max_plies);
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
    uint64_t next_id_ = 0;
    uint64_t simulations_ = 0;
    std::vector<std::unique_ptr<Slot>> slots_;
    std::vector<Slot*> round_;
    std::vector<Slot*> searching_;
    std::vector<PendingRow> pending_;
    std::unordered_multimap<uint64_t, size_t> pending_index_;
    size_t pending_offset_ = 0;
    size_t requested_ = 0;
};

}  // namespace selfplay
