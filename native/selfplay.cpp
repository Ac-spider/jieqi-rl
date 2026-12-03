#include "selfplay.h"
#include "selfplay_search.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string_view>

struct js_game {
    selfplay::Game game;
};

struct js_engine {
    selfplay::Budget budget;
    selfplay::Engine engine;

    js_engine(selfplay::Config config, uint64_t seed) : budget(config.full), engine(config, seed) {}
};

namespace {

void message(char* buffer, size_t capacity, std::string_view error) noexcept {
    if (!buffer || !capacity) return;
    const auto length = std::min(error.size(), capacity - 1);
    if (length) std::copy_n(error.data(), length, buffer);
    buffer[length] = '\0';
}

template<class Function>
int guarded(char* error, size_t capacity, Function operation) noexcept {
    message(error, capacity, {});
    try {
        operation();
        return 0;
    } catch (const std::invalid_argument& failure) {
        message(error, capacity, failure.what());
        return 1;
    } catch (const std::exception& failure) {
        message(error, capacity, failure.what());
        return 2;
    } catch (...) {
        message(error, capacity, "unknown native failure");
        return 2;
    }
}

template<class... Pointers>
void require(Pointers... pointers) {
    if (!(pointers && ...)) throw std::invalid_argument("null self-play ABI input or output");
}

void validate_rows(const js_rows* output) {
    require(output);
    require(output->board, output->global_features, output->history, output->black_to_move,
            output->legal, output->history_count, output->legal_count);
    if (!output->capacity || output->legal_stride < JS_MAX_LEGAL) {
        throw std::invalid_argument("row output needs positive capacity and legal stride at least JS_MAX_LEGAL");
    }
}

void write_row(const selfplay::Encoded& row, const js_rows& out, size_t index) {
    auto* legal = out.legal + index * out.legal_stride;
    std::copy(row.legal.begin(), row.legal.end(), legal);
    std::fill(legal + row.legal.size(), legal + out.legal_stride, JS_ACTION_PAD);
    std::copy(row.board.begin(), row.board.end(), out.board + index * JS_BOARD);
    std::copy(row.global.begin(), row.global.end(), out.global_features + index * JS_FEATURES);
    std::copy(row.history.begin(), row.history.end(), out.history + index * JS_HISTORY * JS_EVENT);
    out.history_count[index] = row.history_count;
    out.legal_count[index] = static_cast<uint16_t>(row.legal.size());
    out.black_to_move[index] = row.black;
}

selfplay::Budget make_budget(const js_budget& budget) {
    return {budget.simulations, budget.candidates, budget.max_simulations};
}

int request_rows(js_engine* engine, const js_rows* output, size_t* rows, bool yield_for_refill,
                 char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, rows);
        validate_rows(output);
        *rows = engine->engine.request(output->capacity, yield_for_refill);
        for (size_t index = 0; index < *rows; ++index) write_row(engine->engine.row(index), *output, index);
    });
}

}  // namespace

extern "C" {

// Version 2 completes unvisited actions in the policy target with v_mix instead of the raw network value.
// Version 3 adds js_config.stratified_reveals and js_game_assign_dark.
// Version 4 adds js_config.stratified_captures.
// Version 5 adds the private-history pairing and capture-revisit flags.
// Version 6 adds js_config.tree_keys, js_config.fpu_reduction and js_config.value_offset.
// Version 7 adds js_config.reveal_expectation.
uint32_t js_abi_version() { return 7; }

int js_game_create(const char* setup, js_game** output, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(setup, output);
        *output = new js_game{selfplay::Game(std::string_view(setup, JS_BOARD))};
    });
}

void js_game_destroy(js_game* game) { delete game; }

int js_game_step(js_game* game, int16_t action, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game);
        game->game.step(action);
    });
}

int js_game_state(const js_game* game, js_state* output, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game, output);
        const auto& source = game->game;
        *output = {static_cast<uint32_t>(source.ply()), source.no_capture_plies(), source.occurrences(),
                   static_cast<int8_t>(source.outcome()), static_cast<uint8_t>(source.turn()), source.in_check()};
    });
}

int js_game_encode(const js_game* game, int viewer, const js_rows* output, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game);
        validate_rows(output);
        write_row(game->game.encode(viewer), *output, 0);
    });
}

int js_game_truth(const js_game* game, char* output, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game, output);
        const auto board = game->game.truth();
        std::copy(board.begin(), board.end(), output);
    });
}

int js_game_public(const js_game* game, char* output, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game, output);
        const auto board = game->game.public_board();
        std::copy(board.begin(), board.end(), output);
    });
}

int js_game_packed(const js_game* game, int viewer, uint8_t* output, size_t capacity,
                   char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game);
        const auto packed = game->game.packed(viewer);
        if (capacity < packed.size()) throw std::invalid_argument("packed history output is too small");
        if (!packed.empty()) {
            require(output);
            std::copy(packed.begin(), packed.end(), output);
        }
    });
}

int js_game_redeal(const js_game* game, uint64_t seed, js_game** output, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game, output);
        selfplay::Rng rng(seed);
        *output = new js_game{game->game.redeal(rng)};
    });
}

int js_game_assign_dark(const js_game* game, int square, uint8_t kind, uint64_t seed, js_game** output,
                        char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(game, output);
        selfplay::Rng rng(seed);
        auto world = game->game;
        world.assign_dark(square, kind, rng);
        *output = new js_game{std::move(world)};
    });
}

int js_engine_create(const js_config* config, uint64_t seed, js_engine** output,
                     char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(config, output);
        *output = new js_engine({make_budget(config->full), make_budget(config->fast),
                                config->opening_plies, config->max_plies, config->batch_size,
                                config->full_fraction, config->temperature, config->c_visit, config->c_scale,
                                config->gumbel_scale, config->c_puct, config->adaptive_margin,
                                config->tactical != 0, config->selfplay != 0,
                                config->stratified_reveals != 0, config->stratified_captures != 0,
                                config->capture_revisits_only != 0, config->paired_private_histories != 0,
                                config->tree_keys, config->fpu_reduction, config->value_offset, false,
                                config->reveal_expectation}, seed);
    });
}

void js_engine_destroy(js_engine* engine) { delete engine; }

int js_engine_add_game(js_engine* engine, const char* setup, uint64_t setup_seed,
                       uint64_t* game_id, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, setup, game_id);
        *game_id = engine->engine.add_game(selfplay::Game(std::string_view(setup, JS_BOARD)), setup_seed);
    });
}

int js_engine_add_game_from(js_engine* engine, const js_game* game, uint64_t setup_seed,
                            const int16_t* prefix, size_t count, uint32_t extra_plies,
                            uint8_t full_plies, uint64_t* game_id, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, game, game_id);
        if (count) require(prefix);
        *game_id = engine->engine.add_game_from(game->game, setup_seed, {prefix, count}, extra_plies, full_plies);
    });
}

int js_engine_add_search(js_engine* engine, const js_game* game, const js_budget* budget,
                         const double* noise, size_t noise_count, uint8_t trace,
                         uint64_t* game_id, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, game, game_id);
        if (noise_count) require(noise);
        *game_id = engine->engine.add_search(game->game, budget ? make_budget(*budget) : engine->budget,
                                             {noise, noise_count}, trace != 0);
    });
}

int js_engine_request(js_engine* engine, const js_rows* output, size_t* rows, char* error, size_t error_size) {
    return request_rows(engine, output, rows, false, error, error_size);
}

int js_engine_stream_request(js_engine* engine, const js_rows* output, size_t* rows,
                             char* error, size_t error_size) {
    return request_rows(engine, output, rows, true, error, error_size);
}

int js_engine_respond(js_engine* engine, const float* logits, size_t rows, size_t columns,
                      size_t row_stride, size_t col_stride, const float* values,
                      size_t value_stride, char* error, size_t error_size) {
    return js_engine_stream_respond(engine, logits, rows, columns, row_stride, col_stride,
                                    values, value_stride, -1, error, error_size);
}

int js_engine_stream_respond(js_engine* engine, const float* logits, size_t rows, size_t columns,
                             size_t row_stride, size_t col_stride, const float* values,
                             size_t value_stride, int32_t checkpoint_step, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine);
        engine->engine.respond(logits, rows, columns, row_stride, col_stride, values, value_stride,
                               checkpoint_step);
    });
}

int js_engine_position(const js_engine* engine, const js_rows* output, js_position* info,
                       float* policy, int32_t* visits, double* action_q, uint8_t* found,
                       char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, info, policy, found);
        const auto& queue = engine->engine.positions;
        *found = !queue.empty();
        if (!*found) return;
        validate_rows(output);
        const auto& result = queue.front();
        write_row(result.encoded, *output, 0);
        *info = {result.game_id, result.ply, static_cast<uint32_t>(result.trace.size()),
                 result.value, result.selected, result.proven, result.full};
        std::copy(result.policy.begin(), result.policy.end(), policy);
        if (visits) std::copy(result.visits.begin(), result.visits.end(), visits);
        if (action_q) std::copy(result.action_q.begin(), result.action_q.end(), action_q);
    });
}

int js_engine_block(const js_engine* engine, size_t block, uint32_t* world, size_t* size,
                    int32_t* slots, double* values, size_t capacity, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, world, size, slots, values);
        const auto& queue = engine->engine.positions;
        if (queue.empty() || block >= queue.front().trace.size()) throw std::invalid_argument("no such trace block");
        const auto& trace = queue.front().trace[block];
        if (capacity < trace.slots.size()) throw std::invalid_argument("trace block output is too small");
        *world = trace.world;
        *size = trace.slots.size();
        std::copy(trace.slots.begin(), trace.slots.end(), slots);
        std::copy(trace.values.begin(), trace.values.end(), values);
    });
}

int js_engine_pop_position(js_engine* engine, char* error, size_t error_size) {
    int32_t ignored;
    return js_engine_stream_pop_position(engine, &ignored, error, error_size);
}

int js_engine_stream_pop_position(js_engine* engine, int32_t* checkpoint_step, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, checkpoint_step);
        auto& queue = engine->engine.positions;
        if (queue.empty()) throw std::invalid_argument("no position to pop");
        *checkpoint_step = queue.front().checkpoint_step;
        queue.pop_front();
    });
}

int js_engine_finished(js_engine* engine, js_finished* info, int16_t* actions, size_t capacity,
                       uint8_t* found, char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, info, actions, found);
        auto& queue = engine->engine.games;
        *found = !queue.empty();
        if (!*found) return;
        const auto& game = queue.front();
        if (capacity < game.actions.size()) throw std::invalid_argument("finished game output is too small");
        *info = {game.game_id, game.seed, game.actions.size(), game.outcome, game.capped};
        std::copy(game.actions.begin(), game.actions.end(), actions);
        queue.pop_front();
    });
}

int js_engine_stats(const js_engine* engine, uint64_t* simulations, size_t* active,
                    char* error, size_t error_size) {
    return guarded(error, error_size, [&] {
        require(engine, simulations, active);
        *simulations = engine->engine.simulations();
        *active = engine->engine.active();
    });
}

}  // extern "C"
