#ifndef JIEQI_SELFPLAY_H
#define JIEQI_SELFPLAY_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(JIEQI_BUILD_DLL)
#define JS_API __declspec(dllexport)
#else
#define JS_API __declspec(dllimport)
#endif
#else
#define JS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* All operations returning int use 0 for success and fill the supplied error
   buffer (if any) on failure. Handle ownership belongs to the caller. All
   buffers are caller-owned. An engine must be used by only one thread at a time. */
typedef struct js_game js_game;
typedef struct js_engine js_engine;
/* Each side has at most 16 pieces and each piece has at most 17 destinations. */
enum { JS_BOARD = 90, JS_FEATURES = 20, JS_HISTORY = 64, JS_EVENT = 6,
       JS_ACTION_PAD = 8100, JS_MAX_LEGAL = 16 * 17, JS_ONGOING = 2 };

typedef struct js_rows {
    uint8_t* board;           /* [capacity, 90] */
    float* global_features;   /* [capacity, 20] */
    uint8_t* history;         /* [capacity, 64, 6], oldest first, left aligned */
    uint8_t* black_to_move;   /* [capacity] */
    int16_t* legal;           /* [capacity, legal_stride], padded with 8100 */
    uint16_t* history_count;  /* [capacity] */
    uint16_t* legal_count;    /* [capacity] */
    size_t capacity;
    size_t legal_stride;
} js_rows;

typedef struct js_state {
    uint32_t ply, no_capture_plies, occurrences;
    int8_t outcome;            /* red perspective, 2 if ongoing */
    uint8_t turn, in_check;
} js_state;

typedef struct js_budget { int32_t simulations, candidates, max_simulations; } js_budget;
typedef struct js_config {
    js_budget full, fast;
    int32_t opening_plies, max_plies, batch_size;
    double full_fraction, temperature, c_visit, c_scale, gumbel_scale, c_puct, adaptive_margin;
    uint8_t tactical, selfplay;
    uint8_t stratified_reveals; /* stratify identities revealed by root moves of hidden pieces */
    uint8_t stratified_captures; /* balance private identities of enemy dark victims within root rounds */
    uint8_t paired_private_histories; /* reuse a hypothetical past for two blocked worlds */
    uint8_t capture_revisits_only; /* balance samples only after the opponent child has been seen; takes precedence */
    uint8_t tree_keys; /* 0 mover views, 1 public opponent nodes, 2 views with pre-root private captures masked */
    double fpu_reduction; /* interior first-play urgency: negative keeps 0, else node value minus this * sqrt(mass) */
    double value_offset; /* added to every network value from its mover's side; cancels a side-to-move bias */
    uint8_t reveal_expectation; /* flips 1..N plies below the root: first visit backs up the mean over identities */
} js_config;

typedef struct js_position {
    uint64_t game_id;
    uint32_t ply, trace_count;
    float value;
    int16_t selected;
    int8_t proven;            /* mover perspective, 2 if no proof */
    uint8_t full;
} js_position;

typedef struct js_finished {
    uint64_t game_id, seed;
    size_t action_count;
    int8_t outcome;           /* red perspective */
    uint8_t capped;
} js_finished;

JS_API uint32_t js_abi_version(void);
/* setup is exactly 90 bytes, as returned by Setup.truth_string(). */
JS_API int js_game_create(const char* setup, js_game** output, char* error, size_t error_size);
JS_API void js_game_destroy(js_game* game);
JS_API int js_game_step(js_game* game, int16_t action, char* error, size_t error_size);
JS_API int js_game_state(const js_game* game, js_state* output, char* error, size_t error_size);
/* viewer -1 selects the mover. Other viewers are accepted for diagnostics. */
JS_API int js_game_encode(const js_game* game, int viewer, const js_rows* output,
                          char* error, size_t error_size);
/* Both board queries write 90 bytes without a trailing NUL. */
JS_API int js_game_truth(const js_game* game, char* output, char* error, size_t error_size);
JS_API int js_game_public(const js_game* game, char* output, char* error, size_t error_size);
JS_API int js_game_packed(const js_game* game, int viewer, uint8_t* output, size_t capacity,
                          char* error, size_t error_size);
JS_API int js_game_redeal(const js_game* game, uint64_t seed, js_game** output,
                          char* error, size_t error_size);
/* Copies a (sampled) game with the mover's hidden piece on square given identity kind (1-6). */
JS_API int js_game_assign_dark(const js_game* game, int square, uint8_t kind, uint64_t seed, js_game** output,
                               char* error, size_t error_size);

JS_API int js_engine_create(const js_config* config, uint64_t seed, js_engine** output,
                            char* error, size_t error_size);
JS_API void js_engine_destroy(js_engine* engine);
JS_API int js_engine_add_game(js_engine* engine, const char* setup, uint64_t setup_seed,
                              uint64_t* game_id, char* error, size_t error_size);
/* Continue a self-play game from a copy of `game`, reached from the setup of setup_seed by the
   `count` moves in `prefix` (kept in the finished record). Go-Exploit start states and forks.
   extra_plies > 0 stops the game as capped after that many moves; the first full_plies moves get a full search. */
JS_API int js_engine_add_game_from(js_engine* engine, const js_game* game, uint64_t setup_seed,
                                   const int16_t* prefix, size_t count, uint32_t extra_plies,
                                   uint8_t full_plies, uint64_t* game_id, char* error, size_t error_size);
/* Copies the source game. A null budget uses the configured full budget.
   Optional per-legal-action noise and trace allow repeatable diagnostics. */
JS_API int js_engine_add_search(js_engine* engine, const js_game* game, const js_budget* budget,
                                const double* noise, size_t noise_count, uint8_t trace,
                                uint64_t* game_id, char* error, size_t error_size);
/* Call request, evaluate the returned rows, and respond before requesting
   again. Zero rows requires no response. Results can be harvested at any time. */
JS_API int js_engine_request(js_engine* engine, const js_rows* output, size_t* rows,
                             char* error, size_t error_size);
/* All strides are measured in float elements; broadcasts (zero) are allowed. */
JS_API int js_engine_respond(js_engine* engine, const float* logits, size_t rows,
                             size_t columns, size_t row_stride, size_t col_stride,
                             const float* values, size_t value_stride, char* error, size_t error_size);
/* Streaming requests yield zero rows when games finish, before starting the next
   round. Harvest the results and refill the free slots before requesting again. */
JS_API int js_engine_stream_request(js_engine* engine, const js_rows* output, size_t* rows,
                                    char* error, size_t error_size);
/* The checkpoint step is retained on every position whose root uses this reply. */
JS_API int js_engine_stream_respond(js_engine* engine, const float* logits, size_t rows,
                                    size_t columns, size_t row_stride, size_t col_stride,
                                    const float* values, size_t value_stride, int32_t checkpoint_step,
                                    char* error, size_t error_size);
/* Peek at the front position, then pop it after reading any trace blocks.
   policy, visits and action_q have output->legal_stride elements; visits and
   action_q may be null. action_q uses NaN on unvisited actions. */
JS_API int js_engine_position(const js_engine* engine, const js_rows* output, js_position* info,
                              float* policy, int32_t* visits, double* action_q, uint8_t* found,
                              char* error, size_t error_size);
JS_API int js_engine_block(const js_engine* engine, size_t block, uint32_t* world, size_t* size,
                           int32_t* slots, double* values, size_t capacity, char* error, size_t error_size);
JS_API int js_engine_pop_position(js_engine* engine, char* error, size_t error_size);
JS_API int js_engine_stream_pop_position(js_engine* engine, int32_t* checkpoint_step,
                                         char* error, size_t error_size);
/* Finished game records are copied and removed in one call. */
JS_API int js_engine_finished(js_engine* engine, js_finished* info, int16_t* actions,
                              size_t capacity, uint8_t* found, char* error, size_t error_size);
JS_API int js_engine_stats(const js_engine* engine, uint64_t* simulations, size_t* active,
                           char* error, size_t error_size);

#ifdef __cplusplus
}
#endif
#endif
