// Build the pinned upstream C interface and extend it with a search fork.
// Including its translation unit gives the fork access to the opaque handle.
#include "c_api.cpp"

extern "C" JIEQI_API int jrl_game_clone(const jq_game* source, jq_game** result,
                                        char* error, size_t capacity) {
    return guarded(error, capacity, [&]() -> int {
        if (source == nullptr || result == nullptr) {
            throw std::invalid_argument("null clone input or output");
        }
        *result = new jq_game(*source);
        return JQ_OK;
    });
}

namespace {
constexpr int8_t no_proof = 2;

bool has_legal_reply(const jieqi::Position& position) {
    const auto& board = position.board();
    for (int from = 0; from < 90; ++from) {
        const auto& piece = board[from];
        if (piece.kind == jieqi::Kind::Empty || piece.color != position.turn()) continue;
        for (int to = 0; to < 90; ++to) {
            if (position.is_legal({from, to})) return true;
        }
    }
    return false;
}

int8_t tactical_result(const jq_game& source, jieqi::Move move, jieqi::Kind reveal,
                       const char* repeated, size_t repeated_count) {
    const auto& before = source.history.current();
    const auto next = before.apply(move, reveal);
    if (repeated_count && reveal == jieqi::Kind::Empty &&
        before.board()[move.to].kind == jieqi::Kind::Empty) {
        const auto key = next.public_board();
        for (size_t index = 0; index < repeated_count; ++index) {
            if (key == std::string_view(repeated + index * 90, 90)) {
                auto branch = source.history;
                branch.append(move);
                const auto result = branch.terminal_status(source.limit);
                if (result == jieqi::GameStatus::Ongoing) return no_proof;
                if (result == jieqi::GameStatus::Draw) return 0;
                const bool red_won = result == jieqi::GameStatus::BlackLoses;
                return red_won == (before.turn() == jieqi::Color::Red) ? 1 : -1;
            }
        }
    }
    // Outside a potential repetition, the native rules decide no-reply loss
    // before the no-capture clock. One legal reply suffices to disprove mate.
    if (!has_legal_reply(next)) return 1;
    return next.no_capture_plies() >= source.limit ? 0 : no_proof;
}
}  // namespace

extern "C" JIEQI_API int jrl_tactical_outcomes(
    const jq_game* source, const uint16_t* actions, size_t action_count,
    const char* reveals, size_t reveal_count, const char* repeated, size_t repeated_count,
    int8_t* output, char* error, size_t capacity
) {
    return guarded(error, capacity, [&]() -> int {
        if (source == nullptr || (action_count && (actions == nullptr || output == nullptr)) ||
            (reveal_count && reveals == nullptr) || (repeated_count && repeated == nullptr) ||
            reveal_count > 6) {
            throw std::invalid_argument("invalid tactical inputs or output");
        }
        const auto& board = source->history.current().board();
        for (size_t index = 0; index < action_count; ++index) {
            const auto action = actions[index];
            if (action >= 8100) throw std::invalid_argument("invalid tactical action");
            const jieqi::Move move{action / 90, action % 90};
            if (board[move.from].kind != jieqi::Kind::Dark) {
                output[index] = tactical_result(*source, move, jieqi::Kind::Empty, repeated, repeated_count);
                continue;
            }
            if (reveal_count == 0) throw std::invalid_argument("dark mover has no possible reveal");
            int8_t proof = no_proof;
            for (size_t alternative = 0; alternative < reveal_count; ++alternative) {
                const auto result = tactical_result(
                    *source, move, reveal_kind(reveals[alternative]), repeated, repeated_count
                );
                if (result == no_proof || (alternative != 0 && result != proof)) {
                    proof = no_proof;
                    break;
                }
                proof = result;
            }
            output[index] = proof;
        }
        return JQ_OK;
    });
}
