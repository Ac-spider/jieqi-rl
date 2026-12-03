#pragma once

#include "jieqi/repetition.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace selfplay {

struct Encoded {
    std::array<std::uint8_t, 90> board{};
    std::array<float, 20> global{};
    std::array<std::uint8_t, 64 * 6> history{};
    std::uint16_t history_count = 0;
    std::uint8_t black = 0;
    std::vector<std::int16_t> legal;
};

namespace game_detail {

using jieqi::Color;
using jieqi::Kind;
using jieqi::Move;
using jieqi::Piece;
using jieqi::Position;
using Event = std::array<std::uint8_t, 6>;

inline constexpr int no_capture_limit = 80;
inline constexpr std::uint8_t unknown_capture = 8;
inline constexpr auto pool_inventory = std::array<std::uint8_t, 6>{2, 2, 2, 2, 2, 5};
inline constexpr std::string_view piece_codes = ".RNBACPKX";
inline constexpr std::array<Kind, 9> kinds{
    Kind::Empty, Kind::Rook, Kind::Horse, Kind::Elephant, Kind::Advisor,
    Kind::Cannon, Kind::Soldier, Kind::King, Kind::Dark,
};
inline constexpr std::array<std::uint8_t, 9> ids{0, 7, 1, 2, 3, 4, 5, 6, 8};
inline constexpr std::array<int, 15> red_starts{0, 1, 2, 3, 5, 6, 7, 8, 19, 25, 27, 29, 31, 33, 35};
inline constexpr std::array<int, 15> start_roles{1, 2, 3, 4, 4, 3, 2, 1, 5, 5, 6, 6, 6, 6, 6};

constexpr int flip(int square) { return (9 - square / 9) * 9 + square % 9; }
constexpr int side(Color color) { return static_cast<int>(color); }
constexpr std::uint8_t id(Kind kind) { return ids[static_cast<int>(kind)]; }
constexpr char code(int kind, Color color) {
    return kind && color == Color::Black ? static_cast<char>(piece_codes[kind] + ('a' - 'A'))
                                        : piece_codes[kind];
}

inline constexpr auto starts = [] {
    std::array<std::array<int, 15>, 2> result{};
    result[0] = red_starts;
    std::transform(red_starts.begin(), red_starts.end(), result[1].begin(), flip);
    return result;
}();

inline constexpr auto dark_roles = [] {
    std::array<std::uint8_t, 90> result{};
    for (const auto& squares : starts) {
        for (std::size_t i = 0; i < squares.size(); ++i) result[squares[i]] = start_roles[i];
    }
    return result;
}();

// A geometry superset prunes the 90 destinations tested per piece by the
// reference generator. The native legality check still decides every move.
struct Destinations {
    std::array<std::uint8_t, 17> squares{};
    std::uint8_t count = 0;
};

constexpr int absolute(int x) { return x < 0 ? -x : x; }

inline const auto destinations = [] {
    std::array<std::array<Destinations, 90>, 8> result{};
    for (int from = 0; from < 90; ++from) {
        for (int to = 0; to < 90; ++to) {
            if (from == to) continue;
            const auto x = absolute(from % 9 - to % 9);
            const auto y = absolute(from / 9 - to / 9);
            const std::array<bool, 8> possible{
                false, x == 0 || y == 0, (x == 2 && y == 1) || (x == 1 && y == 2),
                x == 2 && y == 2, x == 1 && y == 1, x == 0 || y == 0,
                x + y == 1, x + y == 1,
            };
            for (int kind = 1; kind < 8; ++kind) {
                auto& entry = result[kind][from];
                if (possible[kind]) entry.squares[entry.count++] = static_cast<std::uint8_t>(to);
            }
        }
    }
    return result;
}();

template<class Visitor>
bool visit_legal(const Position& position, Visitor visit) {
    const auto& board = position.board();
    const auto turn = position.turn();
    for (int from = 0; from < 90; ++from) {
        const auto piece = board[from];
        if (piece.kind == Kind::Empty || piece.color != turn) continue;
        const auto& candidates = destinations[piece.kind == Kind::Dark ? dark_roles[from] : id(piece.kind)][from];
        for (int index = 0; index < candidates.count; ++index) {
            const Move move{from, candidates.squares[index]};
            if (position.is_legal(move) && visit(move)) return true;
        }
    }
    return false;
}

inline bool has_reply(const Position& position) {
    return visit_legal(position, [](Move) { return true; });
}

constexpr std::uint64_t mix(std::uint64_t value) {
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

inline constexpr auto board_keys = [] {
    std::array<std::array<std::uint64_t, 17>, 90> result{};
    for (int square = 0; square < 90; ++square) {
        for (int kind = 1; kind < 17; ++kind) result[square][kind] = mix(square * 16 + kind);
    }
    return result;
}();

inline std::uint64_t board_key(int square, Piece piece) {
    return board_keys[square][piece.kind == Kind::Empty ? 0 : id(piece.kind) + 8 * side(piece.color)];
}

// Rolling event keys are accelerators only. Tree lookups compare the full
// packed history on a matching hash. The capture byte is additive so redealing
// a private capture can update its contribution without walking the history.
inline constexpr std::uint64_t event_multiplier = 0x9e3779b185ebca87ULL;
inline constexpr std::uint64_t capture_multiplier = 0x8fd34eac91c77bd7ULL;

inline std::uint64_t event_key(const Event& event) {
    return mix(event[0] | (event[1] << 7) | (event[2] << 14) | (event[3] << 15) | (event[5] << 18))
           + event[4] * capture_multiplier;
}

inline std::uint64_t event_weight(std::size_t skip) {
    std::uint64_t result = 1;
    for (std::uint64_t multiplier = event_multiplier; skip; skip >>= 1, multiplier *= multiplier) {
        if (skip & 1U) result *= multiplier;
    }
    return result;
}

struct Pool {
    std::array<std::uint8_t, 6> candidates = pool_inventory;
    std::uint8_t live = 15;
    std::uint8_t unknown = 0;

    void remove(std::uint8_t identity) {
        --live;
        if (identity == unknown_capture) ++unknown;
        else --candidates[identity - 1];
    }
};

struct CapturedDark {
    // There are at most 30 captures and at most 80 plies between them.
    std::uint16_t ply;
    std::uint8_t square;
};

struct Frame {
    Position position;
    std::shared_ptr<const Frame> parent;
    Event event;
    std::uint64_t board_hash;
    std::uint32_t quiet;  // Plies since a capture or reveal restarted repetition.
    std::uint32_t occurrences;
    int outcome;
    bool checked;
};

inline std::uint32_t count_occurrences(const Position& next, std::uint64_t hash,
                                       std::uint32_t quiet, const Frame& before) {
    if (quiet < 2) return 1;
    std::uint32_t result = 1;
    const auto* previous = before.parent.get();
    for (std::uint32_t distance = 2; distance <= quiet; distance += 2) {
        if (previous->board_hash == hash && previous->position.board() == next.board()) ++result;
        if (distance + 2 <= quiet) previous = previous->parent->parent.get();
    }
    return result;
}

inline int native_terminal(const Position& next, Move move, Kind reveal,
                           std::uint32_t quiet, const Frame& before) {
    // The native ledger also restarts on a capture or reveal. Keep the cheap
    // shared public trail while searching, and rebuild only this suffix when
    // termination is possible. Physical IDs are local to that suffix and the
    // native chase comparisons use their identity across snapshots.
    const auto history = [&] {
        if (!quiet) return jieqi::RepetitionHistory(next);
        std::array<const Frame*, no_capture_limit> suffix;
        auto* frame = &before;
        for (auto cursor = quiet - 1; cursor; --cursor) {
            suffix[cursor] = frame;
            frame = frame->parent.get();
        }
        jieqi::RepetitionHistory history(frame->position);
        for (std::uint32_t index = 1; index < quiet; ++index) {
            const auto& event = suffix[index]->event;
            history.append({event[0], event[1]});
        }
        history.append(move, reveal);
        return history;
    }();
    switch (history.terminal_status(no_capture_limit)) {
    case jieqi::GameStatus::Draw: return 0;
    case jieqi::GameStatus::RedLoses: return -1;
    case jieqi::GameStatus::BlackLoses: return 1;
    case jieqi::GameStatus::Ongoing: return 2;
    }
    throw std::logic_error("unexpected native game status");
}

inline bool can_repeat(std::uint32_t quiet, std::uint32_t occurrences) {
    return quiet >= 8 && occurrences >= 3;
}

inline std::uint64_t after_board_hash(const Frame& before, const Position& next, Move move) {
    const auto& board = before.position.board();
    return before.board_hash ^ board_key(move.from, board[move.from]) ^ board_key(move.to, board[move.to])
           ^ board_key(move.to, next.board()[move.to]);
}

}  // namespace game_detail

class Game {
    using Event = game_detail::Event;
    using Frame = game_detail::Frame;
    using Pool = game_detail::Pool;

    std::shared_ptr<const Frame> frame_;
    mutable std::shared_ptr<const std::vector<std::int16_t>> legal_;
    std::array<std::uint8_t, 90> identities_{}; // Dark truth indexed by the original square.
    std::array<std::array<Pool, 2>, 2> pools_{}; // Indexed first by viewer, then by side.
    std::array<std::array<game_detail::CapturedDark, 15>, 2> captured_dark_{};
    std::array<std::uint8_t, 2> captured_count_{};
    std::array<std::uint64_t, 2> history_hash_{};

    const jieqi::Position& position() const { return frame_->position; }

    Event event_for(const Frame& frame, int viewer) const {
        auto event = frame.event;
        if (event[5]) event[4] = event[2] == viewer ? identities_[event[1]] : game_detail::unknown_capture;
        return event;
    }

    static void validate_viewer(int viewer) {
        if (viewer != 0 && viewer != 1) throw std::invalid_argument("viewer must be 0 or 1");
    }

public:
    explicit Game(std::string_view setup) {
        using namespace game_detail;
        if (setup.size() != 90) throw std::invalid_argument("setup truth must have 90 cells");
        std::string board(90, '.');
        board[4] = 'K';
        board[85] = 'k';
        for (int color = 0; color < 2; ++color) {
            auto remaining = pool_inventory;
            for (const int square : starts[color]) {
                const auto letter = setup[square];
                const auto kind = piece_codes.find(color ? static_cast<char>(letter - ('a' - 'A')) : letter);
                if (kind < 1 || kind > 6 || !remaining[kind - 1]) {
                    throw std::invalid_argument("setup dark inventory does not match Jieqi");
                }
                --remaining[kind - 1];
                identities_[square] = static_cast<std::uint8_t>(kind);
                board[square] = color ? 'x' : 'X';
            }
        }
        for (std::size_t square = 0; square < board.size(); ++square) {
            if (board[square] != 'x' && board[square] != 'X' && setup[square] != board[square]) {
                throw std::invalid_argument("setup pieces must occupy their standard starting points");
            }
        }
        Position initial(board, Color::Red);
        std::uint64_t hash = 0;
        for (int square = 0; square < 90; ++square) hash ^= board_key(square, initial.board()[square]);
        frame_ = std::make_shared<Frame>(Frame{initial, nullptr, {}, hash, 0, 1, 2, initial.in_check(Color::Red)});
    }

    int turn() const { return game_detail::side(position().turn()); }
    std::size_t ply() const { return static_cast<std::size_t>(position().ply()); }
    std::uint32_t no_capture_plies() const { return position().no_capture_plies(); }
    std::uint32_t occurrences() const { return frame_->occurrences; }
    int outcome() const { return frame_->outcome; }
    bool in_check() const { return frame_->checked; }

    std::span<const std::int16_t> legal() const {
        if (outcome() != 2) return {};
        if (!legal_) {
            auto result = std::make_shared<std::vector<std::int16_t>>();
            result->reserve(64);
            game_detail::visit_legal(position(), [&](jieqi::Move move) {
                result->push_back(static_cast<std::int16_t>(move.from * 90 + move.to));
                return false;
            });
            legal_ = std::move(result);
        }
        return *legal_;
    }

    void step(std::int16_t action) {
        using namespace game_detail;
        if (outcome() != 2) throw std::invalid_argument("cannot move after the game ends");
        if (action < 0 || action >= 8100) throw std::invalid_argument("action must be in [0, 8100)");
        const Move move{action / 90, action % 90};
        const auto& before = position();
        const auto mover = before.board()[move.from];
        const auto target = before.board()[move.to];
        const auto reveal = mover.kind == Kind::Dark ? kinds[identities_[move.from]] : Kind::Empty;
        auto next = before.apply(move, reveal);
        const bool captured_dark = target.kind == Kind::Dark;
        const auto captured = captured_dark ? identities_[move.to] : id(target.kind);
        const auto actor = turn();
        const Event event{static_cast<std::uint8_t>(move.from), static_cast<std::uint8_t>(move.to),
                          static_cast<std::uint8_t>(actor), id(reveal), captured,
                          static_cast<std::uint8_t>(captured_dark)};
        const auto quiet = captured || event[3] ? 0 : frame_->quiet + 1;
        const auto hash = after_board_hash(*frame_, next, move);
        const auto occurrences = count_occurrences(next, hash, quiet, *frame_);
        const bool checked = next.in_check(next.turn());
        const int result = can_repeat(quiet, occurrences) || next.no_capture_plies() >= no_capture_limit || !has_reply(next)
                           ? native_terminal(next, move, reveal, quiet, *frame_) : 2;
        frame_ = std::make_shared<Frame>(Frame{std::move(next), frame_, event, hash, quiet, occurrences, result, checked});
        legal_.reset();
        if (captured_dark) {
            captured_dark_[1 - actor][captured_count_[1 - actor]++] = {static_cast<std::uint16_t>(ply()), event[1]};
        }
        for (int viewer = 0; viewer < 2; ++viewer) {
            const auto visible = event_for(*frame_, viewer);
            history_hash_[viewer] = history_hash_[viewer] * event_multiplier + event_key(visible);
            if (event[3]) pools_[viewer][actor].remove(event[3]);
            if (captured_dark) pools_[viewer][1 - actor].remove(visible[4]);
        }
    }

    std::string public_board() const { return position().public_board(); }

    std::string truth() const {
        using namespace game_detail;
        auto board = public_board();
        for (int square = 0; square < 90; ++square) {
            const auto piece = position().board()[square];
            if (piece.kind == Kind::Dark) board[square] = code(identities_[square], piece.color);
        }
        return board;
    }

    std::uint64_t packed_hash(int viewer) const {
        validate_viewer(viewer);
        return history_hash_[viewer];
    }

    std::string packed(int viewer) const {
        validate_viewer(viewer);
        std::string result(ply() * Event{}.size(), '\0');
        const auto* frame = frame_.get();
        for (auto end = result.size(); end; end -= Event{}.size(), frame = frame->parent.get()) {
            const auto event = event_for(*frame, viewer);
            std::memcpy(result.data() + end - event.size(), event.data(), event.size());
        }
        return result;
    }

    bool packed_equals(int viewer, std::string_view bytes) const {
        validate_viewer(viewer);
        if (bytes.size() != ply() * Event{}.size()) return false;
        const auto* frame = frame_.get();
        for (auto end = bytes.size(); end; end -= Event{}.size(), frame = frame->parent.get()) {
            const auto event = event_for(*frame, viewer);
            if (std::memcmp(bytes.data() + end - event.size(), event.data(), event.size())) return false;
        }
        return true;
    }

    Encoded encode(int viewer = -1) const {
        using namespace game_detail;
        if (viewer == -1) viewer = turn();
        validate_viewer(viewer);
        Encoded result;
        result.black = static_cast<std::uint8_t>(turn());
        for (int square = 0; square < 90; ++square) {
            const auto absolute_square = result.black ? flip(square) : square;
            const auto piece = position().board()[absolute_square];
            const bool opposing = side(piece.color) != result.black;
            if (piece.kind == Kind::Empty) continue;
            result.board[square] = static_cast<std::uint8_t>(piece.kind == Kind::Dark
                ? 14 + 6 * opposing + dark_roles[absolute_square] : 7 * opposing + id(piece.kind));
        }
        for (int relative = 0; relative < 2; ++relative) {
            const auto& pool = pools_[viewer][turn() ^ relative];
            auto* features = result.global.data() + relative * 8;
            for (std::size_t kind = 0; kind < pool_inventory.size(); ++kind) {
                features[kind] = static_cast<float>(static_cast<double>(pool.candidates[kind]) / pool_inventory[kind]);
            }
            features[6] = static_cast<float>(pool.live / 15.0);
            features[7] = static_cast<float>(pool.unknown / 15.0);
        }
        result.global[16] = static_cast<float>(no_capture_plies() / 80.0);
        result.global[17] = static_cast<float>(occurrences() / 3.0);
        result.global[18] = static_cast<float>(in_check());
        result.global[19] = static_cast<float>(ply() / 128.0);
        result.history_count = static_cast<std::uint16_t>(std::min<std::size_t>(ply(), 64));
        const auto* frame = frame_.get();
        for (std::size_t index = result.history_count; index; --index, frame = frame->parent.get()) {
            auto event = event_for(*frame, viewer);
            if (result.black) {
                event[0] = static_cast<std::uint8_t>(flip(event[0]));
                event[1] = static_cast<std::uint8_t>(flip(event[1]));
                event[2] ^= 1U;
            }
            std::copy(event.begin(), event.end(), result.history.begin() + (index - 1) * event.size());
        }
        const auto actions = legal();
        result.legal.assign(actions.begin(), actions.end());
        return result;
    }

    bool hidden(int square) const {
        return square >= 0 && square < 90 && position().board()[square].kind == game_detail::Kind::Dark;
    }

    // Identity counts (rook, horse, elephant, advisor, cannon, soldier) the mover cannot yet place among its own
    // hidden pieces: its dark pieces on the board and its dark pieces the opponent captured unseen.
    const std::array<std::uint8_t, 6>& own_hidden_identities() const { return pools_[turn()][turn()].candidates; }

    // In a sampled world, give the mover's hidden piece on `square` the identity `kind` (1-6) by swapping with a
    // uniformly chosen other hidden piece of the mover that holds it. Applied to a uniform redeal this yields a
    // uniform redeal conditioned on the piece's identity, so every view stays consistent. A swapped capture is
    // known to the opponent, whose pool and history hash follow the change as in redeal().
    template<class Rng>
    void assign_dark(int square, std::uint8_t kind, Rng& rng) {
        using namespace game_detail;
        const int mover = turn();
        if (!hidden(square) || side(position().board()[square].color) != mover) {
            throw std::invalid_argument("assign_dark needs one of the mover's hidden pieces");
        }
        if (kind < 1 || kind > 6) throw std::invalid_argument("assign_dark identity must be in [1, 6]");
        const auto current = identities_[square];
        if (current == kind) return;
        std::array<int, 30> holders;  // board squares, or 90 + index of a captured piece
        std::uint32_t count = 0;
        for (const int other : starts[mover]) {
            if (other != square && hidden(other) && identities_[other] == kind) holders[count++] = other;
        }
        for (int index = 0; index < captured_count_[mover]; ++index) {
            if (identities_[captured_dark_[mover][index].square] == kind) holders[count++] = 90 + index;
        }
        if (!count) throw std::logic_error("no hidden piece holds the assigned identity");
        const int holder = holders[count > 1 ? rng.below(count) : 0U];
        if (holder < 90) {
            identities_[holder] = current;
        } else {
            const auto capture = captured_dark_[mover][holder - 90];
            identities_[capture.square] = current;
            auto& theirs = pools_[1 - mover][mover];
            ++theirs.candidates[kind - 1];
            --theirs.candidates[current - 1];
            history_hash_[1 - mover] += (static_cast<std::uint64_t>(current) - kind)
                * capture_multiplier * event_weight(ply() - capture.ply);
        }
        identities_[square] = kind;
    }

    template<class Rng>
    Game redeal(Rng& rng) const {
        using namespace game_detail;
        Game world = *this;
        const int viewer = turn();
        for (int color = 0; color < 2; ++color) {
            const auto& pool = pools_[viewer][color];
            std::array<std::uint8_t, 15> identities;
            std::uint32_t count = 0;
            for (std::size_t kind = 0; kind < pool.candidates.size(); ++kind) {
                const auto copies = pool.candidates[kind];
                std::fill_n(identities.begin() + count, copies, static_cast<std::uint8_t>(kind + 1));
                count += copies;
            }
            auto draw = [&] {
                const auto sample = count > 1 ? rng.below(count) : 0U;
                const auto identity = identities[sample];
                identities[sample] = identities[--count];
                return identity;
            };
            for (const int square : starts[color]) {
                if (position().board()[square].kind == Kind::Dark) world.identities_[square] = draw();
            }
            if (color == viewer) {
                auto& theirs = world.pools_[1 - viewer][viewer];
                theirs = pool;
                theirs.unknown = 0;
                for (int index = 0; index < captured_count_[viewer]; ++index) {
                    const auto capture = captured_dark_[viewer][index];
                    const auto old = identities_[capture.square];
                    const auto identity = draw();
                    world.identities_[capture.square] = identity;
                    --theirs.candidates[identity - 1];
                    world.history_hash_[1 - viewer] += (static_cast<std::uint64_t>(identity) - old)
                        * capture_multiplier * event_weight(ply() - capture.ply);
                }
            }
        }
        return world;
    }

    std::vector<std::int8_t> tactical_outcomes() const {
        using namespace game_detail;
        const auto actions = legal();
        std::vector<std::int8_t> results;
        results.reserve(actions.size());
        for (const auto action : actions) {
            const Move move{action / 90, action % 90};
            const auto evaluate = [&](Kind reveal) {
                const auto next = position().apply(move, reveal);
                const auto quiet = reveal != Kind::Empty || position().board()[move.to].kind != Kind::Empty
                                 ? 0 : frame_->quiet + 1;
                const auto occurrences = count_occurrences(next, after_board_hash(*frame_, next, move), quiet, *frame_);
                if (can_repeat(quiet, occurrences)) {
                    const int absolute = native_terminal(next, move, reveal, quiet, *frame_);
                    return absolute == 2 || !turn() ? absolute : -absolute;
                }
                if (!has_reply(next)) return 1;
                return next.no_capture_plies() >= no_capture_limit ? 0 : 2;
            };
            if (position().board()[move.from].kind != Kind::Dark) {
                results.push_back(static_cast<std::int8_t>(evaluate(Kind::Empty)));
                continue;
            }
            const auto& candidates = pools_[turn()][turn()].candidates;
            int known = 3;
            for (std::size_t kind = 0; kind < candidates.size(); ++kind) {
                if (!candidates[kind]) continue;
                const int result = evaluate(kinds[kind + 1]);
                if (result == 2 || (known != 3 && known != result)) {
                    known = 2;
                    break;
                }
                known = result;
            }
            results.push_back(static_cast<std::int8_t>(known));
        }
        return results;
    }
};

}  // namespace selfplay
