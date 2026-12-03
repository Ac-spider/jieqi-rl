#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

namespace selfplay::search_detail {

using RevealPool = std::array<std::uint8_t, 6>;

// Flip candidates in one halving block use a common identity. Cover all possible
// identities first, then allocate additional worlds according to the mover's pool.
struct RevealSchedule {
    std::array<std::uint32_t, 6> worlds{};
    std::uint32_t last_world = 0;
    std::uint8_t kind = 0;

    std::uint8_t choose(const RevealPool& pool, std::uint32_t world, double offset) {
        if (last_world == world) return kind;
        int selected = -1;
        double best = -1;
        for (unsigned i = 0; i < pool.size(); ++i) {
            if (!pool[i]) continue;
            const double tie = std::fmod(offset + 0.6180339887498949 * i, 1.0);
            // Every present type has at most five pieces, so 100 prioritizes unobserved types.
            const double priority = worlds[i] ? static_cast<double>(pool[i]) / (worlds[i] + 1) : 100.0;
            const double score = priority + 1e-9 * tie;
            if (score > best) {
                best = score;
                selected = i;
            }
        }
        ++worlds[selected];
        last_world = world;
        kind = static_cast<std::uint8_t>(selected + 1);
        return kind;
    }
};

// Each candidate has its own estimates. A finite coverage-first sample does not
// have the natural identity frequencies, so weight its strata by the mover's odds.
struct RevealReturns {
    std::array<double, 6> sums{};
    std::array<std::int32_t, 6> visits{};

    std::optional<double> update(std::uint8_t kind, double value, const RevealPool& pool) {
        sums[kind - 1] += value;
        ++visits[kind - 1];
        double weighted = 0;
        unsigned total = 0;
        for (unsigned i = 0; i < pool.size(); ++i) {
            if (!pool[i]) continue;
            if (!visits[i]) return std::nullopt;
            weighted += pool[i] * sums[i] / visits[i];
            total += pool[i];
        }
        return weighted / total;
    }
};

}  // namespace selfplay::search_detail
