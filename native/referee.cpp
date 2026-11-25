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
