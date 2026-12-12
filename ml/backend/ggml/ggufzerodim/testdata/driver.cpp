// Test driver. It calls gguf_init_from_file with the same arguments
// llama_model_loader uses (llama/llama.cpp/src/llama-model-loader.cpp).
// LoRA adapters, CLIP/mmproj files, control vectors, and GGUF splits call
// that same function and do not check dimensions first, so this is the
// shared load path.
#include "ggml.h"
#include "gguf.h"

#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <gguf>\n", argv[0]);
        return 2;
    }

    struct ggml_context *ctx = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx,
    };

    struct gguf_context *meta = gguf_init_from_file(argv[1], params);
    if (meta == nullptr) {
        std::printf("rejected\n");
        return 0;
    }

    std::printf("loaded\n");
    gguf_free(meta);
    if (ctx != nullptr) {
        ggml_free(ctx);
    }
    return 0;
}
