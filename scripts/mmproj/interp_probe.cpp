// Reproduce mtmd_graph::resize_position_embeddings() for Qwen3VL on raw F32 bytes.
// usage: interp_probe IN.bin SRC_SIDE DST_SIDE OUT.bin
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static bool read_file(const char * path, std::vector<char> & buf) {
    FILE * f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    buf.resize(n); size_t got = fread(buf.data(), 1, n, f); fclose(f);
    return got == (size_t) n;
}

int main(int argc, char ** argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s IN SRC DST OUT\n", argv[0]); return 2; }
    const int src = atoi(argv[2]);
    const int dst = atoi(argv[3]);
    const int n_embd = 768;
    std::vector<char> in;
    if (!read_file(argv[1], in) || in.size() != (size_t) n_embd * src * src * 4) {
        fprintf(stderr, "bad input (%zu bytes)\n", in.size()); return 1;
    }
    size_t mem = (size_t) 1 << 31;
    struct ggml_init_params ip = { mem, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, src, src);
    memcpy(x->data, in.data(), in.size());
    struct ggml_tensor * p = ggml_permute(ctx, x, 2, 0, 1, 3);                     // (src, src, n_embd)
    struct ggml_tensor * y = ggml_interpolate(ctx, p, dst, dst, n_embd, 1,
                                              GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    // write as (n_embd, dst*dst) contiguous: index = c + n_embd*(w + dst*h)
    std::vector<float> out((size_t) n_embd * dst * dst);
    for (int h = 0; h < dst; h++) for (int w = 0; w < dst; w++) for (int c = 0; c < n_embd; c++) {
        float * src_ptr = (float *) ((char *) y->data + (size_t) w * y->nb[0] + (size_t) h * y->nb[1] + (size_t) c * y->nb[2]);
        out[(size_t) c + (size_t) n_embd * (w + (size_t) dst * h)] = *src_ptr;
    }
    FILE * f = fopen(argv[4], "wb");
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
    ggml_free(ctx);
    printf("ok %d->%d bytes %zu\n", src, dst, out.size() * 4);
    return 0;
}
