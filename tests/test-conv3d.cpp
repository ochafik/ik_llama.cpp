// Minimal Conv3D CPU-vs-Metal parity test.
//
// Builds the same ggml_conv_3d_direct graph on a CPU backend and (if available)
// a Metal backend, sets the same f32 weights and inputs, computes, and compares
// elementwise. Reports failure with a non-zero exit code.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct backend_ctx {
    ggml_backend_t backend = nullptr;
    ggml_backend_buffer_t weights_buf = nullptr;
    ggml_context * ctx = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
};

// Builds the conv_3d_direct graph and runs it on the supplied backend.
// Returns the output tensor contents as a float vector.
static std::vector<float> run_conv_3d_direct(
        ggml_backend_t backend,
        const std::vector<float> & a_data, // [KW, KH, KD, IC*OC]
        const std::vector<float> & b_data, // [W,  H,  D,  IC*N]
        int64_t KW, int64_t KH, int64_t KD, int64_t IC, int64_t OC,
        int64_t W,  int64_t H,  int64_t D,  int64_t N,
        int s0, int s1, int s2,
        int p0, int p1, int p2,
        int d0, int d1, int d2) {

    backend_ctx bc;
    bc.backend = backend;

    // weights/inputs go into the backend buffer
    ggml_init_params init = {};
    init.mem_size   = ggml_tensor_overhead() * 8;
    init.mem_buffer = nullptr;
    init.no_alloc   = true;
    bc.ctx = ggml_init(init);

    bc.a = ggml_new_tensor_4d(bc.ctx, GGML_TYPE_F32, KW, KH, KD, IC * OC);
    bc.b = ggml_new_tensor_4d(bc.ctx, GGML_TYPE_F32, W,  H,  D,  IC * N);
    ggml_set_name(bc.a, "a");
    ggml_set_name(bc.b, "b");
    bc.weights_buf = ggml_backend_alloc_ctx_tensors(bc.ctx, bc.backend);
    if (!bc.weights_buf) {
        fprintf(stderr, "  alloc_ctx_tensors returned NULL\n");
        std::abort();
    }

    ggml_backend_tensor_set(bc.a, a_data.data(), 0, ggml_nbytes(bc.a));
    ggml_backend_tensor_set(bc.b, b_data.data(), 0, ggml_nbytes(bc.b));

    // graph
    static const size_t graph_buf_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    std::vector<uint8_t> graph_buf(graph_buf_size);
    ggml_init_params gp = {};
    gp.mem_size   = graph_buf_size;
    gp.mem_buffer = graph_buf.data();
    gp.no_alloc   = true;
    ggml_context * gctx = ggml_init(gp);

    ggml_tensor * y = ggml_conv_3d_direct(gctx, bc.a, bc.b,
                                          s0, s1, s2, p0, p1, p2, d0, d1, d2,
                                          (int)IC, (int)N, (int)OC);
    ggml_set_name(y, "y");
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, y);

    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(bc.backend));
    ggml_gallocr_alloc_graph(allocr, gf);

    if (ggml_backend_is_cpu(bc.backend)) {
        ggml_backend_cpu_set_n_threads(bc.backend, 2);
    }

    ggml_status res = ggml_backend_graph_compute(bc.backend, gf);
    if (res != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed: status=%d\n", (int)res);
        std::abort();
    }

    // find y in the executed graph (the node is the last one)
    ggml_tensor * y_out = nullptr;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (std::string(gf->nodes[i]->name) == "y") {
            y_out = gf->nodes[i];
            break;
        }
    }
    if (!y_out) {
        // graph may have stored the tensor as a leaf; fall back to y itself
        y_out = y;
    }
    std::vector<float> out(ggml_nelements(y_out));
    ggml_backend_tensor_get(y_out, out.data(), 0, ggml_nbytes(y_out));

    ggml_gallocr_free(allocr);
    ggml_free(gctx);
    ggml_backend_buffer_free(bc.weights_buf);
    ggml_free(bc.ctx);
    return out;
}

int main() {
    // small canonical configuration
    const int64_t KW = 2, KH = 2, KD = 2;
    const int64_t IC = 2, OC = 4;
    const int64_t W = 4, H = 4, D = 4;
    const int64_t N = 1;

    const int s0 = 1, s1 = 1, s2 = 1;
    const int p0 = 0, p1 = 0, p2 = 0;
    const int d0 = 1, d1 = 1, d2 = 1;

    // deterministic random input
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> a_data(KW * KH * KD * IC * OC);
    for (auto & v : a_data) v = dist(gen);

    std::vector<float> b_data(W * H * D * IC * N);
    for (auto & v : b_data) v = dist(gen);

    fprintf(stderr, "Running CPU conv_3d_direct ...\n");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    auto cpu_out = run_conv_3d_direct(cpu, a_data, b_data,
                                      KW, KH, KD, IC, OC,
                                      W, H, D, N,
                                      s0, s1, s2, p0, p1, p2, d0, d1, d2);
    ggml_backend_free(cpu);
    fprintf(stderr, "  CPU output: %zu elements\n", cpu_out.size());

#ifdef GGML_USE_METAL
    fprintf(stderr, "Running Metal conv_3d_direct ...\n");
    ggml_backend_metal_log_set_callback([](enum ggml_log_level level, const char * text, void * /*ud*/) {
        fprintf(stderr, "[metal %d] %s", (int)level, text);
    }, nullptr);
    ggml_backend_t mtl = ggml_backend_metal_init();
    if (!mtl) {
        fprintf(stderr, "  Metal init returned NULL; skipping Metal comparison.\n");
        return 0;
    }
    fprintf(stderr, "  Metal init succeeded.\n");
    ggml_backend_metal_set_n_cb(mtl, 1);
    auto metal_out = run_conv_3d_direct(mtl, a_data, b_data,
                                        KW, KH, KD, IC, OC,
                                        W, H, D, N,
                                        s0, s1, s2, p0, p1, p2, d0, d1, d2);
    ggml_backend_free(mtl);
    fprintf(stderr, "  Metal output: %zu elements\n", metal_out.size());

    // compare
    if (cpu_out.size() != metal_out.size()) {
        fprintf(stderr, "size mismatch: cpu=%zu metal=%zu\n", cpu_out.size(), metal_out.size());
        return 1;
    }
    const float atol = 1e-4f;
    const float rtol = 1e-4f;
    int n_bad = 0;
    float max_abs_diff = 0.f;
    float max_rel_diff = 0.f;
    for (size_t i = 0; i < cpu_out.size(); ++i) {
        const float c = cpu_out[i];
        const float m = metal_out[i];
        const float adiff = std::fabs(c - m);
        const float denom = std::max(std::fabs(c), std::fabs(m));
        const float rdiff = denom > 0.f ? adiff / denom : 0.f;
        max_abs_diff = std::max(max_abs_diff, adiff);
        max_rel_diff = std::max(max_rel_diff, rdiff);
        if (adiff > atol && rdiff > rtol) {
            if (n_bad < 8) {
                fprintf(stderr, "  diff @%zu: cpu=%.6f metal=%.6f adiff=%.3e rdiff=%.3e\n",
                        i, c, m, adiff, rdiff);
            }
            ++n_bad;
        }
    }
    fprintf(stderr, "CPU-vs-Metal: max_abs_diff=%.3e max_rel_diff=%.3e n_bad=%d/%zu\n",
            max_abs_diff, max_rel_diff, n_bad, cpu_out.size());
    if (n_bad > 0) {
        fprintf(stderr, "FAIL: CPU/Metal mismatch beyond tolerance.\n");
        return 1;
    }
    fprintf(stderr, "PASS: CPU and Metal agree within tolerance.\n");
#else
    fprintf(stderr, "GGML_USE_METAL not defined; skipping Metal comparison.\n");
#endif

    return 0;
}
