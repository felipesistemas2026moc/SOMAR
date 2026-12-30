/* Qwen2.5/5120 native layer transitions. GGML owns all graphs and buffers.
   Sum partial FFNs in participant order, then add the residual exactly once.
   Build without fast-math. Never run one context from two threads. */
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
enum { D = 5120 };
API int somar_context_abi(void) { return 2; }
typedef int (*run_fn)(void *, void *);
typedef struct { void *device, *graph; float *x, *y; } graph;
typedef struct {
    run_fn run;
    graph an, att, fn;
    int32_t *pos;
    int64_t *idx;
    float *mask;
    int32_t context;
} layer;

API int somar_prepare(layer *a, int position, const float *mask, float *state, float *input) {
    if (!a || !a->run || !mask || !state || !input || !a->mask ||
        (a->context != 256 && a->context != 1024 && a->context != 2048) ||
        (unsigned)position >= (unsigned)a->context) return -1;
    *a->pos = position;
    *a->idx = position;
    memcpy(a->mask, mask, (size_t)a->context * sizeof(float));
    memcpy(a->an.x, state, D * sizeof(float));
    if (a->run(a->an.device, a->an.graph)) return -2;
    memcpy(a->att.x, a->an.y, D * sizeof(float));
    if (a->run(a->att.device, a->att.graph)) return -3;
    for (int j=0; j<D; j+=8) {
        __m256 x = _mm256_add_ps(_mm256_loadu_ps(state+j), _mm256_loadu_ps(a->att.y+j));
        _mm256_storeu_ps(state+j,x);
        _mm256_storeu_ps(a->fn.x+j,x);
    }
    if (a->run(a->fn.device, a->fn.graph)) return -4;
    memcpy(input, a->fn.y, D * sizeof(float));
    return 0;
}

API int somar_finish(float *state, const float *local, const float *p, const float *q) {
    if (!state || !local || (!p && q)) return -1;
    for (int j=0; j<D; j+=8) {
        __m256 y = _mm256_loadu_ps(local+j);
        if (p) y = _mm256_add_ps(y, _mm256_loadu_ps(p+j));
        if (q) y = _mm256_add_ps(y, _mm256_loadu_ps(q+j));
        _mm256_storeu_ps(state+j,_mm256_add_ps(_mm256_loadu_ps(state+j),y));
    }
    return 0;
}

/* x86-64 study. Preserve the order of FP32 operations even when adding a
   third participant. The compiler still owns the Windows / SysV ABI. */
API int somar_finish_asm(float *state, const float *local, const float *p, const float *q) {
    if (!state || !local || !p) return somar_finish(state,local,p,q);
    const float *stop=state+D;
    if (!q) {
        __asm__ volatile (
         "1:\n\t"
         "vmovups (%1), %%ymm0\n\t"
         "vmovups 32(%1), %%ymm1\n\t"
         "vaddps (%2), %%ymm0, %%ymm0\n\t"
         "vaddps 32(%2), %%ymm1, %%ymm1\n\t"
         "vaddps (%0), %%ymm0, %%ymm0\n\t"
         "vaddps 32(%0), %%ymm1, %%ymm1\n\t"
         "vmovups %%ymm0, (%0)\n\t"
         "vmovups %%ymm1, 32(%0)\n\t"
         "addq $64, %0\n\taddq $64, %1\n\taddq $64, %2\n\t"
         "cmpq %3, %0\n\tjne 1b\n\tvzeroupper"
         : "+&r"(state), "+&r"(local), "+&r"(p) : "r"(stop) : "memory","cc","ymm0","ymm1");
    } else {
        __asm__ volatile (
         "1:\n\t"
         "vmovups (%1), %%ymm0\n\t"
         "vmovups 32(%1), %%ymm1\n\t"
         "vaddps (%2), %%ymm0, %%ymm0\n\t"
         "vaddps 32(%2), %%ymm1, %%ymm1\n\t"
         "vaddps (%3), %%ymm0, %%ymm0\n\t"
         "vaddps 32(%3), %%ymm1, %%ymm1\n\t"
         "vaddps (%0), %%ymm0, %%ymm0\n\t"
         "vaddps 32(%0), %%ymm1, %%ymm1\n\t"
         "vmovups %%ymm0, (%0)\n\t"
         "vmovups %%ymm1, 32(%0)\n\t"
         "addq $64, %0\n\taddq $64, %1\n\taddq $64, %2\n\taddq $64, %3\n\t"
         "cmpq %4, %0\n\tjne 1b\n\tvzeroupper"
         : "+&r"(state), "+&r"(local), "+&r"(p), "+&r"(q) : "r"(stop) : "memory","cc","ymm0","ymm1");
    }
    return 0;
}

typedef int (*finish_fn)(float *,const float *,const float *,const float *);
API int somar_repeat(finish_fn f, float *state, const float *x, const float *p, const float *q, unsigned n) {
    if (!f || n>100000) return -1;
    for(unsigned i=0;i<n;++i) if (f(state,x,p,q)) return -2;
    return 0;
}

/* The 64-layer executor calls back only at the transport boundary.
   The alternative projection has a narrower, complementary FFN range. */
typedef int (*transport_fn)(int, int, float *, float *);
API int somar_decode(layer *layers, graph *ffn, int pos, const float *mask,
                     float *state, float *p, float *q, transport_fn transfer, int use_asm) {
    if (!layers || !ffn || !transfer || !state || !p || !q) return -1;
    finish_fn reduce=use_asm ? somar_finish_asm : somar_finish;
    for(int i=0;i<64;++i) {
        graph *g=&ffn[i*2];
        if(somar_prepare(layers+i,pos,mask,state,g->x)) return -2;
        int alt=transfer(i,0,g->x,0);
        if(alt<0 || alt>1) return -3;
        if(alt) { if(g[1].x!=g[0].x)memcpy(g[1].x,g[0].x,D*sizeof(float)); ++g; }
        if(layers[i].run(g->device,g->graph)) return -4;
        int n=transfer(i,1,p,q);
        if(n<1 || n>2)return -5;
        if(reduce(state,g->y,p,n==2?q:0))return -6;
    }
    return 0;
}
