/* SOMAR Matrix CPU laboratory. Original kernels, x86-64 AVX2/F16C/FMA.
 * Inputs are trusted, validated b13801 IQ2_XXS and Q8_K buffers only.
 * GGML supplies its own grid through its public dequantizer at initialization.
 * Convert each weight once, preserving the original scales and ordering.
 */
#include <stdint.h>
#include <stddef.h>
#include <immintrin.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

typedef void (*dot_fn)(int, float *, size_t, const void *, size_t,
                       const void *, size_t, int);
typedef struct { float d; int8_t x[256]; int16_t sums[16]; } activation;
_Static_assert(sizeof(activation)==292, "q8_K");
enum { PLAIN=0, LUT18=1, LUT36=2, NIBBLE=3, HOT=4, COLD=5 };
enum { PACK=138, MAX_TILE=256 };

static inline uint16_t half(const uint8_t *p) {
    return (uint16_t)(p[0] | (unsigned)p[1]<<8);
}
static inline float sum8(__m256 x) {
    const __m128 v = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x,1));
    const __m128 s = _mm_add_ps(v, _mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(s,_mm_shuffle_ps(s,s,1)));
}
static inline int mag(int a) { return a==8 ? 0 : a==25 ? 1 : a==43 ? 2 : -1; }

/* One immutable dictionary per process. Build before starting any worker.
 * Each entry expands one 8-bit code and 7-bit sign index. */
static uint64_t signed8[32768], nib[32768];
API int sm_init(const uint8_t *grid, const uint8_t *signs) {
    for(int i=0;i<32768;i++) {
        uint64_t a=0,b=0;
        for(int j=0;j<8;j++) {
            const int v=grid[(i&255)*8+j], k=mag(v), neg=(signs[i>>8]>>j)&1;
            if(k<0) return -1;
            a|=(uint64_t)(uint8_t)(neg?-v:v)<<(8*j);
            b|=(uint64_t)(k+3*neg)<<(8*j);
        }
        signed8[i]=a;
        nib[i]=b;
    }
    return 0;
}
static inline unsigned code32(const uint8_t *u) {
    return u[4] | (uint32_t)u[5]<<8 | (uint32_t)u[6]<<16 | (uint32_t)u[7]<<24;
}

/* Pack individual columns of blocks into adjacent rows for table reuse.
 * Format 1 stores signed pair ids. Format 3 stores two interleaved groups
 * of 32 signed magnitudes as nibbles for vector shuffle lookup. */
API int sm_pack(const uint8_t *src, uint8_t *dst, const uint8_t *grid,
                const uint8_t *signs, int rows, int nb, int fmt, int interleave) {
    if (rows<1 || nb<1 || (fmt!=LUT18 && fmt!=NIBBLE)) return -1;
    for(int r=0;r<rows;r++) for(int b=0;b<nb;b++) {
        const uint8_t *w=src+66*((size_t)r*nb+b);
        uint8_t *z=dst+PACK*(interleave ? (size_t)b*rows+r : (size_t)r*nb+b);
        z[0]=w[0]; z[1]=w[1];
        for(int g=0;g<8;g++) {
            const uint8_t *u=w+2+8*g;
            const uint32_t code=code32(u);
            z[2+g]=1+2*(code>>28);
            if(fmt==NIBBLE) {
                if(!(g&1)) {
                    const uint32_t high=code32(u+8);
                    for(int i=0;i<4;i++) {
                        uint64_t pair=nib[u[i]+256*((code>>(7*i))&127)] |
                            (nib[u[8+i]+256*((high>>(7*i))&127)]<<4);
                        __builtin_memcpy(z+10+16*g+8*i, &pair, sizeof(pair));
                    }
                }
                continue;
            }
            for(int i=0;i<4;i++) {
                const int sign=signs[(code>>(7*i))&127];
                const uint8_t *v=grid+8*u[i];
                for(int j=0;j<8;j+=2) {
                    const int x=mag(v[j]),y=mag(v[j+1]);
                    if(x<0 || y<0) return -2;
                    const int sx=(sign>>j)&1,sy=(sign>>(j+1))&1;
                    z[10+16*g+4*i+j/2]=(uint8_t)(18*sx+6*x+y+3*(sx^sy));
                }
            }
        }
    }
    return 0;
}

static const int coeff[6]={8,25,43,-8,-25,-43};
static inline void prepare(int16_t *tab,const int8_t *x,int count) {
    for(int j=0;j<128;j++) {
        int16_t *t=tab+j*count;
        for(int k=0;k<count && k<18;k++) {
            t[k]=(int16_t)(x[2*j]*coeff[k/6]+x[2*j+1]*coeff[k%6]);
            if(count==36) t[k+18]=-t[k];
        }
    }
}
static inline int pair_value(int mode, const int16_t *t, int idx, const int8_t *x) {
    if(mode==LUT36) return t[idx];
    int neg=idx>=18, k=idx-18*neg;
    int s;
    if(mode==COLD || (mode==HOT && k>=6))
        s=x[0]*coeff[k/6]+x[1]*coeff[k%6];
    else s=t[k];
    return neg ? -s : s;
}
/* Preserve the native 8 accumulation lanes. The factor of 1/8 is global.
 * Individual pair sums fit int16, application of scales requires int32. */
static inline __m256 table_block(int mode,const uint8_t *w,const activation *a,
                                 const int16_t *tab,int count,__m256 total) {
    int32_t lane[8]={0};
    for(int g=0;g<8;g++) for(int j=0;j<16;j++) {
        const int k=16*g+j;
        lane[j/2]+=w[2+g]*pair_value(mode,tab+count*k,w[10+k],a->x+2*k);
    }
    const __m256 prod=_mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)lane));
    return _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(half(w))*a->d),prod,total);
}
static inline __m256 nibble_block(const uint8_t *w,const activation *a,__m256 total) {
    const __m128i one=_mm_setr_epi8(8,25,43,-8,-25,-43,0,0,0,0,0,0,0,0,0,0);
    const __m256i lut=_mm256_broadcastsi128_si256(one);
    __m256i acc=_mm256_setzero_si256();
    for(int i=0;i<4;i++) {
        const __m256i q=_mm256_loadu_si256((const __m256i*)(w+10+i*32));
        const __m256i lo=_mm256_shuffle_epi8(lut,_mm256_and_si256(q,_mm256_set1_epi8(15)));
        const __m256i hi=_mm256_shuffle_epi8(lut,_mm256_and_si256(_mm256_srli_epi16(q,4),_mm256_set1_epi8(15)));
        const __m256i u=_mm256_loadu_si256((const __m256i*)(a->x+i*64));
        const __m256i v=_mm256_loadu_si256((const __m256i*)(a->x+i*64+32));
        const __m256i l=_mm256_maddubs_epi16(_mm256_abs_epi8(lo),_mm256_sign_epi8(u,lo));
        const __m256i h=_mm256_maddubs_epi16(_mm256_abs_epi8(hi),_mm256_sign_epi8(v,hi));
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(l,_mm256_set1_epi16(w[2+i*2])));
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(h,_mm256_set1_epi16(w[3+i*2])));
    }
    return _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(half(w))*a->d),
                            _mm256_cvtepi32_ps(acc),total);
}

static inline __m256 grid_block(const uint8_t *w,const activation *a,__m256 total) {
    __m256i acc=_mm256_setzero_si256();
    for(int i=0;i<8;i++) {
        const uint8_t *u=w+2+8*i;
        const uint32_t z=code32(u);
        const __m256i s=_mm256_setr_epi64x(
            signed8[u[0]+256*(z&127)], signed8[u[1]+256*((z>>7)&127)],
            signed8[u[2]+256*((z>>14)&127)], signed8[u[3]+256*((z>>21)&127)]);
        const __m256i q=_mm256_loadu_si256((const __m256i*)(a->x+32*i));
        const __m256i t=_mm256_maddubs_epi16(_mm256_abs_epi8(s),_mm256_sign_epi8(q,s));
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(t,_mm256_set1_epi16(1+2*(z>>28))));
    }
    return _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(half(w))*a->d),
                            _mm256_cvtepi32_ps(acc),total);
}

API int sm_run(dot_fn ref, const uint8_t *w, const activation *a, float *out,
               int rows,int nb,int first,int end,int mode,int tile,int pre,int column) {
    if((!ref && mode==PLAIN) || first<0 || end>rows || first>=end || nb<=0 || tile<1 || tile>MAX_TILE ||
       mode<0 || mode>6 || pre<0 || pre>1024) return -1;
    if(mode==6) {
        for(int r=first;r<end;r++) {
            __m256 t=_mm256_setzero_ps();
            const uint8_t *p=w+(size_t)66*r*nb;
            for(int b=0;b<nb;b++,p+=66) t=grid_block(p,a+b,t);
            out[r]=0.125f*sum8(t);
        }
        return 0;
    }
    if(mode==PLAIN) {
        for(int r=first;r<end;r++) {
            if(pre && r+pre<end) _mm_prefetch((const char*)(w+66*(size_t)(r+pre)*nb),_MM_HINT_T0);
            ref(nb*256,out+r,0,w+66*(size_t)r*nb,0,a,0,1);
        }
        return 0;
    }
    if(mode==NIBBLE && !column) {
        for(int r=first;r<end;r++) {
            __m256 t=_mm256_setzero_ps();
            const uint8_t *p=w+(size_t)PACK*r*nb;
            for(int b=0;b<nb;b++,p+=PACK) {
                if(pre && b+pre<nb) _mm_prefetch((const char*)(p+PACK*pre),_MM_HINT_T0);
                t=nibble_block(p,a+b,t);
            }
            out[r]=0.125f*sum8(t);
        }
        return 0;
    }
    const int count=mode==LUT36 ? 36 : mode==HOT ? 6 : mode==LUT18 ? 18 : 0;
    int16_t tab[128*36];
    __m256 sums[MAX_TILE];
    for(int start=first;start<end;start+=tile) {
        const int size=end-start<tile ? end-start : tile;
        for(int j=0;j<size;j++) sums[j]=_mm256_setzero_ps();
        for(int b=0;b<nb;b++) {
            if(count) prepare(tab,a[b].x,count);
            const int stride=column ? PACK : PACK*nb;
            const uint8_t *p=w+(column ? (size_t)b*rows+start : (size_t)start*nb+b)*PACK;
            for(int j=0;j<size;j++) {
                const uint8_t *v=p+(size_t)stride*j;
                if(pre && j+pre<size) _mm_prefetch((const char*)(v+pre*stride),_MM_HINT_T0);
                sums[j]=mode==NIBBLE ? nibble_block(v,a+b,sums[j]) :
                         table_block(mode,v,a+b,tab,count,sums[j]);
            }
        }
        for(int j=0;j<size;j++) out[start+j]=0.125f*sum8(sums[j]);
    }
    return 0;
}

/* Callback for ggml_custom_4d, single FP32 vector. Own activation scratch
 * per native worker prevents both races and a Python callback per operation. */
typedef void (*quant_fn)(const float *, activation *, int64_t);
typedef struct {
    quant_fn quant;
    const uint8_t *weights;
    const float *x;
    float *out;
    int rows, nb, mode;
} sm_task;
API void sm_custom(void *dst,int ith,int nth,void *opaque) {
    (void)dst;
    const sm_task *t=opaque;
    activation a[108];
    const int first=t->rows*ith/nth, end=t->rows*(ith+1)/nth;
    if(first==end || t->nb>108 || t->nb<1 || (t->mode!=3 && t->mode!=6)) return;
    t->quant(t->x,a,256*t->nb);
    sm_run(NULL,t->weights,a,t->out,t->rows,t->nb,first,end,t->mode,128,0,0);
}
