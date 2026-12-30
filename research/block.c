#include <immintrin.h>
#ifdef _WIN32
#define EXP __declspec(dllexport)
#else
#define EXP __attribute__((visibility("default")))
#endif
static inline int min2(int a,int b){return a<b?a:b;}
// Square matrices, dimension multiple of eight, tiles >=8 and multiple of eight.
EXP void blocked(int n,int tile,int mode,int pre,const float *restrict A,const float *restrict B,float *restrict C) {
 for(int i=0;i<n*n;i++) C[i]=0;
 for(int ii=0;ii<n;ii+=tile)
 for(int kk=0;kk<n;kk+=tile)
 for(int jj=0;jj<n;jj+=tile) {
   int e=min2(n,ii+tile),f=min2(n,kk+tile),g=min2(n,jj+tile);
   if(!mode) {
    for(int i=ii;i<e;i++)for(int k=kk;k<f;k++)for(int j=jj;j<g;j++)
     C[i*n+j]+=A[i*n+k]*B[k*n+j];
   } else {
    for(int i=ii;i<e;i+=4)for(int j=jj;j<g;j+=8) {
     __m256 a=_mm256_loadu_ps(C+i*n+j),b=_mm256_loadu_ps(C+(i+1)*n+j),c=_mm256_loadu_ps(C+(i+2)*n+j),d=_mm256_loadu_ps(C+(i+3)*n+j);
     for(int k=kk;k<f;k++){
      if(pre>0 && k+pre<f)_mm_prefetch((char*)(B+(k+pre)*n+j),_MM_HINT_T0);
      __m256 w=_mm256_loadu_ps(B+k*n+j);
      a=_mm256_fmadd_ps(_mm256_set1_ps(A[i*n+k]),w,a);
      b=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+1)*n+k]),w,b);
      c=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+2)*n+k]),w,c);
      d=_mm256_fmadd_ps(_mm256_set1_ps(A[(i+3)*n+k]),w,d);
     }
     _mm256_storeu_ps(C+i*n+j,a);_mm256_storeu_ps(C+(i+1)*n+j,b);_mm256_storeu_ps(C+(i+2)*n+j,c);_mm256_storeu_ps(C+(i+3)*n+j,d);
    }
   }
 }
}
// Affine activation followed by elementwise multiplication, with or without spills.
EXP void post(int n,int fused,const float* x,const float* y,float* out,float* buf) {
 __m256 z=_mm256_setzero_ps(),bias=_mm256_set1_ps(.25f);
 for(int i=0;i<n;i+=8){
   __m256 a=_mm256_max_ps(z,_mm256_add_ps(_mm256_loadu_ps(x+i),bias));
   if(fused)_mm256_storeu_ps(out+i,_mm256_mul_ps(a,_mm256_loadu_ps(y+i)));
   else _mm256_storeu_ps(buf+i,a);
 }
 if(!fused)for(int i=0;i<n;i+=8)_mm256_storeu_ps(out+i,_mm256_mul_ps(_mm256_loadu_ps(buf+i),_mm256_loadu_ps(y+i)));
}
