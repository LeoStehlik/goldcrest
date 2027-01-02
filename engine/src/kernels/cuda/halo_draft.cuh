// Greedy DFlash-2 proposals on the gfx1151 build. The three-bit estimate
// only chooses draft candidates for an exact Q8_0 re-score. The target's
// vocabulary projection and its scores are independent of this buffer.
#pragma once

namespace strata::kernels::halo_screen {
struct Q80 { half d; int8_t qs[32]; };
struct Q81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q80) == 34 && sizeof(Q81) == 36);

// One row covers 2,048 inputs. Store the low two bits separately from the
// third bit so a wave can unpack four groups of signed bytes per lane.
struct alignas(128) DraftRow {
    uint32_t low[128], high[64];
    half d[64];
};
static_assert(sizeof(DraftRow) == 896);

__device__ __forceinline__ float reduce_gc(float v) {
#define GC_ADD(N) v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), N, 0xf, 0xf, false))
    GC_ADD(0x161); GC_ADD(0x162); GC_ADD(0x164); GC_ADD(0x168);
#undef GC_ADD
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
}

// Fit one scale per Q8_0 block to the signed levels ±1, ±3, ±5 and ±7.
// Start from peak and RMS estimates. Each update solves for the scale
// with the levels held fixed. Only the original weights enter the fit.
__global__ void fit_draft(const Q80* __restrict__ w, DraftRow* __restrict__ out, int n, int stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = i >> 6, b = i & 63;
    const Q80& a = w[((r * stride) % n) * 64 + b];
    float q[32], ss = 0.f, peak = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        q[j] = float(a.qs[j]);
        ss = fmaf(q[j], q[j], ss);
        peak = fmaxf(peak, fabsf(q[j]));
    }
    float best = 0.f, scale = 1.f;
    for (int attempt = 0; attempt < 3; ++attempt) {
        const float initial = attempt == 0 ? peak / 7 * .99f
            : .29f * sqrtf(ss / 32.f) * (attempt == 1 ? .88f : 1.04f);
        float test = fmaxf(.01f, initial);
        for (int iter = 0; iter < 6; ++iter) {
            float dot = 0.f, energy = 0.f;
            const float inv = .5f / test;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float v = fabsf(q[j]);
                const int g = 2 * min(int(v * inv), 3) + 1;
                dot = fmaf(v, float(g), dot);
                energy += float(g * g);
            }
            const float next = dot / energy;
            const float improvement = test * (dot + dot - test * energy);
            if (improvement > best) {
                scale = test;
                best = improvement;
            }
            if (test == next || next <= 0.f) break;
            test = next;
        }
    }
    uint32_t high = 0;
#pragma unroll
    for (int z = 0; z < 2; ++z) {
        uint32_t low = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = q[z * 16 + j];
            const int k = min(int(fabsf(v) * (.5f / scale)), 3);
            const unsigned val = v < 0.f ? 3 - k : 4 + k;
            low |= (val & 3u) << (8 * (j % 4) + 2 * (j / 4));
            high |= (val >> 2) << (8 * (j % 4) + j / 4 + z * 4);
        }
        out[r].low[2 * b + z] = low;
    }
    out[r].high[b] = high;
    out[r].d[b] = __float2half(__half2float(a.d) * scale);
}

__device__ __forceinline__ int unpack(uint32_t low, uint32_t high, int j, int off) {
    const uint32_t u = ((low >> (j * 2)) & 0x03030303u) | (((high >> (j + off)) & 0x01010101u) << 2);
    // Convert four indices to 2 * u - 7 without carries between bytes.
    return (int) (((u * 2u) + 0x79797979u) ^ 0x80808080u);
}

// A wave screens two rows for all seven draft positions. We initialize a
// padded last pair during fitting but never write an extra output element.
__global__ void __launch_bounds__(128) draft_screen(const DraftRow* __restrict__ w,
                                                    const Q81* __restrict__ x, float* __restrict__ y, int n) {
    const int lane = threadIdx.x & 31;
    const int r = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    if (r >= n) return;
    float sum[2][7] = {};
#pragma unroll 1
    for (int group = 0; group < 4; ++group) {
        const int block = group * 16 + (lane >> 1);
        uint32_t low[2], high[2];
        float d[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            low[k] = w[r + k].low[32 * group + lane];
            high[k] = w[r + k].high[block];
            d[k] = __half2float(w[r + k].d[block]);
        }
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            const Q81* a = x + 64 * c + block;
            const int* v = reinterpret_cast<const int*>(a->qs + 16 * (lane & 1));
            const float dx = __low2float(a->ds);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                int t = 0;
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int value = unpack(low[j], high[j], l, (lane & 1) * 4);
                    t = __builtin_amdgcn_sudot4(true, value, true, v[l], t, false);
                }
                sum[j][c] = fmaf(float(t), d[j] * dx, sum[j][c]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
#pragma unroll
        for (int c = 0; c < 7; ++c) {
            const float s = reduce_gc(sum[k][c]);
            if (lane == 0 && r + k < n) y[c * n + r + k] = s;
        }
    }
}

// Optional compressed draft screen. These two matrices propose rows to re-score.
// Only the original seven Q8_0 scores per row enter selection or verification.
template<int Blocks>
__global__ void __launch_bounds__(128) halo_draft_basis(const Q80* __restrict__ w,
        const Q81* __restrict__ x, float* __restrict__ y, int rank) {
    const int lane=threadIdx.x&31;
    const int r=blockIdx.x*4+threadIdx.x/32;
    float z[7]={};
#pragma unroll 2
    for(int j=0;j<Blocks/8;++j){
        const int block=j*8+lane/4, off=(lane&3)*8;
        const Q80& a=w[r*Blocks+block];
        int2 ww;
        __builtin_memcpy(&ww,a.qs+off,8);
        const float sc=__half2float(a.d);
#pragma unroll
        for(int t=0;t<7;t++) {
            const Q81& h=x[t*Blocks+block];
            const int* v=reinterpret_cast<const int*>(h.qs+off);
            int dot=__builtin_amdgcn_sudot4(true,ww.x,true,v[0],0,false);
            dot=__builtin_amdgcn_sudot4(true,ww.y,true,v[1],dot,false);
            z[t]=fmaf(float(dot),sc*__low2float(h.ds),z[t]);
        }
    }
#pragma unroll
    for(int t=0;t<7;++t){
        const float val=reduce_gc(z[t]);
        if(!lane)y[t*rank+r]=val;
    }
}

__global__ void __launch_bounds__(128) halo_basis_quant(const float* __restrict__ v,Q81* __restrict__ blocks) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    float a=v[i],m=fabsf(a);
#pragma unroll
    for(int k=16;k;k>>=1)m=fmaxf(__shfl_xor(m,k),m);
    const int lane=i&31,seg=i/32;
    const float d=m/127.f;
    if(!lane)blocks[seg].ds=__floats2half2_rn(d,0.f);
    blocks[seg].qs[lane]=(int8_t)(m>0?__float2int_rn(a*(127.f/m)):0);
}

template<int R,int B>
__global__ void __launch_bounds__(B) halo_basis_rank(const unsigned* __restrict__ w,const half* __restrict__ d,
        const Q81* __restrict__ x,float* __restrict__ approx,int n,int rank) {
    const int lane=threadIdx.x&31;
    const int first=(blockIdx.x*(B/32)+threadIdx.x/32)*R;
    if(first>=n)return;
    const int nb=rank/32;
    float sum[R][7]={};
#pragma unroll 1
    for(int h=0;h<nb;h+=8){
        const int block=h+(lane>>2), offset=(lane&3)*8;
        int2 q[R];float scale[R];
#pragma unroll
        for(int j=0;j<R;j++){
            const int r=first+j;
            const unsigned v=w[(r*nb+h)*4+lane];
            const unsigned lo=v&0x0f0f0f0fu,hi=(v>>4)&0x0f0f0f0fu;
            q[j].x=int((lo+0x78787878u)^0x80808080u);
            q[j].y=int((hi+0x78787878u)^0x80808080u);
            scale[j]=__half2float(d[r*nb+block]);
        }
#pragma unroll
        for(int t=0;t<7;++t) {
            const auto* xb=x+t*nb+block;
            const auto* v=reinterpret_cast<const int*>(xb->qs+offset);
            const float dx=__low2float(xb->ds);
#pragma unroll
            for(int j=0;j<R;++j) {
                int dot=__builtin_amdgcn_sudot4(true,q[j].x,true,v[0],0,false);
                dot=__builtin_amdgcn_sudot4(true,q[j].y,true,v[1],dot,false);
                sum[j][t]=fmaf(scale[j]*dx,float(dot),sum[j][t]);
            }
        }
    }
#pragma unroll
    for(int j=0;j<R;++j){
#pragma unroll
        for(int t=0;t<7;++t){
            const float u=reduce_gc(sum[j][t]);
            if(!lane)approx[t*n+first+j]=u;
        }
    }
}

// Keep the low-to-high butterfly of reduce_gc. Interleave rows and draft
// positions, keeping one of the outputs of a butterfly on each lane.
template<int P,int S=1>
__device__ __forceinline__ float halo_rank_sum(float *v, int lane){
    if constexpr(S==32)return v[0];
    else if constexpr(P==1){
        float a=v[0];
        if constexpr(S<16)
            a+=__int_as_float(__builtin_amdgcn_update_dpp(0,__float_as_int(a),0x160+S,0xf,0xf,false));
        else a+=__int_as_float(__builtin_amdgcn_permlanex16(0,__float_as_int(a),0x76543210,0xfedcba98,false,false));
        return halo_rank_sum<1,2*S>(&a,lane);
    }else{
#pragma unroll
        for(int j=0;j<P/2;j++){
            float a=v[2*j],b=v[2*j+1],take=(lane&S)?a:b;
            if constexpr(S<16)
                take=__int_as_float(__builtin_amdgcn_update_dpp(0,__float_as_int(take),0x160+S,0xf,0xf,false));
            else take=__int_as_float(__builtin_amdgcn_permlanex16(0,__float_as_int(take),0x76543210,0xfedcba98,false,false));
            v[j]=((lane&S)?b:a)+take;
        }
        return halo_rank_sum<P/2,2*S>(v,lane);
    }
}
// Four 256-dimensional rows and seven draft positions, one wave.
__global__ void __launch_bounds__(128) halo_basis_short(const unsigned* __restrict__ w,const half* __restrict__ d,
        const Q81* __restrict__ x,float* __restrict__ approx,int n){
    constexpr int NB=8, R=4, B=128, P=32, Size=32;
    const int lane=threadIdx.x&31;
    const int first=(blockIdx.x*(B/32)+threadIdx.x/32)*R;
    if(first>=n)return;
    const int block=lane>>2, offset=(lane&3)*8;
    float sum[Size]={};
    int2 q[R];float scale[R];
#pragma unroll
    for(int j=0;j<R;j++){
        const int r=first+j;
        const unsigned v=w[r*32+lane];
        q[j].x=int(((v&0x0f0f0f0fu)+0x78787878u)^0x80808080u);
        q[j].y=int((((v>>4)&0x0f0f0f0fu)+0x78787878u)^0x80808080u);
        scale[j]=__half2float(d[r*NB+block]);
    }
#pragma unroll
    for(int t=0;t<7;t++) {
        const auto* xb=x+t*NB+block;
        const auto* v=reinterpret_cast<const int*>(xb->qs+offset);
        const float dx=__low2float(xb->ds);
#pragma unroll
        for(int j=0;j<R;j++) {
            int dot=__builtin_amdgcn_sudot4(true,q[j].x,true,v[0],0,false);
            dot=__builtin_amdgcn_sudot4(true,q[j].y,true,v[1],dot,false);
            sum[t*R+j]=fmaf(scale[j]*dx,float(dot),0.f);
        }
    }
    const float u=halo_rank_sum<P>(sum,lane);
    const int r=lane%R, t=lane/R;
    if(t<7)approx[t*n+first+r]=u;
}

template<int Blocks>
static void halo_project_basis(const void* packed,const Q81* input,float* tmp,float* approx,int n,int rank,int policy,hipStream_t stream){
    const auto* b=static_cast<const Q80*>(packed);
    auto* wt=reinterpret_cast<const unsigned*>(b+rank*Blocks);
    auto* factors=reinterpret_cast<const half*>(wt+n*(rank/8));
    auto* low=reinterpret_cast<Q81*>(tmp+7*rank);
    halo_draft_basis<Blocks><<<rank/4,128,0,stream>>>(b,input,tmp,rank);
    halo_basis_quant<<<7*rank/128,128,0,stream>>>(tmp,low);
    if(policy==5 && rank==256 && !(n&3))
        halo_basis_short<<<(n+15)/16,128,0,stream>>>(wt,factors,low,approx,n);
    else if(policy==1) halo_basis_rank<1,128><<<(n+3)/4,128,0,stream>>>(wt,factors,low,approx,n,rank);
    else if(policy==3) halo_basis_rank<4,128><<<(n+15)/16,128,0,stream>>>(wt,factors,low,approx,n,rank);
    else if(policy==4) halo_basis_rank<2,256><<<(n+15)/16,256,0,stream>>>(wt,factors,low,approx,n,rank);
    else halo_basis_rank<2,128><<<(n+7)/8,128,0,stream>>>(wt,factors,low,approx,n,rank);
}

// The screened head emits four exact scores per group, with the original vocabulary row numbers.
struct ShortlistEntry { float value; int index; };
template<int B, int Items>
__global__ void __launch_bounds__(B) halo_sparse_pick(
        const ShortlistEntry* __restrict__ row, int entries, const int32_t* __restrict__ ids,
        float* __restrict__ val,int* __restrict__ tok) {
    constexpr int W=B/32;
    const int c=blockIdx.x;
    const int t=threadIdx.x, w=t>>5, lane=t&31;
    __shared__ float bests[W];
    __shared__ int indices[W];
    ShortlistEntry a[Items];
#pragma unroll
    for(int j=0;j<Items;++j){
        const int i=t+j*B;
        a[j]=(i<entries) ? row[c*entries+i] : ShortlistEntry{-INFINITY,0x7fffffff};
    }
#pragma unroll 1
    for(int k=0;k<16;++k) {
        float v=-INFINITY;int index=0x7fffffff;
#pragma unroll
        for(int j=0;j<Items;++j) {
            if (a[j].value>v||(a[j].value==v&&a[j].index<index)) {v=a[j].value;index=a[j].index;}
        }
        float top=v;
#pragma unroll
        for(int d=1;d<32;d*=2)top=fmaxf(top,__shfl_xor(top,d));
        int win=(v==top)?index:0x7fffffff;
#pragma unroll
        for(int d=1;d<32;d*=2)win=min(win,__shfl_xor(win,d));
        if(!lane){bests[w]=top;indices[w]=win;}
        __syncthreads();
        float exact=lane<W?bests[lane]:-INFINITY;
        int pos=lane<W?indices[lane]:0x7fffffff;
        float maxall=exact;
#pragma unroll
        for(int d=1;d<32;d*=2)maxall=fmaxf(maxall,__shfl_xor(maxall,d));
        pos=exact==maxall?pos:0x7fffffff;
#pragma unroll
        for(int d=1;d<32;d*=2)pos=min(pos,__shfl_xor(pos,d));
#pragma unroll
        for(int j=0;j<Items;++j)if(a[j].index==pos) {
            val[c*16+k]=a[j].value;
            tok[c*16+k]=ids?ids[pos]:pos;
            a[j].value=-INFINITY;
        }
        __syncthreads();
    }
}

// Select four candidates per permuted group of 256. Restore the original
// vocabulary indices for the existing top-k and pair selector.
template<bool Sparse, int Blocks = 64>
__global__ void __launch_bounds__(128) draft_refine(
        const float* __restrict__ approx, const Q80* __restrict__ w, const Q81* __restrict__ x,
        float* __restrict__ y, int n, int stride, ShortlistEntry* __restrict__ compact) {
    const int lane = threadIdx.x & 31;
    const int base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 256, c = blockIdx.y;
    if (base >= n) return;
    float s[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int id = base + 32 * k + lane;
        s[k] = id < n ? approx[c * n + id] : -INFINITY;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        float best = -INFINITY;
        int code = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (s[k] > best) { best = s[k]; code = k; }
        }
        float peak = best;
#pragma unroll
        for (int h = 1; h < 32; h *= 2) peak = fmaxf(peak, __shfl_xor(peak, h));
        if (peak == -INFINITY) return;
        const int lead = __ffs((unsigned) __ballot(best == peak)) - 1;
        const int tag = base + lead + 32 * __shfl(code, lead);
        const int r = (tag * stride) % n;
        if (lane == lead) {
#pragma unroll
            for (int k = 0; k < 8; ++k) if (k == code) s[k] = -INFINITY;
        }
        float acc = 0.f;
#pragma unroll
        for (int m = 0; m < Blocks/8; ++m) {
            const int bi = m * 8 + (lane >> 2), offset = (lane & 3) * 8;
            const auto* xb = x + Blocks * c + bi;
            const auto* a = w + Blocks * r + bi;
            int2 q;
            __builtin_memcpy(&q, a->qs + offset, 8);
            const int* v = reinterpret_cast<const int*>(xb->qs + offset);
            int dot = __builtin_amdgcn_sudot4(true, q.x, true, v[0], 0, false);
            dot = __builtin_amdgcn_sudot4(true, q.y, true, v[1], dot, false);
            acc = fmaf(__half2float(a->d) * __low2float(xb->ds), float(dot), acc);
        }
        const float val = reduce_gc(acc);
        if (lane == 0) {
            if constexpr (Blocks == 64) y[c * n + r] = val;
            if constexpr(Sparse) compact[4*(c*((n+255)/256)+base/256)+it]={val,r};
        }
    }
}
}  // namespace strata::kernels::halo_screen

namespace strata::kernels {
void halo_draft_prepare(const void* weights, void* packed, int n, int stride) {
    using namespace halo_screen;
    const int padded = (n + 15) / 16 * 16;
    fit_draft<<<(padded * 64) / 256, 256>>>(
        static_cast<const Q80*>(weights), static_cast<DraftRow*>(packed), n, stride);
}

#if defined(GOLDCREST_FLASH_T2_BUILD)
// The Flash-Next path only uses the linear selector. It needs the top 16
// scores, with no dense logits or tail probability. Reuse logits as workspace.
void halo_flash_project(const void* weights, const void* packed, const void* x, float* approx, float* work,
                        void* stream, float* val, int* tok) {
    using namespace halo_screen;
    namespace opt = strata::core::flash;
    constexpr int n = opt::vocabulary, stride = 4099;
    static_assert(opt::entries <= 512 * 8 && opt::candidates == 4 && opt::blocks == 80);
    const auto cs = static_cast<cudaStream_t>(stream);
    halo_project_basis<opt::blocks>(packed, static_cast<const Q81*>(x), work, approx, n, opt::rank, 5, cs);
    auto* compact = reinterpret_cast<ShortlistEntry*>(approx + 7 * n);
    draft_refine<true, opt::blocks><<<dim3((n + 1023) / 1024, 7), 128, 0, cs>>>(
        approx, static_cast<const Q80*>(weights), static_cast<const Q81*>(x), work, n, stride, compact);
    halo_sparse_pick<512, 8><<<7, 512, 0, cs>>>(compact, opt::entries, nullptr, val, tok);
}
#endif

bool halo_draft_project(const void* weights, const void* packed, const void* x, float* approx,
                        float* out, int n, int stride, void* stream, const int32_t* ids, float* val, int* tok, int sparse, int rank, int policy) {
    using namespace halo_screen;
    const auto cs = static_cast<cudaStream_t>(stream);
    if(rank){
        halo_project_basis<64>(packed,static_cast<const Q81*>(x),out,approx,n,rank,policy,cs);
    }else
        draft_screen<<<(n + 7) / 8, 128, 0, cs>>>(
        static_cast<const DraftRow*>(packed), static_cast<const Q81*>(x), approx, n);
    // 0xfefefefe is a finite negative value far below an ordinary logit.
    if (cudaMemsetAsync(out, 0xfe, 7ull * n * sizeof(float), cs) != cudaSuccess) return false;
    if (!sparse){
        draft_refine<false><<<dim3((n + 1023) / 1024, 7), 128, 0, cs>>>(
            approx, static_cast<const Q80*>(weights), static_cast<const Q81*>(x), out, n, stride, nullptr);
        return true;
    }
    const int entries=4*((n+255)/256);
    ShortlistEntry* compact=reinterpret_cast<ShortlistEntry*>(approx+7*n);
    draft_refine<true><<<dim3((n + 1023) / 1024, 7), 128, 0, cs>>>(
        approx,static_cast<const Q80*>(weights),static_cast<const Q81*>(x),out,n,stride,compact);
    if (sparse==1) halo_sparse_pick<256,5><<<7,256,0,cs>>>(compact,entries,ids,val,tok);
    if (sparse==2&&entries>1536) halo_sparse_pick<512,4><<<7,512,0,cs>>>(compact,entries,ids,val,tok);
    if (sparse==2&&entries<=1536) halo_sparse_pick<512,3><<<7,512,0,cs>>>(compact,entries,ids,val,tok);
    if (sparse==3) halo_sparse_pick<128,9><<<7,128,0,cs>>>(compact,entries,ids,val,tok);
    return true;
}
}  // namespace strata::kernels
