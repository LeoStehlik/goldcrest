// Optional reversible Q8_0 layout for the single fully resident Goldcrest verifier.
// The conversion changes only the private in-process device arena.
#include "strata/core/halo_q4.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "strata/kernels/q8_1_finite.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <type_traits>
#include <mutex>
#include <map>

#if defined(STRATA_HALO_Q4_BUILD) && !defined(STRATA_HIP_GFX906)
namespace strata::core::warm {
unsigned* pulse(int*);
namespace {
using namespace strata::kernels;
struct Q81 { half2 ds; int8_t qs[32]; };
struct Q80 { half d; int8_t qs[32]; };
static_assert(sizeof(Q81)==36 && sizeof(Q80)==34);
using block_q8_0=Q80;
using block_q8_1=Q81;
#define dot4_s8(w,x,s) __builtin_amdgcn_sudot4(true,(w),true,(x),(s),false)
#define ggml_cuda_dp4a(w,x,s) dot4_s8(w,x,s)

#define STRATA_IQ_W32_DPP 1
__device__ __forceinline__ float warp_sum(float v) {
#if STRATA_IQ_W32_DPP
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#if STRATA_IQ_W32_DPP
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}
// One pass through both matrices even when all eight rows use one expert.
// Stage four activation vectors. Read the remaining rows from the Q8_1 array.
__global__ void __launch_bounds__(512) halo_gate_group(
        const unsigned long long* __restrict__ ptr, const int* __restrict__ starts,
        const int* __restrict__ groups, const int* __restrict__ token,
        const Q81* __restrict__ x, Q81* __restrict__ out, size_t) {
    constexpr int Part=256, Columns=8, NT=512, NW=NT/32;
    static_assert(NW>=8 && 32%NW==0);
    const int g=blockIdx.y;
    if(g>=*groups)return;
    const int first=starts[g], end=starts[g+1];
    if(first>=end)return;
    const int tid=threadIdx.x, lane=tid&31, wave=tid>>5;
    const int off=(lane&3)*8, tile=lane>>2;
    const auto* src=reinterpret_cast<const unsigned char*>(ptr[g]);
    __shared__ float packed[Columns][64];
    __shared__ int stage_data[4*576];
    const Q81* stage=reinterpret_cast<const Q81*>(stage_data);
    for(int i=first;i<end;i+=Columns){
        int count=min(Columns,end-i);
        if(i>first)__syncthreads();
        for(int j=0;j<min(count,4);j++){
            const auto* v=reinterpret_cast<const int*>(x+token[i+j]*64);
            for(int p=tid;p<576;p+=NT)stage_data[576*j+p]=v[p];
        }
        __syncthreads();
        auto compute=[&](auto cols) {
            constexpr int C=decltype(cols)::value;
            const Q81* vx[C];
#pragma unroll
            for(int j=0;j<C;++j)vx[j]=j>=4?x+token[i+j]*64:stage+j*64;
#pragma unroll 1
            for(int m=0;m<32/NW;m++){
                const int i0=wave+m*NW*2;
                const int i1=i0+NW;
                const int pos0=(i0<32?0:32768)+(blockIdx.x*32+(i0&31))*64;
                const int pos1=(i1<32?0:32768)+(blockIdx.x*32+(i1&31))*64;
                float acc[2][C]={};
#pragma unroll 4
                for(int k=0;k<8;++k){
                    const int b=tile+k*8;
                    int a0[C],a1[C];float sx[C];
#pragma unroll
                    for(int j=0;j<C;++j) {
                        const Q81& h=vx[j][b];
                        const int* v=reinterpret_cast<const int*>(h.qs+off);
                        a0[j]=v[0];a1[j]=v[1];sx[j]=__low2float(h.ds);
                    }
#pragma unroll
                    for(int r=0;r<2;++r){
                        const int loc=(r?pos1:pos0)+b;
                        const auto* row=src+(loc/Part)*Part*34;
                        const auto* p=reinterpret_cast<const int*>(row+32*(loc%Part)+off);
                        const auto* sc=reinterpret_cast<const uint16_t*>(row+Part*32)+(loc%Part);
                        typedef int pair_t __attribute__((ext_vector_type(2)));
                        const auto* pp=reinterpret_cast<const pair_t*>(p);
                        const auto values=__builtin_nontemporal_load(pp);
                        const int lo=values.x,hi=values.y;
                        const float sw=__half2float(__ushort_as_half(*sc));
#pragma unroll
                        for(int j=0;j<C;++j) {
                            const int z=dot4_s8(hi,a1[j],dot4_s8(lo,a0[j],0));
                            acc[r][j]=fmaf(sw*sx[j],float(z),acc[r][j]);
                        }
                    }
                }
#pragma unroll
                for(int j=0;j<C;++j) {
                    const float sa=warp_sum(acc[0][j]),sb=warp_sum(acc[1][j]);
                    if(lane==0){packed[j][i0]=sa;packed[j][i1]=sb;}
                }
            }
        };
        switch(count) {
            case 1:compute(std::integral_constant<int,1>{});break;
            case 2:compute(std::integral_constant<int,2>{});break;
            case 3:compute(std::integral_constant<int,3>{});break;
            case 4:compute(std::integral_constant<int,4>{});break;
            case 5:compute(std::integral_constant<int,5>{});break;
            case 6:compute(std::integral_constant<int,6>{});break;
            case 7:compute(std::integral_constant<int,7>{});break;
            case 8:compute(std::integral_constant<int,8>{});break;
        }
        __syncthreads();
        if(wave<count){
            float a=packed[wave][lane],b=packed[wave][lane+32];
            float v=(a/(1.0f+__expf(-a)))*b;
            const float peak=warp_max(fabsf(v));
            const float sum=warp_sum(v);
            const float scale=q8_1_finite(peak/127.0f);
            Q81& dst=out[(i+wave)*16+blockIdx.x];
            dst.qs[lane]=q8_1_quant(v,scale,peak);
            if(!lane)dst.ds=q8_1_ds(scale,sum);
        }
    }
}
template<int NT, int ROWS, int Size, int Mode, int Read>
__global__ void __launch_bounds__(NT) halo_dn_split(
        const unsigned long long* __restrict__ ptr, const int* __restrict__ starts,
        const int* __restrict__ groups, const int* __restrict__ dest,
        const block_q8_1* __restrict__ inputs, float* __restrict__ result, size_t offset,
        unsigned* progress, unsigned marker,uintptr_t delta) {
    static_assert(sizeof(block_q8_0)==34 && sizeof(block_q8_1)==36);
    constexpr int row_stride = NT / 16;
    static_assert(2048 % (ROWS * row_stride) == 0);
    const int g = blockIdx.y;
    const int left = *groups - g;
    if (left <= 0) return;
    if (blockIdx.x == 0 && threadIdx.x == 0 && left <= 24 && progress)
        atomicMax(progress, (marker << 8) | unsigned(64 - left));

    const int first = starts[g], last = starts[g+1];
    if (first >= last) return;
    const int lane = threadIdx.x & 15;
    const int row = blockIdx.x * (ROWS * row_stride) + threadIdx.x / 16;
    const int bl = lane >> 2, off = (lane & 3) * 8;
    const auto* base = reinterpret_cast<const block_q8_0*>(reinterpret_cast<const unsigned char*>(ptr[g]+delta) + offset);
    unsigned int w0[ROWS][4],w1[ROWS][4];
    float wd[ROWS][4];
#pragma unroll
    for(int r=0;r<ROWS;++r) {
#pragma unroll
        for(int k=0;k<4;++k) {
            const int pos=(row+r*row_stride)*16+bl+4*k;
            const auto* raw=reinterpret_cast<const unsigned char*>(base)+(pos/Size)*Size*34;
            const auto* p=reinterpret_cast<const unsigned*>(raw+32*(pos%Size)+off);
            const auto* sc=reinterpret_cast<const uint16_t*>(raw+Size*32)+(pos%Size);
            if constexpr(Read==0){
                typedef unsigned pair_t __attribute__((ext_vector_type(2)));
                const auto* pp=reinterpret_cast<const pair_t*>(p);
                auto v=(Mode&1)?__builtin_nontemporal_load(pp):*pp;
                w0[r][k]=v.x;w1[r][k]=v.y;
            }else{
                w0[r][k]=(Mode&1)?__builtin_nontemporal_load(p):p[0];
                w1[r][k]=(Mode&1)?__builtin_nontemporal_load(p+1):p[1];
            }
            uint16_t d=(Mode&2)?__builtin_nontemporal_load(sc):*sc;
            wd[r][k]=__half2float(__ushort_as_half(d));
        }
    }
    for(int j=first;j<last;++j) {
        float s[ROWS] = {};
#pragma unroll
        for(int k=0;k<4;++k) {
            const block_q8_1& x=inputs[j*16+bl+4*k];
            const int* v=reinterpret_cast<const int*>(x.qs+off);
            const float xs=__low2float(x.ds);
#pragma unroll
            for(int r=0;r<ROWS;++r) {
                const int d=ggml_cuda_dp4a(w1[r][k],v[1],ggml_cuda_dp4a(w0[r][k],v[0],0));
                s[r]=fmaf(wd[r][k]*xs,float(d),s[r]);
            }
        }
        const int out=dest[j];
#pragma unroll
        for(int r=0;r<ROWS;++r) {
            float v=s[r];
#define HALO_ADD(X) v += __int_as_float(__builtin_amdgcn_update_dpp(0,__float_as_int(v),X,0xf,0xf,false))
            HALO_ADD(0x168); HALO_ADD(0x164); HALO_ADD(0x162); HALO_ADD(0x161);
#undef HALO_ADD
            if (lane==0) result[size_t(out)*2048+row+r*row_stride]=v;
        }
    }
}

#undef ggml_cuda_dp4a
#undef dot4_s8
#undef STRATA_IQ_W32_DPP

constexpr int matrix_blocks=32768;
constexpr size_t matrix_bytes=size_t(matrix_blocks)*34;
constexpr size_t stride=3*matrix_bytes;
constexpr int count_experts=10240;
constexpr int block_words=256*34/4;

// Transpose 256 blocks at once. There is no overlap between the blocks
// owned by different workgroups. Both layouts occupy exactly 8704 bytes.
struct SlotPlan { int slot[256]; };
template<bool Pack,bool Selected>
__global__ void panel_reorder(const unsigned char* input,unsigned char* output, SlotPlan plan) {
    constexpr int np=3*matrix_blocks/256;
    const int i=blockIdx.x;
    const int slot=Selected ? plan.slot[blockIdx.y] : int(blockIdx.y);
    const int part=(i*256/matrix_blocks)==2 ? 64 : 256;
    const int t=threadIdx.x, p=t%part;
    const size_t from=(size_t(slot)*np+i)*block_words;
    const size_t to=(size_t(blockIdx.y)*np+i)*block_words;
    auto* a=reinterpret_cast<const uint32_t*>(input)+from;
    auto* b=reinterpret_cast<uint32_t*>(output)+to;
    __shared__ __align__(16) uint32_t staging[block_words];
    // Hold each lane's original bytes in registers across the barrier.
    uint32_t data[8];
    uint16_t scale;
    const size_t plane=size_t(t-p)*34;
    if constexpr(Pack){
        auto* q=reinterpret_cast<const Q80*>(a)+t;
        scale=__half_as_ushort(q->d);
#pragma unroll
        for(int x=0;x<8;x++)data[x]=get_int_b2(q->qs,x);
    }else{
        auto* ptr=reinterpret_cast<const uint8_t*>(a)+plane;
        scale=reinterpret_cast<const uint16_t*>(ptr+32*part)[p];
#pragma unroll
        for(int x=0;x<8;x++)data[x]=reinterpret_cast<const uint32_t*>(ptr)[p*8+x];
    }
    // Stage the new layout before the first global write. The pack may
    // change the input in place, including the first four bytes of a row.
    if constexpr(Pack){
        auto* ptr=reinterpret_cast<uint8_t*>(staging)+plane;
        reinterpret_cast<uint16_t*>(ptr+32*part)[p]=scale;
#pragma unroll
        for(int x=0;x<8;x++)reinterpret_cast<uint32_t*>(ptr)[p*8+x]=data[x];
    }else{
        auto* q=reinterpret_cast<Q80*>(staging)+t;
        q->d=__ushort_as_half(scale);
#pragma unroll
        for(int x=0;x<8;x++)__builtin_memcpy(q->qs+4*x,data+x,4);
    }
    __syncthreads();
#pragma unroll
    for(int j=t;j<block_words;j+=256)b[j]=staging[j];
}

__global__ void panel_compare(const uint8_t* a,const uint8_t* b,unsigned* mismatch) {
    const size_t i=size_t(blockIdx.x)*256+threadIdx.x;
    auto av=reinterpret_cast<const uint4*>(a)[i],bv=reinterpret_cast<const uint4*>(b)[i];
    if(av.x!=bv.x||av.y!=bv.y||av.z!=bv.z||av.w!=bv.w)atomicAdd(mismatch,1u);
}
struct Split {
    uint8_t* src=nullptr;
    unsigned char* scratch=nullptr;
    int gate=0,down=0;
    unsigned seen=0;
};
std::mutex split_mutex;
std::map<const void*,Split> split_data;

bool transform(Split& z) {
    // All chunks are checked before the verifier starts. The 816 MiB
    // temporary allocation doubles as the prompt path's workspace.
    const bool pack=z.scratch==nullptr;
    hipStream_t stream=nullptr;
    unsigned* flag=nullptr;
    unsigned errors=~0u;
    constexpr int per=128;
    static_assert(count_experts%per==0);
    constexpr size_t chunk=per*stride;
    if(hipDeviceSynchronize()!=hipSuccess ||
       hipStreamCreateWithFlags(&stream,hipStreamNonBlocking)!=hipSuccess)return false;
    bool started=false;
    auto move=[&] {
        if(pack && (hipMalloc(&z.scratch,2*chunk)!=hipSuccess || hipMalloc(&flag,4)!=hipSuccess ||
           hipMemsetAsync(flag,0,4,stream)!=hipSuccess))return false;
        SlotPlan plan{};
        for(int i=0;i<count_experts;i+=per){
            const dim3 grid(3*matrix_blocks/256,per);
            auto* p=z.src+i*stride;
            if(pack){
                if(hipMemcpyAsync(z.scratch,p,chunk,hipMemcpyDeviceToDevice,stream)!=hipSuccess)return false;
                started=true;
                panel_reorder<true,false><<<grid,256,0,stream>>>(p,p,plan);
                if(hipGetLastError()!=hipSuccess)return false;
                panel_reorder<false,false><<<grid,256,0,stream>>>(p,z.scratch+chunk,plan);
                if(hipGetLastError()!=hipSuccess)return false;
                panel_compare<<<chunk/4096,256,0,stream>>>(z.scratch,z.scratch+chunk,flag);
            }else{
                started=true;
                panel_reorder<false,false><<<grid,256,0,stream>>>(p,p,plan);
            }
            if(hipGetLastError()!=hipSuccess)return false;
        }
        if(pack && hipMemcpyAsync(&errors,flag,4,hipMemcpyDeviceToHost,stream)!=hipSuccess)return false;
        return hipStreamSynchronize(stream)==hipSuccess && (!pack || errors==0);
    };
    bool ok=move();
    if(stream)(void)hipStreamDestroy(stream);
    if(flag)(void)hipFree(flag);
    if((!pack||!ok)&&z.scratch){
        (void)hipFree(z.scratch);z.scratch=nullptr;
    }
    if(!ok&&started){
        std::fprintf(stderr,"Goldcrest split transfer error, mismatched words %u. Stopping this worker.\n",errors);
        std::abort();
    }
    if(ok&&pack)std::fprintf(stderr,"Goldcrest split checked %zu Q8 blocks, %zu bytes, scratch=%zu gate=%d down=%d\n",
            size_t(count_experts)*3*matrix_blocks,count_experts*stride,2*chunk,z.gate,z.down);
    return ok;
}
} // namespace

void release_split(const void* owner) {
    std::lock_guard<std::mutex> g(split_mutex);
    auto it=split_data.find(owner);
    if(it!=split_data.end()){
        if(it->second.scratch && !transform(it->second))std::abort();
        split_data.erase(it);
    }
}
void prepare_split(const void* owner,const uint8_t* src,int64_t nslots,int64_t blob,
        const uint64_t* offsets,const int32_t* slots,bool leaves) {
    if (!::strata::core::halo_q4_sustained()) return;
    constexpr int gate = 2, down = 1;
    std::lock_guard<std::mutex> g(split_mutex);
    if(split_data.count(owner))return;
    if(!src||!slots||leaves||nslots!=count_experts||blob!=int64_t(stride)||!split_data.empty()){
        std::fprintf(stderr,"Goldcrest split ignored for slots=%lld stride=%lld leaves=%d\n",
             (long long)nslots,(long long)blob,int(leaves));
        return;
    }
    for(int i=0;i<count_experts;i++)
        if(slots[i]<0||slots[i]>=count_experts||(offsets&&offsets[i]!=stride*i))return;
    auto& z=split_data[owner];
    z.src=const_cast<uint8_t*>(src);
    z.gate=gate;z.down=down;
    if(!transform(z))split_data.erase(owner);
}

bool active_split(const uint8_t* src) {
    std::lock_guard<std::mutex> g(split_mutex);
    return !split_data.empty() && split_data.begin()->second.src==src &&
           split_data.begin()->second.scratch!=nullptr;
}

// A general prompt kernel still sees ordinary interleaved Q8_0 blocks.
// Only the experts in this layer's route are needed. Their work uses the
// same ordered stream as their consumers.
bool split_prefill(const uint8_t* base,const int32_t* slots,const int32_t* ids,int count,
                   const uint8_t** out,void* stream) {
    std::lock_guard<std::mutex> g(split_mutex);
    if(split_data.empty()||!count)return false;
    auto& z=split_data.begin()->second;
    if(!z.scratch||base!=z.src)return false;
    if(count>256||!slots||!ids)std::abort();
    SlotPlan plan{};
    for(int j=0;j<count;j++){
        int e=ids[j];
        if(e<0||e>=256||slots[e]<0||slots[e]>=count_experts)std::abort();
        plan.slot[j]=slots[e];out[e]=z.scratch+j*stride;
    }
    panel_reorder<false,true><<<dim3(3*matrix_blocks/256,count),256,0,static_cast<hipStream_t>(stream)>>>(
                z.src,z.scratch,plan);
    if(hipGetLastError()!=hipSuccess)std::abort();
    return true;
}


// Use the very same Q8_1 operations as the grouped few-row path.
// The whole layer is resident, so one small record describes every
// pointer, input span and destination on this stream.
struct PromptRecord {
    unsigned long long ptr[256];
    int first[257];
    int count;
};
static_assert(sizeof(PromptRecord)<=3200);
__global__ void send_prompt_record(PromptRecord rec,PromptRecord* dst) {
    int t=threadIdx.x;
    if(t<rec.count){dst->ptr[t]=rec.ptr[t];dst->first[t]=rec.first[t];}
    if(t==0){dst->count=rec.count;dst->first[rec.count]=rec.first[rec.count];}
}
bool split_prompt(const uint8_t*const* ptr,const int* first,int n,
    const int* token,const int* dest,const void* x,void* temp,float* out,void* stream) {
    if(!ptr||!first||!token||!dest||!x||!out||!temp||n<1||n>256||first[0]||
       first[n]<1||first[n]>65536||sizeof(PromptRecord)+size_t(first[n])*16*sizeof(Q81)>size_t(first[n])*4096)return false;
    PromptRecord rec{};
    rec.count=n;
    rec.first[n]=first[n];
    for(int i=0;i<n;++i){
        if(!ptr[i]||first[i]>=first[i+1])return false;
        rec.ptr[i]=reinterpret_cast<unsigned long long>(ptr[i]);
        rec.first[i]=first[i];
    }
    auto s=static_cast<hipStream_t>(stream);
    auto* p=static_cast<PromptRecord*>(temp);
    auto* hq=reinterpret_cast<Q81*>(p+1);
    send_prompt_record<<<1,256,0,s>>>(rec,p);
    halo_gate_group<<<dim3(16,n),512,0,s>>>(p->ptr,p->first,&p->count,token,
                    static_cast<const Q81*>(x),hq,matrix_bytes);
    halo_dn_split<64,2,64,3,0><<<dim3(256,n),64,0,s>>>(p->ptr,p->first,&p->count,
                    dest,hq,out,2*matrix_bytes,nullptr,0,0);
    if(hipGetLastError()!=hipSuccess)std::abort();
    return true;
}

bool split_pass(const void* owner,const uint8_t* base,const unsigned long long* gp,
        const int* gs,const int* gn,const int* dest,const int* tok,int cap,
        const void* x,void* scratch,float* out,void* stream) {
    std::lock_guard<std::mutex> g(split_mutex);
    auto it=split_data.find(owner);
    if(it==split_data.end()||!it->second.scratch||it->second.src!=base)return false;
    Split& z=it->second;
    constexpr bool gsplit=true,dsplit=true;
    if(!gsplit&&!dsplit)return false;
    const unsigned bit=1u<<(cap/8);
    if(!(z.seen&bit)){
        std::fprintf(stderr,"Goldcrest split pass width=%d gate=%d down=%d\n",cap/8,int(gsplit),int(dsplit));
        z.seen|=bit;
    }
    auto s=static_cast<hipStream_t>(stream);
    const auto* X=static_cast<const Q81*>(x);
    auto* hq=reinterpret_cast<Q81*>(static_cast<unsigned char*>(scratch)+3*size_t(cap)*512*4);
    constexpr uintptr_t delta=0;
    halo_gate_group<<<dim3(16,cap),512,0,s>>>(gp,gs,gn,tok,X,hq,matrix_bytes);
    int layer=0;
    unsigned* signal=pulse(&layer);
    halo_dn_split<64,2,64,3,0><<<dim3(256,cap),64,0,s>>>(gp,gs,gn,dest,hq,out,2*matrix_bytes,signal,layer+4,delta);
    return true;
}
} // namespace strata::core::warm
#endif
