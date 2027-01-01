// Joint DFlash2 linear and tree selector for seven drafts, 16 candidates and rank 256.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "../cuda/s26_tsum.cuh"
#include <cstdint>
#include <stdexcept>
namespace strata::kernels {
namespace {
struct Choice { float mass; int j; };
struct Ranked { Choice best[7], linear; };
static_assert(97*sizeof(Ranked) <= 7*64*16*sizeof(float));
__device__ __forceinline__ float q4_at(const unsigned char* cb, int row, int i) {
    auto p = cb + row*144 + 18*(i>>5);
    int q=p[2+(i&15)];
    int z=(i&16) ? q>>4 : q&15;
    __half h;
    __builtin_memcpy(&h,p,2);
    return float(z-8)*__half2float(h);
}
__device__ __forceinline__ float shuf(float x,int lane) {return __shfl(x,lane,32);}
__global__ void __launch_bounds__(256) halo_score_pairs(const float* __restrict__ hp,const float* __restrict__ un,
        const int* __restrict__ ids,const unsigned char* __restrict__ pc,const unsigned char* __restrict__ sc,
        const int* __restrict__ anchor,const float* __restrict__ tail,float* __restrict__ raw,Ranked* __restrict__ out) {
    int b=blockIdx.x, tid=threadIdx.x, lane=tid&31, w=tid>>5;
    int dep=b==0?0:1+((b-1)>>4);
    int prev=b==0?*anchor:ids[b-1];
    const float* u=un+dep*16;
    float h[8];
#pragma unroll
    for(int e=0;e<8;++e)h[e]=q4_at(pc,prev,8*lane+e)*hp[dep*256+8*lane+e];
    __shared__ float linear[16],tree[16];
#pragma unroll
    for(int m=0;m<2;++m){
        int j=m*8+w;
        int key=ids[dep*16+j];
        float a=0;
#pragma unroll
        for(int e=0;e<8;++e)a=fmaf(q4_at(sc,key,8*lane+e),h[e],a);
        a=s26ts::tplain<16>(a);
        if(lane==0){
            tree[j]=fmaf(.75f,a,u[j]);
            raw[b*16+j]=linear[j]=a+u[j];
        }
    }
    __syncthreads();
    if(w!=0)return;
    const int j=lane&15;
    float a=tree[j],v=linear[j],z=u[j];
    float mx=a,vm=v,zm=z;
    int rank=0,rankv=0;
#pragma unroll
    for(int k=0;k<16;k++){
        float b0=shuf(a,k),b1=shuf(v,k);
        rank+=b0>a || (b0==a&&k<j);
        rankv+=b1>v || (b1==v&&k<j);
        mx=fmaxf(mx,b0);
        vm=fmaxf(vm,b1);
        zm=fmaxf(zm,shuf(z,k));
    }
    const float lzt=tail[dep];
    zm=fmaxf(zm,lzt);
    float e=__expf(a-mx),le=__expf(v-vm),ue=__expf(z-zm), sum=0,l=0,t=0;
#pragma unroll
    for(int k=0;k<16;k++){
        sum+=shuf(e,k);l+=shuf(le,k);t+=shuf(ue,k);
    }
    float den=t+__expf(lzt-zm);
    float cover=den>0?t/den:0;
    float prob=e*(sum>0?cover/sum:0);
    if(lane<16){
        if(rank<7)out[b].best[rank]={prob,j};
        if(rankv==0)out[b].linear={1.f/l,j};
    }
}
struct Item { float p; int key; };
__device__ __forceinline__ Item better(Item a,Item b){
    return (b.p>a.p || (b.p==a.p && b.key<a.key))?b:a;
}
__global__ void __launch_bounds__(32) halo_walk(const Ranked* __restrict__ rows,const int* __restrict__ ids,
     const int* __restrict__ anchor,int* __restrict__ out,float* __restrict__ prob){
    const int lane=threadIdx.x;
    if(blockIdx.x==0){
        if(lane==0){
            int b=0;
#pragma unroll
            for(int i=0;i<7;i++){
                Choice e=rows[b].linear;
                b=i*16+1+e.j;
                out[i]=ids[b-1];prob[i]=e.mass;
            }
        }
        return;
    }
    int b=0,depth=0,par=-1,mask=0;
    float p=1;
    int anc=0;
    Item first={-1.f,0},second=first;
    // The ordering key contains depth, rank in the original shortlist, and slot in the frontier.
    // The parent number is in the low bits so equal candidates keep the old swap-with-last rule.
#pragma unroll 1
    for(int u=0;u<8;++u){
        if(lane==u){
            out[32+u]=u==0?*anchor:ids[b-1];
            out[40+u]=par;out[48+u]=depth;out[56+u]=anc;
            ((float*)out)[64+u]=p;
        }
        mask=(u==lane)?(anc|(1<<u)):mask;
        if(u==7)break;
        int start=6*u, last=start+6;
        int offset=lane-(start&31);
        if(offset<0)offset+=32;
        // Wave32, two frontier entries per lane. At most 43 entries are active.
        if(offset<7){
            Choice e=rows[b].best[offset];
            int i=start+offset;
            Item x={p*e.mass,((depth+1)<<14)|(e.j<<10)|(i<<4)|u};
            if(i<32)first=x;else second=x;
        }
        Item best=better(first,second);
#pragma unroll
        for(int o=16;o;o>>=1){
            Item other={__shfl_xor(best.p,o,32),__shfl_xor(best.key,o,32)};
            best=better(best,other);
        }
        int slot=(best.key>>4)&63;
        Item move=last<32?first:second;
        Item moved={shuf(move.p,last&31),__shfl(move.key,last&31,32)};
        moved.key=(moved.key&~(63<<4))|(slot<<4);
        if(lane==slot)first=moved;
        if(lane+32==slot)second=moved;
        if(lane==last)first.p=-1;
        if(lane+32==last)second.p=-1;
        p=best.p;par=best.key&15;
        anc=__shfl(mask,par,32);
        depth=best.key>>14;
        int j=(best.key>>10)&15;
        b=(depth-1)*16+1+j;
    }
}
} // namespace
void halo_joint_pick(const float* hp,const float* un,const int* ids,const void* pc,const void* sc,
                  const int* anchor,int* out,float* prob,const float* tail,void* temp,void* cs){
    auto s=static_cast<hipStream_t>(cs);
    float* raw=static_cast<float*>(temp);
    auto* a=reinterpret_cast<Ranked*>(raw+2048);
    halo_score_pairs<<<97,256,0,s>>>(hp,un,ids,static_cast<const unsigned char*>(pc),static_cast<const unsigned char*>(sc),anchor,tail,raw,a);
    halo_walk<<<2,32,0,s>>>(a,ids,anchor,out,prob);
    auto e=hipGetLastError();
    if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));
}
} // namespace strata::kernels
