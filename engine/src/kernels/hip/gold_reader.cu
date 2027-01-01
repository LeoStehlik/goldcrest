// Read ahead from immutable weights during verification. The graph never
// depends on a result from this stream. A late read only misses a cache fill.
#include <hip/hip_runtime.h>
#include "strata/core/weights.hpp"
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>
namespace strata::core::warm {
#define CALL(x) do {auto z=(x);if(z!=hipSuccess){fprintf(stderr,"reader line %d %s\n",__LINE__,hipGetErrorString(z)); std::abort();}}while(0)
struct Span {
    const unsigned* a;
    int count;
    unsigned tag;
};
struct Config {
    int waves,mask,lead,early;
    int a,b,c,d;
};
struct Pilot {
    unsigned signals[5];
    unsigned sink[128];
    unsigned groups[162];
    uint64_t stamps[162];
    unsigned seen[128], lastseen[128], read[128];
    int offsets[162];
    Span work[2048];
};
struct State {
    const void* owner=nullptr;
    Pilot* device=nullptr;
    Config* conf=nullptr;
    Config* address=nullptr;
    hipStream_t stream=nullptr;
};
static thread_local State zstate;
static thread_local int layer=-1;
void slot(int l){layer=l;}
unsigned *pulse(int* base) {
    if(layer<0||!zstate.device)return nullptr;
    *base=4*layer;
    return &zstate.device->signals[0];
}
__global__ void point(Pilot* d,unsigned stage,const int* n){
    if(!threadIdx.x){d->stamps[stage]=wall_clock64();d->groups[stage]=n?*n:0;}
    if(threadIdx.x==0) __hip_atomic_store(&d->signals[0],stage*256u+unsigned(n?*n:0),__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ uint32_t current(Pilot* d) {
    return __builtin_amdgcn_readfirstlane(__hip_atomic_load(&d->signals[0],__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT));
}
__device__ __forceinline__ uint64_t ticks(){return (uint64_t)wall_clock64();}
__global__ __launch_bounds__(512) void advance(Pilot* d,const Config* cfg) {
    const int blocks=cfg->waves,mask=cfg->mask,lead=cfg->lead;
    const int block=blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5),lane=threadIdx.x&31;
    if(block>=blocks)return;
    unsigned sum=0;
    int last=0;
    unsigned timeout=0,seen=0,read=0,stop=0;
    while(last<159){
        auto poll=ticks();
        uint32_t status=current(d);
        int stage=status>>8;
        while(stage<=last || (stage%4==0 && stage<=160 && (status&255u)+unsigned(lead)<64)){
            __builtin_amdgcn_s_sleep(3);
            status=current(d);stage=status>>8;
            if(ticks()-poll>300000){timeout=1;break;}
        }
        if(timeout||stage>160){stop=stage; break;}
        last=stage; ++seen;
        if (lead>100 && stage%4==3) {
            unsigned wait=(lead-100)*100;
            const auto start=ticks();
            while(ticks()-start<wait && (int)(current(d)>>8)==stage)__builtin_amdgcn_s_sleep(3);
        }
        for(int k=d->offsets[stage-1];k<d->offsets[stage];k++){
            if((int)(current(d)>>8)>stage)break;
            Span w=d->work[k];
            if(!(mask&w.tag))continue;
            int len=w.count;
            if ((w.tag&128) && (mask&(1<<27))) len=(len+1)/2;
            if ((w.tag&8) && (mask&(1<<26)) && ((stage>>2)&3)!=3) len=(len*2+2)/3;
            int pos=(block*32+lane);
            bool backward=(mask & (1024<<(stage%4)))!=0;
            const int stride=blocks*32;
            for(int i=pos;i<len;i+=stride*16){
                unsigned acc=0;
#pragma unroll
                for(int u=0;u<16;u++){
                    int j=i+u*stride;
                    if(j<len)acc+=w.a[(backward?len-1-j:j)*16];
                }
                sum+=acc;read+=min(16,(len-1-i)/stride+1);
                if((int)(current(d)>>8)>stage)break;
            }
        }
    }
    if(!lane){d->groups[block]=stop;d->sink[block]=sum;d->lastseen[block]=last+timeout*256;d->seen[block]=seen;d->read[block]=read;}
}
void release_reader(const void* owner) {
    auto& p = zstate;
    if (p.owner != owner) return;
    if (p.stream) {
        (void)hipStreamSynchronize(p.stream);
        (void)hipStreamDestroy(p.stream);
    }
    if (p.conf) (void)hipHostFree(p.conf);
    if (p.device) (void)hipFree(p.device);
    p = State{};
    layer = -1;
}
void setup(const void* owner, const WeightTable& wt) {
    auto& p = zstate;
    if (p.device) return;
    p.owner = owner;
    CALL(hipMalloc((void**)&p.device,sizeof(Pilot)));
    CALL(hipHostMalloc((void**)&p.conf,sizeof(Config),hipHostMallocMapped));
    CALL(hipHostGetDevicePointer((void**)&p.address,p.conf,0));
    CALL(hipStreamCreateWithPriority(&p.stream,hipStreamNonBlocking,-1));
    Pilot plan{};
    int n=0;
    size_t size=0;
    for(int l=0;l<40;l++){
        auto add=[&](int layer,const char* key,unsigned tag,size_t cap=0){
            auto name=std::string("blk.")+std::to_string(layer)+"."+key+".weight";
            auto w=wt.find(name);
            if(!w)return;
            const void* ptr=w->hc_q8?w->hc_q8:w->native_data?w->native_data:w->data;
            size_t b=w->hc_q8?(w->elements/32*34):w->native_data?w->native_bytes:w->bytes;
            if(!ptr ||b==0||b>32u*1024*1024||(uintptr_t(ptr)%4))std::abort();
            if(cap&&b>cap)b=cap;
            if(n>=2048)std::abort();
            plan.work[n++]={(const unsigned*)ptr,int(b/64),tag};
            if(tag<32)size+=b;
        };
        plan.offsets[4*l]=n;
        add(l,"hc_attn_down",1);add(l,"hc_attn_up",1);
        add(l,"attn_k",4);add(l,"attn_v",4);add(l,"indexer.k_proj",4);add(l,"indexer.q_proj",4);
        add(l,"attn_gate",4);add(l,"attn_qkv",2);add(l,"attn_q",2);
        plan.offsets[4*l+1]=n;
        add(l,"ssm_out",8);add(l,"attn_output",8);
        if(l%4==3){
            add(l,"hc_ffn_down",256);add(l,"hc_ffn_up",512);
            add(l,"ffn_gate_inp",1u<<14);add(l,"ffn_gate_shexp",1u<<14);add(l,"ffn_up_shexp",1u<<14);add(l,"ffn_down_shexp",1u<<14);
        }else{
            add(l,"hc_ffn_up",1u<<15);add(l,"hc_ffn_down",1u<<16);
        }
        plan.offsets[4*l+2]=n;
        const unsigned tag=(l%4==3)?(16|(1<<17)):(16|(1<<18));
        add(l,"hc_ffn_up",1u<<19);
        add(l,"hc_ffn_down",1u<<20);
        add(l,"ffn_gate_inp",tag);add(l,"ffn_gate_shexp",tag);add(l,"ffn_up_shexp",tag);add(l,"ffn_down_shexp",tag);
        add(l,"hc_ffn_up",1u<<21);
        plan.offsets[4*l+3]=n;
        if(l+1<40){
            add(l+1,"hc_attn_down",1);
            if((l+1)%4!=3){
                add(l+1,"attn_gate",1u<<22,2u<<20);
                add(l+1,"attn_qkv",1u<<23,2u<<20);
            }else{
                add(l+1,"attn_k",1u<<24);add(l+1,"attn_v",1u<<24);
            }
            add(l+1,"hc_attn_up",128);
            add(l+1,"attn_qkv",32);add(l+1,"attn_q",32);
            add(l+1,"attn_qkv",2,4u<<20);add(l+1,"attn_q",2,4u<<20);
            add(l+1,"attn_gate",4,4u<<20);
            add(l+1,"attn_k",4);add(l+1,"attn_v",4);
            add(l+1,"attn_k",64);add(l+1,"attn_v",64);
            add(l+1,"attn_gate",64);
        }
        plan.offsets[4*l+4]=n;
    }
    fprintf(stderr,"Goldcrest read-ahead, %d spans %.3f MiB\n",n,size/1048576.);
    CALL(hipMemcpy(p.device,&plan,sizeof(plan),hipMemcpyHostToDevice));
    // These are the six-prompt settings. Do not read a configuration file
    // from the working directory. Count trigger distances in output rows.
    const Config config = {48, 1049276, 6, 6, 1536, 64, 1536, 64};
    unsigned limits[4] = {8192u - config.a, 2048u - config.b, 8192u - config.c, 2048u - config.d};
    CALL(hipMemcpy(&p.device->signals[1], limits, sizeof(limits), hipMemcpyHostToDevice));
    *p.conf = config;
}
void mark(void* cs,int stage,const int* groups){
    if(!zstate.device)return;
    point<<<1,32,0,(hipStream_t)cs>>>(zstate.device,stage,groups);
}
void begin(void*) {
    auto& p=zstate;
    if(!p.device || !p.conf->waves)return;
    mark(p.stream,0,nullptr);
    const int per=std::max(1,p.conf->early);
    advance<<<(p.conf->waves+per-1)/per,32*per,0,p.stream>>>(p.device,p.address);
}
void end(void* cs){ slot(-1); mark(cs,161,nullptr); }
void ready(int) {
    auto& p=zstate;if(!p.device)return;
    if(p.conf->waves)CALL(hipStreamSynchronize(p.stream));
}
} // namespace strata::core::warm
