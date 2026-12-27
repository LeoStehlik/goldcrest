#pragma once
// Offline measurement only. Uses a private scratch directory on an isolated worker.
#include "prefix.hpp"
#include "draft_policy.hpp"
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <optional>

namespace strata::muse::taplab {
namespace fs = std::filesystem;
inline void require(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(text);
}
inline bool first() {
    const char* t = std::getenv("TAP_VISIT");
    require(t && (std::string(t)=="25" || std::string(t)=="41"), "TAP_VISIT must be 25 or 41");
    return std::string(t)=="25";
}
inline std::ofstream output(const fs::path& f) {
    require(!fs::exists(f), "trace already exists");
    std::ofstream o;
    o.exceptions(std::ios::badbit | std::ios::failbit);
    o.open(f,std::ios::binary);
    return o;
}
struct Lab {
    fs::path dir;
    std::string mode;
    unsigned split{}, at{}, replace{}, capture{};
    std::ofstream log;
    void start() {
        const auto* path = std::getenv("TAP_SCRATCH");
        require(path!=nullptr, "TAP_SCRATCH required");
        dir=fs::path(path);
        std::string key;
        std::ifstream in(dir/"control");
        require(bool(in>>key>>mode>>split>>at>>replace>>capture), "bad lab command");
        require(!key.empty() && key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-")==std::string::npos, "bad key");
        dir/=key;
        require(fs::create_directory(dir), "use a fresh directory");
        log=output(dir/"events");
        log<<std::setprecision(9);
    }
    void close() { log.close(); }
    // Read the underlying tiles directly, without using the cache pack/unpack routines.
    // Include only live positions. A draft can have written unused rows beyond this end.
    static void kv(const fs::path& dest, const mg::rocm::KvView& v, unsigned heads, unsigned pos) {
        constexpr unsigned d=mg::rocm::kHeadDim, tile=mg::rocm::kKeyTile;
        const unsigned cap=v.ring_tiles*tile;
        require(!v.packed && v.k && v.v && cap>=2048, "expected a sliding FP16 cache");
        const auto n=std::min(pos,2048u);
        std::vector<std::uint16_t> buf(std::size_t(cap)*heads*d);
        std::vector<std::uint16_t> rows(std::size_t(n)*heads*d);
        for (int value=0;value<=1;++value) {
            check_hip(hipMemcpy(buf.data(),value?v.v:v.k,buf.size()*2,hipMemcpyDeviceToHost));
            for (unsigned r=0;r<n;++r) {
                unsigned i=(pos-n+r)%cap;
                for (unsigned h=0;h<heads;++h) {
                    auto start=std::size_t((i/tile)*heads+h)*tile*d;
                    for (unsigned x=0;x<d;++x) {
                        auto offset=value ? x*tile+i%tile : (i%tile)*d+x;
                        rows[(std::size_t(r)*heads+h)*d+x]=buf[start+offset];
                    }
                }
            }
            output(dest.string()+(value?".v":".k")).write(reinterpret_cast<const char*>(rows.data()),rows.size()*2);
        }
    }
    void snap(const mg::Session& s, const char* label, unsigned pos, std::span<const float> scores) {
        const auto path=dir/label;
        require(fs::create_directory(path),"duplicate sample");
        const auto& a=s.cache->layers.at(25);
        const auto& b=s.cache->layers.at(41);
        require(a.k!=b.k && a.v!=b.v && a.k!=b.v && a.v!=b.k, "aliased visits");
        require(scores.size()==202048 && a.ring_tiles==b.ring_tiles,"unexpected dimensions");
        check_hip(hipDeviceSynchronize());
        output(path/"logits").write(reinterpret_cast<const char*>(scores.data()),scores.size_bytes());
        kv(path/"25",a,2,pos);
        kv(path/"41",b,2,pos);
        kv(path/"draft0",s.cache->draft.at(0),8,pos);
        output(path/"meta")<<pos<<" "<<s.position<<" "<<s.written<<" "<<a.ring_tiles*mg::rocm::kKeyTile<<"\n";
    }
    void saved(const mg::Session& s,const char* label) {
        if (mode=="state") snap(s,label,s.position,s.logits);
    }
    void sample(mg::Engine& e, mg::Session& s, int anchor, const gufo::sampling::SamplerState& sampler, unsigned offset) {
        if (mode!="fixed" || offset%8 || offset+mg::Engine::kMaxDrafts>=at) return;
        const mg::Engine::DraftRequest req{&s,anchor};
        e.Draft(std::span(&req,1));
        const auto lattice=e.Lattice(0);
        constexpr auto k=mg::rocm::kCandidates;
        constexpr auto n=mg::Engine::kMaxDrafts;
        auto sample=mg::WalkLattice({lattice.candidates,n*k},{lattice.scores,n*k*k},n,k,sampler);
        require(sample.tokens.size()==n && sample.confidence.size()==n,"incomplete draft");
        log<<"probe "<<offset<<" "<<s.position;
        for (auto id:sample.tokens) log<<" "<<id;
        for (auto prob:sample.confidence) log<<" "<<prob;
        log<<"\n";
    }
    void change(const mg::Session& s, Ids& batch) {
        if (mode!="force" || s.position!=at) return;
        require(replace>1 && replace+1<batch.size(),"rejection must have neighbours");
        const auto before=batch[replace];
        batch[replace]=before==42 ? 43 : 42;
        log<<"change "<<s.position<<" "<<replace<<" "<<before<<" "<<batch[replace]<<"\n";
    }
    void next(mg::Engine& e, const mg::Session& s, int anchor) {
        if (capture && s.position==capture) {
            log<<"next "<<s.position<<" "<<anchor<<"\n";
            snap(s,"next",s.position+1,e.VerifiedLogits(0));
        }
    }
    void committed(const mg::Session& s, std::size_t kept, std::size_t n, std::size_t accepted,
                   std::optional<std::int32_t> pending, bool done) {
        if (mode=="state" || mode=="fixed" || mode=="off") return;
        log<<"step "<<(s.position-kept)<<" "<<n-1<<" "<<accepted<<" "<<kept<<" "<<s.position
           <<" "<<pending.value_or(-1)<<" "<<done<<" "<<s.written<<"\n";
        if (capture && s.position==capture) snap(s,"committed",s.position,s.logits);
    }
};
inline Lab probe;
} // namespace strata::muse::taplab
