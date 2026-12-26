// GPU-only checks on fixed public or synthetic inputs. Never part of the serving binary.
#include "loop.hpp"
#include "hip/executor.hpp"
#include <openssl/sha.h>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <span>
#include <sstream>
#include <vector>

using namespace gufo::models::muse_glimmer;
namespace lp = rocm::loop;
namespace {
void require(bool ok, const std::string &reason) {
    if (!ok) throw std::runtime_error(reason);
}

void check(hipError_t code) { require(code == hipSuccess, hipGetErrorString(code)); }

struct Device {
    float *p = nullptr;
    explicit Device(std::size_t n) { check(hipMalloc(reinterpret_cast<void **>(&p), n * sizeof(float))); }
    ~Device() { (void)hipFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};

void operations(const char *adapter, const char *input, const char *output) {
    std::ifstream in(input, std::ios::binary);
    std::ofstream out(output, std::ios::binary);
    auto a = lp::Upload(lp::Read(adapter));
    auto read = [&](float *p, std::size_t n) {
        std::vector<float> x(n);
        require(bool(in.read(reinterpret_cast<char *>(x.data()), n * sizeof(float))), "short numeric fixture");
        check(hipMemcpy(p, x.data(), n * sizeof(float), hipMemcpyHostToDevice));
    };
    auto write = [&](const float *p, std::size_t n) {
        std::vector<float> x(n);
        check(hipMemcpy(x.data(), p, n * sizeof(float), hipMemcpyDeviceToHost));
        require(std::ranges::all_of(x, [](float f) {return std::isfinite(f);}), "non-finite output");
        require(bool(out.write(reinterpret_cast<const char *>(x.data()), n * sizeof(float))), "cannot save result");
    };
    for (unsigned rows : {1u, 3u, 33u}) {
        Device mem(rows * lp::scratch_width), x(rows * lp::FF), y(rows * lp::FF), norm(lp::H);
        lp::Work work(mem.p, rows);
        const auto n = rows * lp::H;
        read(work.saved, n); read(work.prev, n); read(norm.p, lp::H);
        lp::Normalize(work.saved, norm.p, 1e-5F, x.p, rows, nullptr);
        write(x.p, n);
        lp::Enter(a->entry, work, x.p, rows, nullptr);
        write(x.p, n);
        for (auto &t : a->mixers) {
            if (!t.a) continue;
            read(x.p, n);
            lp::Enter(t, work, x.p, rows, nullptr);
            write(x.p, n);
        }
        read(x.p, rows * lp::FF); read(y.p, rows * lp::FF);
        lp::SwiGLU(x.p, y.p, work.input, rows, nullptr);
        write(work.input, rows * lp::FF);
        for (const auto &layer : a->lora) {
            for (const auto &lora : layer) {
                read(x.p, rows * lora.input);
                check(hipMemset(y.p, 0, rows * lora.output * sizeof(float)));
                lp::Project(lora, x.p, y.p, work.rank, rows, nullptr);
                write(y.p, rows * lora.output);
            }
        }
    }
    require(in.peek() == EOF, "unread test inputs");
}

std::string hash(const std::vector<float> &v) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    require(SHA256(reinterpret_cast<const unsigned char *>(v.data()), v.size() * sizeof(float), bytes),
            "hash failed");
    std::ostringstream s;
    for (auto c : bytes) s << std::hex << std::setw(2) << std::setfill('0') << unsigned(c);
    return s.str();
}

// One line per example: target count, then the whole sequence of token IDs.
// The last input token predicts the last label. Never present that label as an input.
void losses(rocm::Executor &engine, rocm::KvCache &cache, const char *input,
            const char *margin_path) {
    std::ifstream file(input);
    std::ofstream margins;
    if (margin_path) {
        margins.open(margin_path);
        require(bool(margins), "cannot open margin file");
        margins << std::setprecision(17);
    }
    std::string line;
    std::vector<float> logits;
    unsigned index = 0;
    constexpr unsigned vocabulary = 202048;
    while (std::getline(file, line)) {
        std::istringstream row(line);
        unsigned count;
        require(bool(row >> count) && count > 0 && count <= 256, "invalid target count");
        std::vector<std::int32_t> ids;
        for (int id; row >> id;) {
            require(id >= 0 && id < int(vocabulary) && ids.size() < 4096, "invalid input IDs");
            ids.push_back(id);
        }
        require(row.eof() && count < ids.size(), "invalid example");
        const auto tokens = std::span(ids).first(ids.size() - 1);
        const unsigned split = tokens.size() > 2048 ? unsigned(tokens.size() - 2048) : 0;
        check(hipMemset(cache.allocation, 0, cache.bytes));
        if (split) engine.Forward(cache, tokens.first(split), 0, 1);
        engine.Forward(cache, tokens.subspan(split), split, count);
        engine.ReadLogits(&logits);
        require(logits.size() == count * vocabulary, "logits shape mismatch");
        unsigned hits = 0;
        double nll = 0.0;
        for (unsigned i = 0; i < count; ++i) {
            const auto target = ids[ids.size() - count + i];
            const auto *v = logits.data() + i * vocabulary;
            const auto *best = std::max_element(v, v + vocabulary);
            hits += (best - v == target);
            if (margin_path) {
                // Keep the worker's scaled, capped logits. Compare in FP64. A tie
                // chooses the lowest token ID on both sides of the comparison.
                const auto runner = best == v ? v + 1 : v;
                auto *second = runner;
                for (auto *it = v; it != v + vocabulary; ++it) {
                    if (it != best && *it > *second) second = it;
                }
                const auto *other = best == v + target ? second : best;
                require(std::isfinite(v[target]) && std::isfinite(*best) &&
                        std::isfinite(*second), "non-finite scores");
                margins << index << ' ' << i << ' ' << target << ' ' << (best - v)
                        << ' ' << (other - v) << ' ' << v[target] << ' ' << *other
                        << ' ' << double(v[target]) - double(*other)
                        << ' ' << double(*best) - double(*second) << ' ' << (second - v)
                        << ' ' << *best << ' ' << *second << '\n';
            }
            double sum = 0.0;
            for (unsigned j = 0; j < vocabulary; ++j) sum += std::exp(double(v[j]) - *best);
            nll += std::log(sum) + double(*best) - v[target];
        }
        require(std::isfinite(nll) && nll >= 0.0, "invalid loss");
        std::cout << index++ << ' ' << ids.size() << ' ' << count << ' ' << hits << ' '
                  << std::setprecision(16) << nll << ' ' << hash(logits) << '\n' << std::flush;
    }
    require(index > 0 && file.eof(), "no examples or input error");
    if (margin_path) {
        margins.close();
        require(bool(margins), "margin write failed");
    }
}

void scores(const char *base, const char *adapter, const char *input, bool loss,
            const char *margin_path = nullptr) {
    std::string error;
    auto model = ModelWeights::Open(base, &error);
    require(model != nullptr, error);
    auto gpu = rocm::DeviceModel::Upload(*model, &error);
    require(gpu != nullptr, error);
    model.reset();
    const bool loop = std::string_view(adapter) != "-";
    if (loop) lp::Install(*gpu, lp::Read(adapter));
    rocm::Executor engine(*gpu, 2048, 256, 4096);
    auto cache = engine.CreateCache(4096, &error);
    require(bool(cache), error);
    std::set<void *> keys;
    for (auto &v : cache->layers) {
        require(v.k && v.v && keys.insert(v.k).second && keys.insert(v.v).second, "reused KV addresses");
        if (v.packed) require(v.k_meta && v.v_meta && keys.insert(v.k_meta).second &&
                              keys.insert(v.v_meta).second, "reused metadata");
    }
    require(cache->layers.size() == (loop ? 68u : 52u), "wrong KV layer count");
    if (loss) return losses(engine, *cache, input, margin_path);
    std::ifstream file(input);
    std::vector<int32_t> ids;
    for (int id; file >> id;) {
        require(id >= 0 && id < 202048 && ids.size() < 2048, "invalid IDs");
        ids.push_back(id);
    }
    require(ids.size() == 2048 && file.eof(), "need 2048 input IDs");
    std::vector<float> logits;
    auto emit = [&](unsigned count, unsigned pos) {
        engine.ReadLogits(&logits);
        require(logits.size() == count * 202048u, "logits shape mismatch");
        require(std::ranges::all_of(logits, [](float f) { return std::isfinite(f); }), "non-finite logit");
        std::cout << pos << ' ' << count << ' ' << hash(logits);
        for (unsigned i = 0; i < count; ++i) {
            const auto row = logits.begin() + i * 202048u;
            std::cout << ' ' << std::distance(row, std::max_element(row, row + 202048u));
        }
        std::cout << '\n' << std::flush;
    };
    std::cout << "KV " << cache->layers.size() << ' ' << cache->bytes << ' ' << keys.size() << '\n';
    for (unsigned rows : {1u, 3u, 16u, 17u, 32u, 33u, 256u, 2048u}) {
        check(hipMemset(cache->allocation, 0, cache->bytes));
        auto n = std::min(rows, 256u);
        engine.Forward(*cache, std::span(ids).first(rows), 0, n);
        emit(n, rows);
    }
    for (unsigned pos = 2048; pos < 2056; ++pos) {
        engine.Forward(*cache, std::span(ids).subspan(pos - 2048, 1), pos, 1);
        emit(1, pos + 1);
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 6 && std::string_view(argv[1]) == "margins") {
            scores(argv[2], argv[3], argv[4], true, argv[5]);
            return 0;
        }
        require(argc == 5, "usage: ops ADAPTER INPUT OUTPUT, scores|loss MODEL ADAPTER|- INPUT, or margins MODEL ADAPTER|- INPUT OUTPUT");
        if (std::string_view(argv[1]) == "ops") operations(argv[2], argv[3], argv[4]);
        else if (std::string_view(argv[1]) == "scores") scores(argv[2], argv[3], argv[4], false);
        else if (std::string_view(argv[1]) == "loss") scores(argv[2], argv[3], argv[4], true);
        else throw std::runtime_error("unknown probe");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
