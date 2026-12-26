#include "loop.hpp"
#include "hip/device_model.hpp"
#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <json.hpp>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace gufo::models::muse_glimmer::rocm::loop {
namespace {
using File = platform::ReadOnlyMappedFile;
using Shape = std::vector<std::uint64_t>;

File Map(const std::filesystem::path &path) {
    std::string error;
    auto file = File::Open(path, &error);
    if (!file.valid()) throw std::runtime_error(path.string() + " " + error);
    return file;
}

void CheckMetadata(std::filesystem::path path) {
    const auto file = Map(path.replace_extension(".json"));
    if (file.size() > 16384) throw std::runtime_error("oversized loop configuration");
    const std::string_view text(reinterpret_cast<const char *>(file.data()), file.size());
    (void)json::parse(text); // Includes nesting and duplicate key checks.
    const auto expected = nlohmann::json::parse(R"({
        "version":3,"T_max":2,"loop_config":{
            "mode":"gated_workspace","core_start":18,"core_end":34,"coda_lora_layers":0,
            "num_passes":2,"max_passes":2,"max_trained_passes":2,"hidden_size":6656,
            "hc_count":1,"entry_rank":32,"mixer_rank":32,"lora_alpha":32,
            "per_pass_conditioning":true,"delta_rms_match":true,"loop_cd_omega":0,
            "loop_cd_ref":"first","loop_cd_rms_match":true,"loop_cd_rms_mode":"per_stream",
            "s_hat_mode":"rms_match","mixer_source":"core_exit","mixer_layers":[19,23,27,31]
        }})");
    if (nlohmann::json::parse(text) != expected)
        throw std::runtime_error("expected the two-pass Glimmer v3 workspace layout");
}

// Use the same named layout for validating the file and relocating device pointers.
template<class Take>
void Layout(Adapter &a, Take take) {
    const auto gates = [&](std::string base, std::string stem) {
        return Gate{take(base, {H}), take(stem + "_pass", {1, H}), take(stem + "_rem", {1, H})};
    };
    const std::string e = "workspace_entry.";
    a.entry = {take(e + "norm_s.weight", {H}), take(e + "norm_a.weight", {H}),
               take(e + "entry_a", {32, 2 * H}), take(e + "entry_b", {H, 32}),
               gates(e + "g_state_base", e + "g_state"), gates(e + "g_mix_base", e + "g_mix")};
    constexpr const char *names[count] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};
    constexpr std::uint64_t in[count] = {H, H, H, Q, H, H, FF}, out[count] = {Q, KV, KV, H, FF, FF, H};
    for (unsigned i = 0; i < depth; ++i) {
        const auto prefix = "core_steps." + std::to_string(i) + ".";
        if (mixing(i)) {
            const auto m = prefix + "mixer.";
            a.mixers[i] = {take(m + "norm.weight", {H}), nullptr,
                           take(m + "mix_a", {32, H}), take(m + "mix_b", {H, 32}),
                           gates(m + "delta_kappa", m + "dkappa"), gates(m + "gamma", m + "gamma")};
        }
        for (int j = 0; j < count; ++j) {
            const auto p = prefix + "layer." + names[j] + ".";
            a.lora[i][j] = {take(p + "lora_a", {16, in[j]}), take(p + "lora_b", {out[j], 16}),
                            take(p + "pass_delta", {1, 16}), take(p + "rem_delta", {1, 16}),
                            int(in[j]), int(out[j])};
        }
    }
}

std::string Digest(const File &file) {
    std::array<unsigned char, 32> bytes;
    unsigned n = 0;
    if (EVP_Digest(file.data(), file.size(), bytes.data(), &n, EVP_sha256(), nullptr) != 1 || n != 32)
        throw std::runtime_error("could not digest loop checkpoint");
    std::string hex;
    for (auto v : bytes) {
        hex += "0123456789abcdef"[v >> 4];
        hex += "0123456789abcdef"[v & 15];
    }
    return hex;
}
} // namespace

Image Read(const std::filesystem::path &path) {
    if (path.extension() != ".safetensors") throw std::runtime_error("expected a .safetensors sidecar");
    CheckMetadata(path);
    const auto file = Map(path);
    const std::size_t size = elements * sizeof(float);
    if (file.size() <= size || file.size() - size > (1u << 20))
        throw std::runtime_error("invalid two-pass sidecar size");
    const auto header = safetensors::Parse(std::as_bytes(std::span(file.data(), file.size())));
    if (header.payload_offset != file.size() - size || header.tensors.size() != 494)
        throw std::runtime_error("incomplete two-pass sidecar");
    std::map<std::string, const safetensors::Tensor *> by_name;
    for (const auto &t : header.tensors) by_name.emplace(t.name, &t);
    Image result;
    result.data.reserve(elements);
    Adapter layout;
    Layout(layout, [&](const std::string &key, const Shape &dims) -> const float * {
        auto it = by_name.find(key);
        if (it == by_name.end()) throw std::runtime_error("missing tensor " + key);
        const auto &t = *it->second;
        if (t.dtype != safetensors::Dtype::kF32 || t.shape != dims)
            throw std::runtime_error("wrong tensor type or shape for " + key);
        auto offset = result.data.size();
        result.data.resize(offset + (t.end - t.begin) / sizeof(float));
        std::memcpy(result.data.data() + offset, file.data() + header.payload_offset + t.begin, t.end - t.begin);
        by_name.erase(it);
        return nullptr;
    });
    if (!by_name.empty() || result.data.size() != elements ||
        !std::ranges::all_of(result.data, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("unexpected or non-finite two-pass weights");
    result.digest = Digest(file);
    return result;
}

Adapter::~Adapter() { if (storage) (void)hipFree(storage); }

std::shared_ptr<const Adapter> Upload(const Image &image) {
    if (image.data.size() != elements) throw std::runtime_error("incomplete adapter image");
    auto a = std::make_shared<Adapter>();
    constexpr auto bytes = elements * sizeof(float);
    if (hipMalloc(reinterpret_cast<void **>(&a->storage), bytes) != hipSuccess ||
        hipMemcpy(a->storage, image.data.data(), bytes, hipMemcpyHostToDevice) != hipSuccess)
        throw std::runtime_error("failed to upload loop adapter");
    std::size_t offset = 0;
    Layout(*a, [&](const std::string &, const Shape &dims) {
        auto n = dims.front() * (dims.size() > 1 ? dims.back() : 1);
        auto p = a->storage + offset;
        offset += n;
        return p;
    });
    if (offset != elements) throw std::logic_error("loop adapter layout mismatch");
    return a;
}

void Install(DeviceModel &model, const Image &image) {
    auto c = model.config;
    if (model.two_pass || c.num_layers != 52 || model.layers.size() != 52 || c.hidden_size != H ||
        c.QDim() != Q || c.KvDim() != KV || c.ffn_size != FF || c.sliding.size() != 52 ||
        c.rope_theta.size() != 52 || c.rms_eps != 1e-5F || c.post_norm_eps != 1e-8F)
        throw std::runtime_error("wrong base geometry for the two-pass adapter");
    // A KV slot belongs to a visit. Never recycle the first pass when going round again.
    std::vector<DeviceLayer> layers;
    layers.reserve(visits);
    c.num_layers = visits;
    c.sliding.resize(visits);
    c.rope_theta.resize(visits);
    for (unsigned i = 0; i < visits; ++i) {
        const unsigned physical = i < start ? i : i - depth;
        layers.push_back(model.layers.at(physical));
        c.sliding[i] = model.config.sliding[physical];
        c.rope_theta[i] = model.config.rope_theta[physical];
    }
    model.two_pass = Upload(image);
    model.bytes += elements * sizeof(float);
    model.layers = std::move(layers);
    model.config = std::move(c);
}
} // namespace gufo::models::muse_glimmer::rocm::loop
