// Included from Gufo's attention.hip.cpp in gfx1151 staged builds.
// Keep the original 16-key softmax and WMMA update sequence for every query.
// The old decode path splits K into independent segments and then reduces
// rounded partials. That can change even the winning token. This path splits
// work across tiles and *output dimensions*, never the accumulator's lifetime.
//
// No extra persistent allocation. Each dispatch uses only a.partials and
// a.out, on the same stream as the calls on either side. The whole-row
// reference remains available for tiny reads and short workspaces.
namespace {
static_assert(kHeadDim == 128 && kShare == 16 && kKeyTile == 16);
static_assert(kLanes == 32 && kWaves == 8 && kSlices == 8);

constexpr unsigned kScoreWords = kKeyTile * kShare;
constexpr unsigned kSteps = 8;

struct OrderedStrip {
  // For packed KV, V is expanded once for all query rows, transposed into
  // [kv][dimension slice][tile][16 dimensions][16 values]. FP16 window
  // attention reads V straight from the ring.
  std::uint16_t* values;
  float* scores;  // [row, kv][tile][256], then weights and softmax coefficients
  float* tops;    // [row, kv, head][1 + tiles], including the previous maximum
  float* carry;   // maxima followed by one denominator per output slice and head
  unsigned tiles, rows, offset, origin;
};

// One block unpacks a single tile. Each wave computes 16 heads for a query
// row using the same dot product as AttendTile. Before the max scan, an
// unavailable key must have zero probability, even in a partially written tile.
template <bool packed>
__global__ void __launch_bounds__(kThreads) OrderedScores(AttentionArgs a, OrderedStrip x) {
  __shared__ std::uint16_t ks[kKeyTile][kKStride];
  __shared__ std::uint16_t vs[kHeadDim][kVStride];
  const unsigned kv = blockIdx.x / x.tiles, t = blockIdx.x % x.tiles;
  const unsigned id = threadIdx.x, lane = id % kLanes;
  const unsigned sub = lane % kShare, half = lane / kShare;
  const unsigned tile = x.origin + x.offset + t;
  TileLoader<packed> loader(a.cache, a.kv_heads, kv, id);
  loader.Fetch(tile);
  loader.Commit(ks, vs);
  __syncthreads();
  if constexpr (packed) {
    const unsigned dim = id / 2;
    auto* out = x.values + ((kv * kSlices + dim / 16) * x.tiles + t) * 256 + lane * 8;
    __builtin_memcpy(out, &vs[dim][id % 2 * 8], 16);
  }
  for (unsigned r = id / kLanes; r < x.rows; r += kWaves) {
    const unsigned group = r * a.kv_heads + kv;
    const auto* q = a.q + (group * kShare + sub) * kHeadDim;
    v8f s{};
#pragma unroll
    for (unsigned d = 0; d < kSlices; ++d)
      s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(Load(ks[sub] + d * 16), Load(q + d * 16),
                                                     s);
    const unsigned to = a.first_position + r + 1;
    const unsigned from = packed ? 0 : FirstKey(a, to - 1);
    float top = -INFINITY;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned key = tile * kKeyTile + 2 * i + half;
      if (key >= to || key < from) s[i] = -INFINITY;
      top = fmaxf(top, s[i]);
    }
    top = fmaxf(top, __int_as_float(AcrossHead<true>(__float_as_int(top))));
    __builtin_memcpy(x.scores + ((group * x.tiles + t) * kLanes + lane) * 8, &s, sizeof(s));
    if (!half) x.tops[(group * kShare + sub) * (x.tiles + 1) + t + 1] = top;
  }
}

// Only maxima are associative here. The inclusive scan makes both ends
// of every online-softmax update available to the following kernel.
__global__ void __launch_bounds__(kThreads) OrderedMaxima(OrderedStrip x) {
  __shared__ float maxima[kWaves];
  const unsigned tid = threadIdx.x, wave = tid / kLanes, lane = tid % kLanes;
  auto* p = x.tops + blockIdx.x * (x.tiles + 1) + 1;
  auto* carry = x.carry + blockIdx.x;
  float previous = x.offset ? *carry : -INFINITY;
  if (!tid) p[-1] = previous;
  for (unsigned base = 0; base < x.tiles; base += kThreads) {
    const unsigned i = base + tid;
    float v = i < x.tiles ? p[i] : -INFINITY;
#pragma unroll
    for (unsigned j = 1; j < kLanes; j *= 2) {
      const float other = __shfl_up(v, j, kLanes);
      if (lane >= j) v = fmaxf(v, other);
    }
    if (lane == kLanes - 1) maxima[wave] = v;
    __syncthreads();
    float left = previous;
#pragma unroll
    for (unsigned w = 0; w < kWaves; ++w) {
      const float head = maxima[w];
      if (w < wave) left = fmaxf(left, head);
      previous = fmaxf(previous, head);
    }
    __syncthreads();
    if (i < x.tiles) p[i] = fmaxf(v, left);
    if (i + 1 == x.tiles) *carry = fmaxf(v, left);
  }
}

// Convert the score tile to the exact FP16 WMMA operand. The denominator
// uses the *unrounded* probabilities with the same two half-wave sums as
// AttendTile. Tiles strictly outside a row's window are skipped downstream.
__global__ void __launch_bounds__(kThreads)
    OrderedWeights(OrderedStrip x, unsigned kv_heads) {
  const unsigned tile = blockIdx.x * kWaves + threadIdx.x / kLanes;
  if (tile >= x.rows * kv_heads * x.tiles) return;
  const unsigned lane = threadIdx.x % kLanes, sub = lane % kShare;
  const unsigned t = tile % x.tiles, group = tile / x.tiles;
  const float* p = x.tops + (group * kShare + sub) * (x.tiles + 1) + t + 1;
  const float top = *p == -INFINITY ? 0.0F : *p;
  float* buffer = x.scores + tile * kScoreWords;
  v8f s;
  __builtin_memcpy(&s, buffer + lane * 8, sizeof(s));
  float sum = 0;
  _Float16 mine[8];
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const float u = __builtin_amdgcn_exp2f(s[j] - top);
    sum += u;
    mine[j] = static_cast<_Float16>(u);
  }
  sum += __int_as_float(AcrossHead<true>(__float_as_int(sum)));
  v8u words;
#pragma unroll
  for (unsigned n = 0; n < 4; ++n) {
    std::uint32_t own;
    __builtin_memcpy(&own, mine + 2 * n, 4);
    const auto other = static_cast<std::uint32_t>(AcrossHead<true>(static_cast<int>(own)));
    words[n * 2] = __builtin_amdgcn_perm(other, own, 0x05040100U);
    words[n * 2 + 1] = __builtin_amdgcn_perm(other, own, 0x07060302U);
  }
  // One wave owns the entire tile. Finish the cross-lane reads before
  // reusing its storage for 128 words of weights and 32 of coefficients.
  __builtin_amdgcn_wave_barrier();
  if (lane < kShare) {
    __builtin_memcpy(buffer + sub * 8, &words, sizeof(words));
    buffer[128 + sub * 2] = __builtin_amdgcn_exp2f(p[-1] - top);
    buffer[129 + sub * 2] = sum;
  }
}

// One wave owns one 16-dimensional slice of all heads in a group. Keep
// every multiply and WMMA in key order. Load several independent operands
// before touching the accumulator to hide memory latency on a single row.
template <bool packed>
__global__ void __launch_bounds__(kLanes) OrderedOutput(AttentionArgs a, OrderedStrip x) {
  const unsigned lane = threadIdx.x, sub = lane % kShare, half = lane / kShare;
  const unsigned slice = blockIdx.x % kSlices, group = blockIdx.x / kSlices;
  const unsigned kv = group % a.kv_heads;
  const unsigned pos = a.first_position + group / a.kv_heads;
  const unsigned offset = x.offset + x.origin;
  if (offset > pos / kKeyTile) return;
  const unsigned end = min(pos / kKeyTile + 1 - offset, x.tiles);
  const unsigned from = packed ? 0 : FirstKey(a, pos);
  unsigned t = max(offset, from / kKeyTile) - offset;
  const std::uint16_t* v = nullptr;
  if constexpr (packed) v = x.values + (kv * kSlices + slice) * x.tiles * 256 + sub * 16;
  const float* b = x.scores + group * x.tiles * kScoreWords;
  const unsigned base = (group * kShare + sub) * kHeadDim + slice * 16 + half;
  float* denominator = x.carry + (x.rows * a.kv_heads + blockIdx.x) * kShare + sub;
  v8f output{};
  float sum = 0;
  if (x.offset && from / kKeyTile < offset) {
    sum = *denominator;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) output[j] = a.out[base + 2 * j];
  }

  // The head and tail tiles can contain future or stale values. Explicitly
  // mask V too. Multiplication by a zero weight alone cannot remove a NaN.
  const auto step = [&](unsigned i) {
    v16h values, weights;
    if constexpr (packed) {
      values = Load(v + i * 256);
    } else {
      const auto ring = (offset + i) % a.cache.ring_tiles * a.kv_heads + kv;
      values = Load(a.cache.v + ring * kTileValues + slice * 256 + sub * 16);
    }
    const float* tile = b + i * kScoreWords;
    __builtin_memcpy(&weights, tile + sub * 8, sizeof(weights));
    const unsigned start = (offset + i) * kKeyTile;
    if (start < from || start + kKeyTile > pos + 1) {
      v8u keep;
#pragma unroll
      for (unsigned n = 0; n < 8; ++n) {
        const unsigned k = start + 2 * n;
        keep[n] = (k >= from && k <= pos ? 0xFFFFU : 0U) |
                  (k + 1 >= from && k + 1 <= pos ? 0xFFFF0000U : 0U);
      }
      values = __builtin_bit_cast(v16h, __builtin_bit_cast(v8u, values) & keep);
    }
    const float decay = tile[128 + sub * 2];
    output *= decay;
    sum = fmaf(sum, decay, tile[129 + sub * 2]);
    output = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(values, weights, output);
  };
  if (t < end && (offset + t) * kKeyTile < from) step(t++);
  while (t + kSteps <= end && (offset + t + kSteps) * kKeyTile <= pos + 1) {
    const unsigned head = packed ? 0 : (offset + t) % a.cache.ring_tiles;
    if (!packed && head + kSteps > a.cache.ring_tiles) {
      step(t++);
      continue;
    }
    v16h values[kSteps], weights[kSteps];
    float decay[kSteps], subtotal[kSteps];
#pragma unroll
    for (unsigned j = 0; j < kSteps; ++j) {
      if constexpr (packed) {
        values[j] = Load(v + (t + j) * 256);
      } else {
        const unsigned ring = (head + j) * a.kv_heads + kv;
        values[j] = Load(a.cache.v + ring * kTileValues + slice * 256 + sub * 16);
      }
      const float* tile = b + (t + j) * kScoreWords;
      __builtin_memcpy(&weights[j], tile + sub * 8, sizeof(weights[j]));
      decay[j] = tile[128 + sub * 2];
      subtotal[j] = tile[129 + sub * 2];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (unsigned j = 0; j < kSteps; ++j) {
      output *= decay[j];
      sum = fmaf(sum, decay[j], subtotal[j]);
      output = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(values[j], weights[j], output);
    }
    t += kSteps;
  }
  while (t < end) step(t++);
  // Carry *unnormalized* values between strips without rounding to FP16.
  // Each half wave writes disjoint dimensions. Only one writes the sum.
  if (pos / kKeyTile >= offset + x.tiles) {
    if (!half) *denominator = sum;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) a.out[base + 2 * j] = output[j];
    return;
  }
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    const unsigned at = base + 2 * j;
    a.out[at] = output[j] / sum * Sigmoid(a.gate[at]);
  }
}

bool TryOrderedAttention(const AttentionArgs& a, hipStream_t stream) {
  // The score pass covers eight queries per block iteration. Three iterations
  // still beat a serial scan on medium reads. Above that the additional
  // workspace traffic outweighs the saved scan time. Prefer the regular
  // prefill kernel on early medium reads where the whole scan is cheap.
  if (!a.rows || a.rows > 3 * kWaves || !a.partials || a.first_position < 128 ||
      (a.rows > kMaxGemvRows && a.first_position < 1024) ||
      a.kv_heads != 2 || !a.cache.ring_tiles ||
      (a.cache.packed ? a.window != 0 : a.window != 2048))
    return false;

  // Units below are 32-bit words. Reserve the accumulators, plus the extra
  // leading maximum per head, *before* selecting how many tiles fit. The
  // final strip is allowed to be shorter than a full workgroup.
  const unsigned heads = a.rows * a.kv_heads * kShare;
  const unsigned carry = heads * (kSlices + 1);
  const unsigned fixed = carry + heads;
  const unsigned value_words = a.cache.packed ? kTileValues / 2 : 0;
  const unsigned per_tile = a.kv_heads * (value_words + a.rows * (kScoreWords + kShare));
  if (a.partial_floats <= fixed) return false;
  // Bound score traffic at 12 MiB across the two KV heads per strip,
  // and cap the key-tile scan independently for very small row counts.
  constexpr unsigned score_budget = 12 * 1024 * 1024;
  const unsigned row_tiles = score_budget / (2 * kScoreWords * sizeof(float));
  const unsigned limit = std::min(768u, row_tiles / a.rows);
  const unsigned capacity =
      std::min<std::size_t>(limit, (a.partial_floats - fixed) / per_tile);
  if (capacity < kSteps) return false;
  const unsigned step = capacity / kSteps * kSteps;
  const unsigned origin = a.window && a.first_position + 1 > a.window
                              ? (a.first_position + 1 - a.window) / kKeyTile
                              : 0;
  const unsigned tiles = (a.first_position + a.rows + kKeyTile - 1) / kKeyTile - origin;
  // An odd number of rows puts tile traffic 128 bytes out of alignment
  // on gfx1151. Use only spare words after sizing the full strip. This
  // preserves both the exact-fit case and the one-word-short fallback.
  auto* buf = a.partials + carry;
  constexpr std::uintptr_t alignment = 256;
  const auto addr = reinterpret_cast<std::uintptr_t>(buf);
  const auto pad = ((alignment - addr % alignment) % alignment) / sizeof(float);
  if (pad <= a.partial_floats - fixed - step * per_tile) buf += pad;
  for (unsigned at = 0; at < tiles; at += step) {
    const unsigned count = std::min(tiles - at, step);
    const unsigned blocks = count * a.kv_heads;
    auto* scores = buf + blocks * value_words;
    OrderedStrip x{reinterpret_cast<std::uint16_t*>(buf),
                   scores,
                   scores + blocks * a.rows * kScoreWords,
                   a.partials,
                   count,
                   a.rows,
                   at,
                   origin};
    if (a.cache.packed)
      OrderedScores<true><<<blocks, kThreads, 0, stream>>>(a, x);
    else
      OrderedScores<false><<<blocks, kThreads, 0, stream>>>(a, x);
    CheckLaunch("OrderedScores");
    OrderedMaxima<<<heads, kThreads, 0, stream>>>(x);
    CheckLaunch("OrderedMaxima");
    OrderedWeights<<<(blocks * a.rows + kWaves - 1) / kWaves, kThreads, 0, stream>>>(
        x, a.kv_heads);
    CheckLaunch("OrderedWeights");
    const unsigned waves = a.rows * a.kv_heads * kSlices;
    if (a.cache.packed)
      OrderedOutput<true><<<waves, kLanes, 0, stream>>>(a, x);
    else
      OrderedOutput<false><<<waves, kLanes, 0, stream>>>(a, x);
    CheckLaunch("OrderedOutput");
  }
  return true;
}
}  // namespace
