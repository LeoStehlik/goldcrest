# Skeptikal Strata 2026.12.1 · Glimmer 1.5 Two-Pass Loop Adapter Preview

**Current runtime** · [Glimmer 2026.12.2](GLIMMER_ORDER.md) keeps the adapter and changes the default order of attention arithmetic for text. The instructions and measurements below describe the original preview.

[Download both archives](https://github.com/LeoStehlik/skeptikal-strata/releases/tag/v2026.12.1) · [Hugging Face model card](https://huggingface.co/skeptikaltechie/Muse-Glimmer-1.5-30B-INT4-Two-Pass-Loop-Adapter) · [Adapter details](glimmer-t2/ADAPTER.md) · [Share results](https://github.com/LeoStehlik/skeptikal-strata/discussions/categories/show-and-tell) · [Report a bug](https://github.com/LeoStehlik/skeptikal-strata/issues/new)

**An opt-in experiment for Linux on the Radeon 8060S (gfx1151).** A 122.42 MiB adapter lets Muse Glimmer 1.5 revisit 16 layers while reusing Meta’s packed INT4 matrices. The downloadable weights for the target and the optional DFlash-2 assistant stay with their original publisher. This experiment runs text only and adds no chat history service.

The first question was practical. Could we get closer to the accuracy of extended reasoning by spending more time inside each model step? On 72 synthetic questions with fixed tool results, requiring an immediate answer, stock got 60 right and the locally trained adapter got 69. Stock xhigh got 72. Giving the adapter xhigh as well took longer and gave the same 72 correct answers.

| Same 72 questions | Correct | Output tokens | Sum of uncached request times |
| --- | ---: | ---: | ---: |
| R5.3 immediate | 60 | 198 | 165.97 s |
| T2 immediate | 69 | 198 | 241.88 s |
| R5.3 xhigh | 72 | 13,647 | 282.31 s |
| T2 xhigh | 72 | 12,150 | 374.56 s |

All four runs used greedy generation, the official assistant, a loaded worker, one active slot, a 131,072-token context and 2,048-token prefill chunks. Each request started with zero reused prompt tokens. Worker startup is excluded. We force the final-answer header for immediate responses. The three extra prompt IDs account for the difference between the two templates. Selecting `--effort low` still permits reasoning. The normal server starts with xhigh.

The nine immediate gains came from five change-tracking problems, three invoices and one priority decision. All 60 earlier successes survived. The [original test inputs and method](https://github.com/LeoStehlik/skeptikal-strata/tree/f55a28b7fa34eba6270416e3033d5db2b338b1b2/docs/bench-results/2026-12-25-glimmer-r52-gfx1151) cover six problem families. An improvement on this test alone cannot establish better coding, conversational judgement or tool use.

On the first new draw of 72 questions, stock immediate got 67 right and T2 immediate got all 72. Both xhigh runs scored 72. T2 immediate took 241.60 seconds against 285.58 for stock xhigh, winning on 63 questions. Reading the inputs cost T2 an extra 73.47 seconds. It saved 117.45 seconds generating the answers. The 43.98-second net saving compares **two different answer modes**. Stock was faster at the same mode.

On a second new draw we reversed the order and measured only immediate answers. Stock got 64/72 in 165.95 seconds and T2 got 72/72 in 241.53 seconds. Across both new draws, T2 corrected 13 misses and lost none. Each worker generated 395 tokens. Of the extra 151.70 seconds T2 spent, 148.16 went to processing the inputs. A useful place to try T2 is a task that needs the accuracy of a longer answer but has a short, checkable result. These draws share six generators. They do not measure performance on new domains.

The [720 measurements](glimmer-t2/ledger.jsonl) cover the archive and both new draws with the selected adapter and the matching stock worker. Each row has an input hash, output hash, answer, expected answer, timing, counts and exit evidence. The replay program recomputes the comparison from these rows.

We also tested a change to the date in the chat template, a single input ID. With the new date, three stock immediate answers improved and five regressed. T2 immediate repeated all 72 output hashes. For xhigh, the date changed 134 of 144 hashes across the two workers. Their final answers were identical. Holding the date fixed and changing only the output allowance from 4,096 to 2,048 changed no hashes on these 144 runs. This sensitivity check reuses the same questions.

## Run the experiment

Use Linux x86-64, Python 3.12, the C++ runtime, OpenSSL and a compatible gfx1151 build of ROCm. Our test machine has 128 GB of unified memory and ROCm 7.14.1. The runtime includes both workers. The adapter ships separately. Keep Meta’s original weights in their own directory.

Start in a new empty directory. These commands download the two release archives and verification records, verify their checksums and put you inside the unpacked runtime.

```bash
set -e
url='https://github.com/LeoStehlik/skeptikal-strata/releases/download/v2026.12.1'
runtime='skeptikal-strata-2026.12.1-glimmer-1.5-t2-linux-x86_64-gfx1151'
adapter='glimmer-t2-2026.12.1-muse-1.5-int4-adapter'
for asset in SHA256SUMS "$runtime.tar.gz" "$adapter.tar.gz" glimmer-t2-checks.json; do
  curl -fLSs --retry 3 "$url/$asset" -o "$asset"
done
sha256sum --strict --check SHA256SUMS
tar -xzf "$runtime.tar.gz"
tar -xzf "$adapter.tar.gz"
export T2="$PWD/$adapter"
cd "$runtime"
```

If you already have this runtime, you can get just the adapter with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). Run the following in the unpacked runtime directory on a case-sensitive filesystem. Keep both `ADAPTER.json` (training record) and `adapter.json` (loop configuration). The Hub includes the original GitHub adapter directory and checksum manifest.

```bash
hf download skeptikaltechie/Muse-Glimmer-1.5-30B-INT4-Two-Pass-Loop-Adapter \
  --revision v2026.12.1 --include 'adapter/*' --local-dir ./glimmer-t2
export T2="$PWD/glimmer-t2/adapter"
(cd "$T2" && sha256sum --strict --check SHA256SUMS)
```

Set `ROCM_PATH` to your installation root. Set `MODELS` to the directory that holds `INT4` and optionally `INT4-assistant`. The first four checks work without model weights.

```bash
export LD_LIBRARY_PATH="${ROCM_PATH:?Set ROCM_PATH to your ROCm installation}/lib:$ROCM_PATH/lib/rocm_sysdeps/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MODELS="$HOME/models/muse-glimmer-1.5"

# The manifest covers every file in this worker archive.
sha256sum --quiet --check SHA256SUMS
python3 -ISB tools/tiercel/glimmer_loop_check.py --adapter "$T2"
python3 -ISB tools/tiercel/glimmer_t2_report.py
python3 -ISB docs/glimmer-t2/serving-audit.py
# Add --download to the next command to fetch missing model files from Meta's repositories.
python3 -ISB tools/tiercel/glimmer_weights.py "$MODELS" --draft
python3 -ISB tools/tiercel/glimmer_loop_check.py --adapter "$T2" --model "$MODELS/INT4"
```

The weights check reads your local files. The [official Meta repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) and its assistant are pinned in `tools/tiercel/glimmer_weights.json`. Omit `--draft` and the separate assistant argument below if you only have the target. The last inspection command checks the geometry and adapter without loading a GPU model. Look for `passes=2 visits=68` and the expected SHA-256.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt
```

### Try the immediate mode on your own evidence

The standard endpoint uses normal reasoning. For the short-answer experiment, use the separate reader. It accepts one JSON object per line on standard input and writes one result per line to standard output. It runs locally and executes no tools. Supply the relevant records in the question or provide earlier tool results in the message history.

```bash
echo '{"messages":[{"role":"user","content":"Use only these records. Newest revision wins. Rev 9 rack LIME. Rev 7 rack OAK. Return only the current rack in capitals."}]}' |
  .venv/bin/python -IB tools/tiercel/glimmer_t2_answer.py \
    --weights "$MODELS" --adapter "$T2" --mode immediate
```

Check the result status before using an answer. Truncated output has no answer. The expected rack is LIME. Each row keeps the worker’s `finish` and a separate `termination` object with the cause, evidence and counts. Direct runs have a null `api_finish_reason` because no HTTP request was made.

Omit `--adapter` for the one-pass worker. Omit `--mode immediate` for xhigh. The default generation allowances are 48 and 4,096 tokens respectively. Set `--max-tokens` to change the allowance, or `--no-draft` to use only the target. Each line starts from the supplied messages with an empty prompt cache. A single process amortises startup across lines.

For a question with prior tool results, include the original calls, tool definitions and results in the input. The reader uses the server's conversion of OpenAI-style tool history. JSON arguments can arrive as objects or strings. Neither mode executes a tool. An xhigh result that requests a function returns `needs_tool`. The reader is a direct client. Unlike the HTTP endpoint, it allows the worker to spend its entire generation budget reasoning.

### Replay a recorded answer

The following command regenerates all 72 inputs for this seed, checks the labels and prompt hashes and runs one question. It checks generated IDs and termination against the recorded response. The replay uses the original official assistant and the local update 150 sidecar. Omit `--adapter` to replay the stock result. Omit `--case` for a full block. Omitting `--out` together with `--case` checks the inputs without running inference.

```bash
.venv/bin/python -IB tools/tiercel/glimmer_t2_report.py \
  --weights "$MODELS" --adapter "$T2" --seed 2026122701 \
  --mode immediate --case invoice-06 --out replay.jsonl
```

The original records label immediate answers as `direct`. The current date in a new chat may differ from the date fixed in the benchmark. A ledger run reproduces the fixed template.

### Start a separate server

```bash
export STRATA_API_KEY="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/python tools/tiercel/glimmer.py \
  --model "$MODELS/INT4" --draft "$MODELS/INT4-assistant" \
  --exe "$PWD/bin/strata-muse-glimmer-loop" \
  --loop-adapter "$T2/adapter.safetensors" --port 18262
```

This starts a private endpoint on `127.0.0.1:18262` with the model ID `muse-glimmer-1.5-30b-int4-loop2`. Add `--plan` before starting to see the resolved command. To return to stock, stop the test process and launch again without `--exe` and `--loop-adapter`. The normal model ID ends in `-int4`. No routing changes, boot services or downloads occur when verifying a package.

## What the server does with a token limit

The regular endpoint gives Glimmer a chance to finish. With xhigh and no explicit thinking budget, the R5.3 server begins reserving a share of the output at `max_tokens=1024`. At 2,048 output tokens the reasoning target is 1,536. The prompt has its own place in the context. A 2,049-token input and a 2,048-token allowance fit easily in 131,072 tokens.

| Same prompts and output limits | Direct worker | Default HTTP |
| --- | ---: | ---: |
| Stock programming | 11/14 | 14/14 |
| T2 programming | 12/14 | 14/14 |
| Stock harder questions | 7/8 | 8/8 |
| T2 harder questions | 5/8 | 8/8 |

We tested the union of the six prompts that exhausted either worker. Setting `answer_room=false` in the isolated HTTP profile reproduced the direct response text, counts and stopping reason in all 12 comparisons. With the ordinary policy, both workers completed the same six correctly. All 14 HTTP programs in each arm passed the original 281 tests and 896 additional fixtures. These gains belong to the existing server policy. The direct and HTTP scores answer different questions.

The first different token in the response assembled by the server was at position 1,539 on all six programming pairs and 771 on all six harder-question pairs. Positions start at one. Two introductory tokens precede the reasoning counter. At the threshold the server kept the prefix and added six control IDs. The second call had 504 output tokens available in both cases. Even the 0–14 extra IDs on the first worker pipe that the server discarded matched the unrestricted generation. With the reserve disabled, all twelve entire worker output hashes matched the corresponding direct runs.

We kept the same 214-token question and moved the output limit. At 1,023 both workers ran out of tokens. At 1,024 both answered correctly in 522 tokens. At 1,279, 1,280 and 1,281 the first different output ID moved with the limit to position 770, 771 and 772. At 2,047 through 2,049 the workers finished without intervention and matched their unrestricted controls.

With normal caching, six repeated requests and two streaming requests per worker reproduced all 16 complete token sequences and answers. Seven continuations reused a prefix. Nine read their continuation inputs in full. These tests used local loopback HTTP. They do not measure chat clients or concurrent traffic.

The [serving records](glimmer-t2/serving.json) keep timing, hashes, intervention positions and test counts. The [audit](glimmer-t2/serving-audit.py) checks the stored receipts offline. It does not rerun inference or grade code.

### Why did a request stop?

The [termination records](glimmer-t2/termination.jsonl) distinguish the API label, final worker status, evidence for the stop and any earlier answer-room intervention. `output_budget` requires the final worker limit and the overall allowance to be reached, with a matching worker finish. `repetition_guard` requires a correlated server diagnostic. A response carrying only `finish_reason=length` is insufficient to identify either. Original API calls without worker receipts stay `unknown`, even where a later instrumented replay matched them.

One stock request returned `length` after 278 of 2,048 output tokens. The server stopped it at 256 consecutive identical IDs. By the time the worker received STOP it had emitted 288. The repeated prompt itself had 2,048 input tokens. These are separate counts. A hypothesis about why a model starts repeating belongs to the controlled comparison, separate from the recorded reason the server stopped.

We kept the instructions and expected answer (`PINE BIRCH`) fixed. The following table compares the stock worker directly, without the HTTP repetition guard or answer reserve. A repetition also consumed the full output allowance. “Limit” below means that no single ID ran for more than two tokens in a row.

| Filler | 2,047 input IDs | 2,048 | 2,049 |
| --- | --- | --- | --- |
| Repeated `map` | Correct | Repetition | Correct |
| Repeated `hill` | Correct | Correct | Correct |
| Repeated `leaf` | Correct | Repetition | Repetition |
| Varied words | Limit | Limit | Limit |

The 2,048-token `map` case ended with 2,026 copies of one ID. Changing prefill chunks to 1,536 or 1,024 rows, restoring the full prompt or disabling drafting reproduced the complete output hash. Drafting accelerated this failed generation from 15.02 to 187.95 tokens per second. It matched the target on all six paired `map` and varied prompts.

The split can affect other generations. At 2,049 input IDs, changing the chunk to 1,536 changed the output hashes of both `map` and varied padding, at positions 128 and 1,902 respectively. The grades stayed the same. This small experiment cannot determine the mechanism behind repetition or its frequency on user traffic.

Over HTTP we tested `map` and varied padding on both workers at all three input lengths. Eleven of twelve answers were correct. Only stock with 2,048 input IDs and `map` failed. All six varied prompts used the answer reserve. The 767 [termination records](glimmer-t2/termination.jsonl) include 22 API `length` labels, of which 11 are confirmed output-limit stops, two are guard stops on that same repeated input and nine earlier calls lack a worker trace. These counts include controls and reruns.

The [boundary fixtures](glimmer-t2/boundary.json) include twelve synthetic prompts with identical instructions, labels and answer key. The offline checks need only Python. The optional direct replay uses the stock worker, which can run beyond the point where HTTP would stop. The result file contains hashes and counts without the reasoning text.

```bash
python3 -ISB docs/glimmer-t2/serving-audit.py
python3 -ISB tools/tiercel/glimmer_t2_boundary.py
.venv/bin/python -IB tools/tiercel/glimmer_t2_boundary.py \
  --weights "$MODELS" --case boundary-2048 --out repeated.jsonl
.venv/bin/python -IB tools/tiercel/glimmer_t2_boundary.py \
  --weights "$MODELS" --case varied-2048 --chunk 1536 --out varied.jsonl
```

## Can the repeated layers keep their own KV state and use DFlash?

We placed six synthetic station codes at 1%, 20%, 40%, 60%, 80% and 98% of a 100,088-token source-code prompt. After one unrelated turn we requested the same codes in a specified order. For both workers, with drafting on and off, all eight answers matched the same 18 reference IDs. All four cold reads processed 100,088 tokens. All four returns reused every input token.

| DFlash enabled | R5.3 stock | T2 |
| --- | ---: | ---: |
| Cold read, tokens/s | 604.54 | 419.16 |
| Cold request, seconds | 166.54 | 239.93 |
| Request after switching back, seconds | 1.00 | 1.17 |
| Worker state at 131,072 context, MiB | 874 | 1,106 |
| One parked 100K prompt, MiB | 516.23 | 662.41 |

This was one controlled switch per configuration, using existing R5.3 cache behaviour. The [system records](glimmer-t2/systems.json) include an independent drafting comparison on three shorter tasks. In each worker, turning drafting on preserved the entire output sequence and exit on all three. Dividing aggregate generated tokens by aggregate decode time gives the following rates.

| Three short prompts | Matched output IDs | Target alone, tokens/s | With DFlash, tokens/s |
| --- | ---: | ---: | ---: |
| R5.3 stock | 2,476 | 15.12 | 64.40 |
| T2 | 2,427 | 11.31 | 49.89 |

The assistant stayed loaded for both settings. One T2 answer hit its limit of 1,280 tokens in both runs. Matching outputs establish parity for these inputs, including the incomplete answer. These rates exclude prefill and startup.

## How the second pass works

| Physical layers, zero-based | Visits, zero-based | Weights |
| --- | --- | --- |
| 0–17 | 0–17 | Frozen target |
| 18–33 | 18–33 | Frozen target |
| 18–33 again | 34–49 | Same target, plus learned entry, mixers and low-rank updates |
| 34–51 | 50–67 | Frozen target |

Each visit owns its KV state and keeps the original layer’s attention type and rotary settings. The added core has a rank-32 entry, four mixers and rank-16 updates on seven projections per repeated layer. FP32 adapter math runs alongside the native W4A8 base. The global KV cache remains packed into four bits and the sliding cache remains FP16. Each DFlash feature comes from the final visit to the corresponding physical layer. The five assistant taps move from 1, 13, 25, 37, 49 to 1, 13, 41, 53, 65.

We [compared the two visits to layer 25](bench-results/2026-12-27-glimmer-t2-tap25/README.md) at 300 fixed positions. The number of useful draft tokens tied at 285 positions. Visit 25 won eight, visit 41 won seven. We kept visit 41. Both passed a forced rejection in the middle of a draft.

When checking an edited prefix, record how many rows the last prefill batch contained. After restoring 100,088 tokens and adding one, all 17 continuation IDs matched an ordinary cold read. The first fresh scores differed. A new worker with the same one-row tail matched both the scores and the live KV we checked. The [same effect occurs without the adapter](bench-results/2026-12-27-glimmer-t2-tap25/README.md#narrowing-down-the-score-difference).

In our test the runtime reported 916,455,424 bytes of state for stock and 1,159,725,056 for T2 at 131,072 context. This is separate from the adapter and transient working buffers. A second resident process requires its own model allocation. The worker does not accept `--vision` or `--prompt-lookup` with a sidecar.

## Help test the preview

Try a short question you can grade independently. Run exactly the same input with and without `--adapter`. Keep the answer mode, draft setting and output allowance fixed. Report both outcomes, including the cases where the extra pass lost a correct answer.

* [Show and tell](https://github.com/LeoStehlik/skeptikal-strata/discussions/categories/show-and-tell) is for measurements. Include the tag, GPU, ROCm version, model revision, mode, token counts, elapsed time and how you checked the answers.
* [Issues](https://github.com/LeoStehlik/skeptikal-strata/issues/new) is for broken installs, crashes or reproducible wrong results. Include a small synthetic example, the expected answer and the termination cause. Remove API keys, private messages and customer data.
* [Q&A](https://github.com/LeoStehlik/skeptikal-strata/discussions/categories/q-a) is open for setup questions.

## Rebuild from the source checkout

Use two new build directories. The build downloads pinned source archives if missing. The normal build leaves the experiment off. The experimental build adds the HIP implementation and a separate test probe.

```bash
BUILD_DIR="$PWD/out-native" bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
  -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
  -DSTRATA_MUSE_LOOP_EXPERIMENT=OFF -DSTRATA_MUSE_LONG_SEGMENTS=OFF
BUILD_DIR="$PWD/out-loop" bash tools/tiercel/build-glimmer.sh \
  -DSTRATA_MUSE_GFX1151_PREFILL=ON -DSTRATA_MUSE_GFX1151_TAIL=ON \
  -DSTRATA_MUSE_GFX1151_WAVE=ON -DSTRATA_MUSE_GFX1151_STAGE=ON \
  -DSTRATA_MUSE_LOOP_EXPERIMENT=ON -DSTRATA_MUSE_LONG_SEGMENTS=OFF
```

The standalone package verifier recognises the two measured worker hashes. A build from another compiler may have a different hash and needs its own verification. To reproduce the package, use `tools/tiercel/package-glimmer-loop.py --help` from a checkout. Keep the installer, regular R5.3 package and running service separate from the experiment.

This experiment builds on [Niko Veit’s Strata](https://github.com/Niko1221/Strata), [Francesco Moca’s Glimmer extension for Gufo](https://github.com/franzmoca/muse-glimmer-gufo-extension/tree/e88cc56961804482520df82a85ec7bebe83a6dea) and [Jesús Gulfo’s Glimmer trainer in Basalt](https://github.com/maplepaladin73/basalt/tree/37a5470e2072c924c0f6e16343349915bcbd65a9/training/loop_glimmer). The contribution here is the gfx1151 integration, the training experiments against the original packed Meta checkpoint and the measured comparisons.
