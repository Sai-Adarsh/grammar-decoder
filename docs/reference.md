<a name="grammar-constrained-decoding-reference"></a>

# Grammar decoder reference

This Rust sampler checks candidate token bytes with an incremental Earley parser. It samples only legal tokens at the configured temperature and advances the parser after selection.

Run commands from the repository root.

## Run the fixture

Run the [logit fixture](../README.md#how-to-run).

The fixture assigns the highest logit to an illegal token and splits a `UTF-8` code point and a JSON escape across token boundaries. The grammar comes from [the tool call schema](../examples/tool-call.schema.json). It accepts `search` or `answer` as the action, a query string, and an integer limit from 1 to 10.

### When generation stops

EOS marks the end of a sequence and is legal only when the grammar accepts the output. The token cap counts emitted content tokens. At the cap, a complete value can terminate with a finite EOS score even if another content token scores higher. An incomplete value at the cap or a generation with no viable token returns an error.

## Decode with a JSON Schema

```sh
printf '%s\n' '{"jobs":[{"name":"index","timeout":1.5},{"name":"clean","dryRun":true}],"version":1}' |
  cargo run --locked --release -- --schema examples/batch.schema.json
```

The CLI reads a compact JSON candidate from stdin. A fixture assigns a score to each candidate byte, and the sampler applies the grammar before selecting it. The command prints the completed document after accepting EOS. Rejection reports the byte offset.

### Supported schema constructs

The compiler implements a subset of the [December 2020 JSON Schema draft](https://json-schema.org/draft/2020-12/json-schema-validation).
Both CLI commands that read a schema reject duplicate JSON member names, including in nested schemas and literal values.

- Closed objects with `additionalProperties: false`, declared `properties`, and optional `required`. Fields appear in schema order and can be omitted unless required.
- Arrays with one `items` schema. An array may be empty.
- `string`, `number`, `integer`, `boolean`, and `null`. The integer grammar emits digits with an optional leading minus.
- `enum` or `const` with JSON literals. The only additional constraint allowed here is `type`, which must match every literal. Numeric literals use integer notation within the `i64` or `u64` range. Literal objects use their declared key order.

The optional root `$schema` must name draft `2020-12`. The compiler accepts `title`, `description`, and `$comment` as string annotations. It rejects unsupported constructs such as references, union types, and length or range constraints, and reports the location in the schema. The grammar emits compact JSON. A valid document with a different field order or formatting may fail to parse.

### Input limits

Before expanding rules, the compiler caps schemas at 64 nested JSON value levels, 512 values, and 8 KiB of combined `UTF-8` key and string bytes. These limits include values in `enum` and `const`. The CLI accepts up to 64 KiB of schema input and 16 KiB of candidate input, counting whitespace.

## Share parser states across equivalent bytes

`Vocabulary::new` shares exact prefixes across token bytes. `Vocabulary::for_grammar` can merge additional prefixes when the grammar treats different bytes identically. It partitions the 256 bytes by membership in every terminal byte set and uses the smallest byte in each class as its representative. Two equivalent prefixes have the same length and match the same terminals at each position, so they produce the same Earley chart. Each trie node retains all original token IDs that end there. Sampling and commit still use the original bytes.

`decode` builds a projected trie for each request. Use `decode_with_vocabulary` to reuse a prepared trie across requests. If the byte partition differs or finite logits are sparse, the decoder checks each token separately with its original bytes. EOS is legal only when the current parser state accepts.

Each chart column indexes terminal transitions and items waiting on nonterminals. The parser keeps the storage from up to 64 columns it rolls back.

## Masking with the `GPT-2` vocabulary

Download the [`GPT-2` ByteLevel tokenizer](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json) at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, then run the mask benchmark.

```sh
cargo run --locked --release -- --mask-bench /path/to/tokenizer.json
```

The measured tokenizer had `SHA-256` checksum `8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6`.

### Benchmark method

The benchmark compiles [the tool call schema](../examples/tool-call.schema.json) and tests five prefixes in the same release process. It compares the original reference that checks tokens individually, the exact byte trie, and the projected trie.

- Each path uses its own parser and runs one untimed warmup per state. The 12 timed passes use balanced order.
- Each trial checks the complete masks across all 50,257 token IDs. The CSV reports attempted chart transitions and median elapsed times measured with `Instant`. It retains the microsecond columns for the reference and exact byte trie.
- Mask timings exclude vocabulary builds, prefix setup, and exact equality checks. The projected build timing includes the byte partition.

### Measured `GPT-2` mask timings

The [recorded run](../evidence/gpt2-byte-projection.csv) used rustc 1.87.0 on arm64 macOS 27.2.1. The exact trie uses the traversal from `4f85196`. Across seven independent release processes and all 420 timed trials, the projected trie and exact trie masks both matched the reference that checks tokens individually, bit for bit. The table takes the median of the seven process medians.

| Parser state | Allowed IDs | Exact trie attempts | Projected trie attempts | Exact trie median (ns) | Projected trie median (ns) |
|---|---:|---:|---:|---:|---:|
| Start | 2 | 259 | 53 | 1,708 | 1,021 |
| Action enum | 8 | 354 | 135 | 2,875 | 1,896 |
| Query text | 50,032 | 97,929 | 80,472 | 45,783,354 | 37,949,271 |
| Unicode escape | 1 | 264 | 54 | 1,645 | 896 |
| Complete | 1 | 256 | 50 | 1,208 | 791 |

For query text, the process medians ranged from 43.81 to 49.23 ms for the exact trie and from 35.60 to 39.72 ms for the projected trie. The benchmark built the exact trie first and the projected trie second. They had 98,024 and 80,538 nodes respectively, with median build times of 11.11 and 7.07 ms. The smallest timings are sensitive to timer overhead. These measurements cover mask generation on one host with fixed schema prefixes. The [earlier run](../evidence/gpt2-earley-before-after.csv) measured the chart indexing changes separately.

## Run a real model with llama.cpp

Build with `native-llama` to use a local GGUF model with a decoder and no encoder. The Rust build generates bindings from the native headers. Use matching headers and shared libraries from [llama.cpp b12810](https://github.com/ggml-org/llama.cpp/releases/tag/b12810) (`ca123ba76`). Clang's shared library is required for bindgen.

```sh
export LLAMA_SOURCE_DIR=/path/to/llama.cpp-b12810
export LLAMA_LIB_DIR=/path/to/llama-b12810

# On macOS with Xcode, set this if bindgen cannot find libclang.
export LIBCLANG_PATH="$(dirname "$(xcrun --find clang)")/../lib"

cargo build --locked --release --features native-llama
./target/release/grammar-decoder --llama-bench /path/to/stories15M.gguf \
  examples/scene.schema.json examples/scene-prompts.json 48 4 1 > tinystories.jsonl
```

### Sampling and validation

The runner maps every token ID to continuation bytes using the checkpoint's own tokenizer and copies the entire native FP32 row from `llama_get_logits_ith` before each selection. Each mode uses greedy sampling and a fresh CPU context. They share the prompt, budget, and canonical EOS. Both modes exclude control pieces and other stop IDs from selection. The constrained mode masks bytes before scoring and permits EOS only at a complete grammar state.

Before writing JSONL, the runner checks that every prompt fits in the model context with the requested output budget. It discards one warmup per mode and alternates mode order across prompt pairs. Both modes use the same cap on generated content tokens.

The runner parses the generated bytes with `serde_json` and checks the result against the schema using the `2020-12` draft validator from `jsonschema`. Each sample row records raw output, token IDs, logit row counts and widths, JSON and schema validation results, and the stop reason. The `eos_at_budget` flag marks an EOS decision at the cap. If a constrained sample fails validation or misses EOS, the command writes all rows, including partial output, and exits with an error.

### Timing boundaries

Request time covers tokenization, context setup, prefill, generation, and validation. Time to first token ends when the process selects that token. Model loading and trie preparation have separate timings. Mode comparisons include differences in the number of tokens generated.

### Measured TinyStories run

On an Apple M3 Pro, llama.cpp b12810 ran the F32 TinyStories checkpoint
(24,407,712 parameters) on one CPU thread at nice priority 18. The runner
alternated greedy modes for four pairs per prompt across three prompts.
Every decision received all 32,000 logits.

| Mode | Valid JSON | Passed scene schema | Output tokens | Median request |
|---|---:|---:|---:|---:|
| Unconstrained | 0/12 | 0/12 | 48 | 56.19 ms |
| Constrained by grammar | 12/12 | 12/12 | 37 to 39 | 45.36 ms |

All constrained samples reached EOS. A separate check reparsed their text
and verified unique field names, the exact required keys, and each enum
value. Timings describe the complete requests, whose output lengths
differ between modes.
[Raw responses and timings](../evidence/tinystories-native-json.jsonl) · [Checksums](../evidence/tinystories-native-json.sha256)

### Native regression

The native regressions use the same local GGUF and bindings. They check generated JSON and verify that an oversized prompt leaves stdout empty.

```sh
GRAMMAR_TEST_MODEL=/path/to/stories15M.gguf \
  cargo test --locked --release --features native-llama \
  native_model_ -- --ignored
```

## Model integration

Implement `LogitSource` to score the next token and update model state. Pass a vocabulary indexed by token ID and identify the EOS token. If detokenization depends on context, adapt the conversion from token pieces to bytes before passing them to the parser.

Pass a `serde_json::Value` to `json_schema::compile`, or use `Grammar::new` to supply a CFG directly. Validate any rules specific to your application separately.

## Tests and coverage

```sh
cargo test --locked
```

The tests cover overlapping terminal byte sets, duplicate token IDs, split `UTF-8`, foreign grammar reuse, all 256 distinct byte classes, and the public decoding paths. An offline fixture with 50,257 IDs exercises the benchmark CLI and checks exact agreement across all three paths.

On macOS, use Rust's coverage instrumentation and Xcode's LLVM tools:

```sh
cov_dir=$(mktemp -d)
mkdir "$cov_dir/raw"
CARGO_TARGET_DIR="$cov_dir/build" RUSTFLAGS="-Cinstrument-coverage" \
  LLVM_PROFILE_FILE="$cov_dir/raw/%m-%p.profraw" cargo test --locked
xcrun llvm-profdata merge -sparse "$cov_dir"/raw/*.profraw -o "$cov_dir/merged.profdata"
decoder_tests=$(find "$cov_dir/build/debug/deps" -type f -name 'decoder-*' -perm -111)
cli_tests=$(find "$cov_dir/build/debug/deps" -type f -name 'cli-*' -perm -111)
xcrun llvm-cov report "$cov_dir/build/debug/grammar-decoder" \
  -object "$decoder_tests" -object "$cli_tests" -instr-profile "$cov_dir/merged.profdata" \
  src/lib.rs src/json_schema.rs src/json_schema/syntax.rs src/main.rs src/mask_benchmark.rs
```

Before the optional native benchmark was added, fourteen tests covered 921 of 931 production lines (98.93%) and 678 of 705 regions (96.17%). Stable Rust emitted no branch counters for that build.
