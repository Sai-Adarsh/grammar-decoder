<a name="grammar-constrained-decoding"></a>

# Grammar decoder

## What it is

A Rust sampler that masks tokens with an Earley parser. It can generate compact JSON for a subset of schemas from the December 2020 JSON Schema draft.

## How to run

Run the logit fixture to print a JSON tool call.

```sh
cargo run --locked --release
```

## Reference

- [Decode JSON from a schema](docs/reference.md#decode-with-a-json-schema)
- [Benchmark TinyStories with llama.cpp](docs/reference.md#run-a-real-model-with-llamacpp)
- [Benchmark token masks with the `GPT-2` vocabulary](docs/reference.md#masking-with-the-gpt-2-vocabulary)
- [Model integration and tests](docs/reference.md#model-integration)
