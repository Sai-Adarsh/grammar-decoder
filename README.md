# Grammar-constrained decoding

## What it is

A Rust sampler that masks tokens with an Earley parser. It can generate compact JSON for a subset of Draft 2020-12 schemas.

## How to run

Run the logit fixture to print a JSON tool call.

```sh
cargo run --locked --release
```

## Reference

- [Decode JSON from a schema](docs/reference.md#decode-with-a-json-schema)
- [Benchmark TinyStories with llama.cpp](docs/reference.md#run-a-real-model-with-llamacpp)
- [Benchmark GPT-2 token masks](docs/reference.md#masking-with-the-gpt-2-vocabulary)
- [Model integration and tests](docs/reference.md#model-integration)
