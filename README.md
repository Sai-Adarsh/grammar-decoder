# Grammar-constrained decoding

## What it is

A Rust sampler that constrains model output to a grammar, including JSON from supported schemas.

## How to run

The demo prints a JSON tool call.

```sh
cargo run --locked --release
```

## Other things

- [JSON Schema and supported features](docs/reference.md#decode-with-a-json-schema)
- [Run TinyStories with llama.cpp](docs/reference.md#run-a-real-model-with-llamacpp)
- [GPT-2 mask benchmark](docs/reference.md#masking-with-the-gpt-2-vocabulary)
- [Full reference](docs/reference.md)
