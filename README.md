# botest

**Spot AI-written text. Right on your device.**

botest reads any text, gives you an AI likelihood and highlights the passages that read as AI-written. Everything runs on your computer: no account, no upload, no internet needed.

![botest](site/img/app-ai-en.webp)

- **AI likelihood**: one percentage for the whole text, with a verdict that matches it.
- **Highlighted passages**: red for AI-written, orange for AI-polished.
- **100% local**: the model ships inside the app.
- **Nine languages**: English, German, Spanish, French, Italian, Dutch, Polish, Portuguese and Turkish.
- **Built in Rust**: a transformer running on [Candle](https://github.com/huggingface/candle). No Python, no runtime.

**[Website and in-browser demo](https://frane.github.io/botest)** · **[Download](https://github.com/frane/botest/releases/latest)**

## Desktop app

Download it for Mac, Windows or Linux, open it and paste a text.

## Command line

```sh
cargo install --path crates/botest
botest model fetch                # once: 316 MB from Hugging Face, hash-checked

botest report draft.txt           # readable report
botest score draft.txt            # JSON with byte offsets
botest gate --max 0.4 corpus/*.md # exit 1 above the line, for data pipelines
botest serve                      # local HTTP API and page on 127.0.0.1:8177
botest mcp                        # MCP server for agents
```

## How it works

A fine-tuned [mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small) token classifier scores every token, then every passage, then the whole text. The weights are on [Hugging Face](https://huggingface.co/fbandov/botest). The same Rust engine runs the app, the CLI and the WebAssembly demo.

## Build

```sh
cargo build --release
cargo test --workspace
cd app && nsh package --target macos   # the desktop app
```

## License

Apache-2.0
