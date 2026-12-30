<p align="center"><img src="src/crab.svg" width="120" alt="The Crabbo crab"></p>
<h1 align="center">Crabbo</h1>
<p align="center">Run AI models on your own PC, and give all your apps one address for them. Written in Rust.</p>

![A chat in the Crabbo app](docs/pictures/chat.png)

Crabbo installs models from Hugging Face and runs them on your graphics card with an engine of its own. Apps made for Ollama or OpenAI can use it, and it can pass requests on to Ollama, LM Studio or a cloud provider.

## What it does

- **Runs models itself:** Qwen, Gemma, Llama, Mistral, GLM-4, LFM, Phi-4 mini and gpt-oss, as GGUF files. It uses Vulkan, so no CUDA install is needed. Models too big for the card can keep a part in normal RAM.
- **Works with your apps:** it speaks both the OpenAI and the Ollama API at one local address.
- **Quick questions from anywhere:** Ctrl + Shift + Space opens a small box over any app. You can add a picture of your screen, or talk.
- **Answers from your own files:** add a folder with PDFs, documents or notes. Answers name the file and page.
- **Pictures and sound,** with models that can take them, such as Gemma 4 E4B.
- **MCP servers in one place:** the tools of all your MCP servers, offered as one server.
- **Private:** only programs on your PC can connect. With a local model nothing you ask leaves it, and the request log never holds prompts or replies.

| Ask about your screen | Ask about your files |
| --- | --- |
| ![The small box explains an error message on the screen](docs/pictures/quick.png) | ![Answers with the file and page they come from](docs/pictures/files.png) |
| **Find a model that fits** | **Dashboard in the browser** |
| ![Suggested models with their sizes](docs/pictures/models.png) | ![The dashboard](docs/pictures/dashboard.png) |

## Start

You need Windows 10 or 11, and a graphics card with a current driver.

1. Download `crabbo-windows.zip` from this page's **Releases**, and unpack it where you want to keep it.
2. Double-click `start.bat`. The app opens, and a crab appears next to the clock.
3. Choose a model on the **Models** page, press **Install**, and start a chat.

Windows may warn about an unknown app, because the programs aren't signed. If you would rather build them yourself, see below.

In other apps, use one of these addresses:

| For | Address |
| --- | --- |
| Apps made for OpenAI | `http://127.0.0.1:8787/v1` |
| Apps made for Ollama | `http://127.0.0.1:8787` |
| MCP | `http://127.0.0.1:8787/mcp` |

It works in a terminal too:

```powershell
.\crabbo.exe pull Qwen/Qwen3-4B-GGUF:Q4_K_M
.\crabbo.exe run Qwen/Qwen3-4B-GGUF
```

The [guide](docs/guide.md) has the rest: every command, which models work, cloud providers, MCP servers and settings.

## Build it

Install [Rust](https://rustup.rs) with the C++ build tools it asks for, then run `build.bat`. Run the tests with `cargo test --release`.

## Good to know

- It has only been tested on Windows 10 with an NVIDIA GTX 1070. Other cards with Vulkan should work. Reports are welcome.
- The app, the crab and the shortcut are for Windows.
- Models have their own licenses. Read them on their Hugging Face pages.
- Crabbo is not connected to Ollama, OpenAI, LM Studio or Hugging Face.

## License

Copyright 2026 Just-g323. Crabbo is under the [Apache License 2.0](LICENSE). If you share it or something made from it, keep the license and the [NOTICE](NOTICE) that names its creator.
