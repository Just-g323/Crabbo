# Crabbo guide

One local address for your AI models and MCP servers, with its own engine that installs models from Hugging Face and runs them on the graphics card.

- **Models:** `http://127.0.0.1:8787/v1` works with any app that speaks the OpenAI API and passes each request to Ollama, LM Studio or a cloud provider.
- **Ollama apps:** `http://127.0.0.1:8787` also speaks Ollama's own language, so apps made for Ollama can use the gateway instead.
- **MCP:** `http://127.0.0.1:8787/mcp` offers the tools of all your MCP servers as one server.
- **App:** a window for chats, models and settings, written in Rust like the rest. A shortcut opens a small box for a quick question over any other app, also about what is on your screen. You can talk instead of typing, and ask about your own files.
- **Dashboard:** `http://127.0.0.1:8787/` shows what is online and the latest requests, finds models on Hugging Face that fit your graphics card, and lets you chat. Chats are saved on your PC.

## Start it

Double-click `start.bat`. The app opens, and a crab appears next to the clock (perhaps behind the ^ there), in colour while Crabbo is on and grey while it's off. Click it to turn Crabbo on or off, open the app or the dashboard, or have it start with Windows. Later, `crabbo-app.exe` alone opens the app, and turns Crabbo on if needed. Closing the app leaves Crabbo on for other apps.

Ctrl + Shift + Space asks a quick question from anywhere, while the crab is there. Enter asks, Esc closes. Quick questions are not saved, unless you choose "Go on in Crabbo". Change or turn off the shortcut in the app's settings.

- **Model:** choose it in the box. The box remembers it, apart from the model of your chats.
- **Add my screen** takes one picture of the screen you are using, without the box, and shows it before you ask. Nothing is taken unless you press it. It isn't saved, unless you choose "Go on in Crabbo". It goes to the model you chose, so it only leaves this PC with a model in the cloud.
- **Talk**, also in chats, records from your microphone, up to two minutes. It uses the one Windows has chosen for calls, or the one you choose in the app's Settings, under Talk. Press it again to ask.

Pictures and sound need a model that can take them. The box says so, and offers one that can.

In a terminal, `crabbo on` and `crabbo off` do the same. The dashboard has a "Turn off" button too. Turning it off ends a reply that is being written and frees the graphics card. `crabbo` alone runs it in that window until Ctrl+C, which also shows why it can't start.

Nothing has to be installed, except a current driver for the graphics card. The folder can be on an external drive and used on another PC. Turn Crabbo off before unplugging the drive.

After changing the code, close the app, choose "Turn off and close this crab" and run `build.bat`. That needs [Rust](https://rustup.rs) and the C++ build tools of Visual Studio, which its installer offers.

## Use it

In an app that has an "OpenAI base URL" setting, enter `http://127.0.0.1:8787/v1`. If it insists on an API key, type anything.

Name a model as `provider/model`, such as `ollama/qwen3.5:9b`, or use a short name from `gateway.toml`, such as `fast`. A short name can list several models: the next one is tried when a provider is offline, busy or failing.

To add the gateway to Claude Code:

```powershell
claude mcp add --transport http gateway http://127.0.0.1:8787/mcp
```

Tools are named `server__tool`, such as `demo__add`.

## Ask about your own files

Add a folder on the app's Files page, then turn on "My files" below a chat or in the quick box. The answer names the files and pages it comes from. Click one to open it.

- **Works:** PDF, Word (.docx), PowerPoint (.pptx), OpenDocument text, EPUB, web pages, notes and other plain text, such as code. The Files page lists files it can't use, such as scans that are only pictures of pages.
- It searches by words, and by meaning if an embedding model is installed, such as `ggml-org/embeddinggemma-300M-GGUF:Q8_0`. The first reading takes about a minute for 1 MB of text on a GTX 1070. After that only changed files are read.
- Crabbo never changes your files. The text it read is kept in `files/`. With a model in the cloud, the passages that fit your question are sent there.
- It finds passages, it doesn't read everything for each question. Ask about something that is written there, rather than for a summary of a whole folder.

## Use it in place of Ollama

In an app made for Ollama, change the Ollama address to `http://127.0.0.1:8787`. Models keep the names they have in Ollama, such as `qwen3.5:4b`. Short names and other providers' models work too.

Some apps only look at Ollama's usual address. For those, close Ollama and change the gateway's address on the dashboard to `127.0.0.1:11434`. Models that Ollama had already downloaded keep working, because the gateway reads them itself.

- **Works:** chatting, pictures, thinking, tool calls, embeddings, answers in JSON or by a JSON schema, listing, showing, making and copying models, filling in the middle of a text (`suffix`, for autocomplete in code editors, with Qwen models), `keep_alive`, `num_ctx` and the usual options. Ollama's own `ollama run` works as well, with `OLLAMA_HOST` set to the gateway's address.
- **Doesn't:** custom templates, adapters, making a model from uploaded files (`/api/blobs`), `push` and the old `context` numbers.
- `pull` installs from Hugging Face, not from Ollama's library. Use names such as `Qwen/Qwen3-4B-GGUF:Q4_K_M`.
- Ollama's own models can't be deleted from here.
- An app that runs as a web page must be listed in `allowed_origins`. Programs in Docker can use `http://host.docker.internal:8787`.

## Run models without Ollama

Find and install a model in the app or on the dashboard, which suggest a few that suit your graphics card, or in a terminal in this folder:

```powershell
.\crabbo.exe pull Qwen/Qwen3-4B-GGUF:Q4_K_M
```

```powershell
.\crabbo.exe run Qwen/Qwen3-4B-GGUF
```

Models from Ollama's folder go by the names they have there, such as `run qwen3.5:4b`. The commands work like Ollama's:

| Command | Job |
| --- | --- |
| `run <model>` | Chat. `/memory` shows how full it is, `/forget` drops the oldest messages, `/clear` starts over, `/set` changes instructions and settings, `/save` keeps them as a model of your own, `/bye` leaves. `/?` shows all of it |
| `run <model> "question"` | One answer, also about text from a pipe: `type notes.txt \| .\crabbo.exe run qwen3.5:4b "Sum this up"` |
| `create <name> -f <file>` | Make a model of your own from a Modelfile |
| `cp <model> <new>` | The same model under another name |
| `show <model>` | What a model is and can do. `--modelfile` shows how it is made |
| `list` | Installed models |
| `ps` | The loaded model |
| `stop` | Unload it, to free the graphics card |
| `pull <model>`, `rm <model>` | Install or delete one |

`run` also takes `--verbose` (shows speeds), `--think=false`, `--format json` and `--keepalive 10m`. To ask about a picture or a sound, write its path in the question, or drop the file on the window.

They use the gateway if it is running, so the model stays loaded there after a chat. Otherwise they do the work themselves, and the model goes when the command ends.

In apps, use the name `local/Qwen/Qwen3-4B-GGUF:Q4_K_M`.

- **Works:** Llama 2 and 3, Mistral, Mixtral (not tested with a real one yet), Qwen 2.5, Qwen 3 (with its mixture-of-experts versions, such as 30B-A3B), Qwen 3-VL, Qwen 3.5, Gemma 2, Gemma 3, Gemma 4 (with its mixture-of-experts version, 26B-A4B), LFM 2.5, LFM3, Phi-4 mini, GLM-4 9B (0414) and gpt-oss, as GGUF files (also split over several) in Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, F16 or MXFP4.
- **Your own models:** give a model instructions, settings and a name, on the Models page, on the dashboard or with a Modelfile. It uses the same file as the model it is made from, so it takes no more room. That model can't be deleted before the ones made from it. A Modelfile may hold `FROM`, `SYSTEM`, `PARAMETER` and `MESSAGE`. Crabbo says which lines it had to leave out.
- **Not tested yet:** the mixture-of-experts version of Qwen 3.5 (35B-A3B). The code for it is there, but no such model has been run.
- **Doesn't yet:** speaking (LFM3 Omni only writes), or other model families, such as Qwen 4.
- **LFM models** have their own license. Read it on their Hugging Face page before using them for a business.
- **Model files you already have**, such as those of LM Studio, work without copying them. Add their folder on the Models page or the dashboard, or drop it on the app. They are called `mine/...`, and Crabbo never changes or deletes them. The setting is `folders` under `[engine]`.
- **Sound** works with Gemma 4 E4B and 12B, and LFM3 Omni. Choose "Add picture or sound" in the app or on the dashboard, or drop a file on it: WAV, MP3, M4A, FLAC, OGG, Opus, WebM or AIFF, up to 30 MB. Ask for a transcript, or ask about what is said. Apps send sound as `input_audio`, or in Ollama's place for pictures. On a GTX 1070, 100 seconds of speech take E4B about 20 seconds to hear, and LFM3 Omni about 4. Once a sound was sent, the model takes up to 0.6 GB more normal RAM.
- **Pictures** work with Qwen 3-VL, Qwen 3.5, Gemma 3 (from 4B on), Gemma 4 and LFM3 Omni. In the app and on the dashboard, choose "Add picture or sound", paste one, or drop it on the window. Other apps must send the picture itself, not a web link. Installing such a model also downloads the part that looks at pictures (its `mmproj` file). Gemma models shrink large photos to stay fast. If they miss small text, set "Photo detail" to High on the dashboard.
- **Embeddings**, for searching documents by meaning, work with Nomic Embed, EmbeddingGemma, Qwen 3 Embedding, BGE-M3, mxbai-embed-large and all-minilm.
- Mixture-of-experts models use only a small part of themselves for each word, so they stay usable when most of the model is in normal RAM.
- Tool calls work with Qwen, Gemma 4, LFM, gpt-oss and Mistral models, Phi-4 mini, and with Llama from 3.1 on. Phi-4 mini sometimes tries to use a tool when none is needed. Gemma thinks first only when asked to (`"think": true`). gpt-oss always thinks: `"think"` can be `"low"`, `"medium"` or `"high"`, and `false` means low.
- Conversations get as much room as fits on the card, up to 32,768 tokens. Change it on the dashboard or with `context`. Nothing is ever cut silently: the dashboard and the terminal warn from 80% on, and a conversation that is too long is refused with a message. You can then have the model forget the oldest messages.
- A model that is too big for the graphics card keeps the rest of its layers in normal RAM, where the processor runs them. That is slower: the more in RAM, the slower. Switch off "Offloading" on the dashboard, or set `offload = false` under `[engine]`, to refuse such models instead.
- An app may ask for a longer context than is set (`num_ctx`). The model then loads again with that much room, and part of it may move to RAM.
- The first load after starting the PC waits for the disk. After that, Windows still has the file in memory and loading takes seconds.
- It needs a graphics card with Vulkan, which covers current NVIDIA, AMD and Intel cards. No CUDA install is needed. So far it has only been tested on a GTX 1070. With several cards, set `card` under `[engine]`.
- With more graphics memory you can run bigger models and raise `context`.
- Models are saved in the folder set by `models_dir`.
- Models that Ollama already downloaded work too, without a second copy. Set `ollama_dir` to Ollama's models folder and use them as `local/ollama/name:tag`. The gateway only reads that folder. Only models the engine supports are listed.
- Up to four chats with the same model run at once, by turns, so a short question doesn't wait for a long answer. Change that with `at_once` under `[engine]`. A request for another model waits until those are done.

## Change it

The dashboard changes the address, the context, offloading and photo detail, at once and for good. The app changes the address too. Everything is in `gateway.toml`, which has examples for cloud providers and MCP servers. Restart the gateway after editing it. Keep API keys in environment variables, never in the file.

## Safety

- Only programs on this PC can connect, also after changing the address: one that other devices can reach is refused until `api_key_env` is set. Web pages can't, unless they are listed in `allowed_origins`.
- The request log in `logs/` holds names, times and token counts. It never holds prompts, replies or tool arguments.
- Chats on the dashboard are saved as plain files in `chats/`. Delete them on the dashboard, or set `chats_dir = ""` to save none. Chats in other apps are never saved here.
- Any program on this PC that can reach the gateway can use every tool you add. Use `allow_tools` to offer only some of a server's tools, or `api_key_env` to require a key.

## Limits

- MCP: tools only, not resources or prompts. Web servers need a token in `headers`, because there is no browser sign-in. The old HTTP+SSE transport isn't supported.
- Token counts for streamed replies appear only when the app asks for them (`stream_options.include_usage`).

## Code

| File | Job |
| --- | --- |
| `src/main.rs` | Start-up, web routes |
| `src/crab.svg`, `src/crab.ico` | The logo, and the program's icon made from it (added by `build.rs`) |
| `src/config.rs` | Reads and checks `gateway.toml` |
| `src/models.rs` | Picks a provider, falls back, streams replies |
| `src/switch.rs` | The crab next to the clock (`crabbo-switch.exe`) |
| `src/app/` | The app (`crabbo-app.exe`), drawn with egui. Its tests run the real window without showing it |
| `src/engine/folders.rs`, `src/help.rs` | Model files in other folders; what to do when something goes wrong |
| `src/place.rs`, `src/keys.rs` | What the crab and the app share: where the gateway is, and the shortcut |
| `src/cli.rs` | The commands for a terminal |
| `src/chats.rs` | Saved chats of the dashboard |
| `src/files.rs`, `src/read.rs` | Searching the user's own files; getting text out of documents |
| `src/ollama_api.rs` | Ollama's own API, translated |
| `src/mcp/client.rs` | Connects to MCP servers (stdio and HTTP) |
| `src/mcp/server.rs` | The combined MCP server |
| `src/engine/` | The model engine: downloads (`hub`), file format (`gguf`), `tokenizer`, shaders (`gpu`), the network (`model`), layers on the processor (`cpu`), pictures (`vision`), sound (`hearing`), several chats by turns (`seats`), embeddings (`embed`), prompts (`chat`), JSON answers (`grammar`), models of your own (`custom`) |
| `src/guard.rs` | Origin, host and key checks |
| `src/logs.rs` | Request log |

Run the tests with `cargo test --release`.
