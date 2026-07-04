# Running the RAG pipeline against a local `.gguf` LLM

This guide explains how to replace the **remote chat LLM** used by `main.py`
(`call_llm`) with a **local model in `.gguf` format**, served on your own PC.
It also covers the Windows case where the model lives on **`D:`** but you launch
everything from **`C:`**.

---

## 0. Easy-to-go through conda, GPU build 

0.1 Note that torch+cu129 should be installed before llama. Choose the highest cu12x tag shown at https://abetlen.github.io/llama-cpp-python/whl/ (e.g. cu124/cu125). It doesn't need to match 12.9 exactly:

conda activate py312-llm
pip install "llama-cpp-python[server]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu125

0.2 Run:

python -m llama_cpp.server --model "D:/models/your-model.gguf" --n_gpu_layers -1 --n_ctx 8192 --host 127.0.0.1 --port 8080

## 1. What can be replaced — and what stays remote

`main.py` talks to the hackathon API in three places:

| Function | Remote model | Role | Local replacement |
|---|---|---|---|
| `call_llm` | `openrouter/x-ai/grok-3-mini` | Chat / text generation (answers, query splitting, info merging, relevance filter) | ✅ **Easy** — this is what we swap. `llama.cpp` serves a `.gguf` chat model behind an OpenAI-compatible endpoint, so only the client URL changes. |
| `get_embeddings` / `get_embeddings_func` | `text-embedding-3-small` (1536-dim) | Vectorizes chunks/queries for retrieval | ⚠️ Possible, but needs a **separate embedding `.gguf`** and the code assumes **1536 dims** in several places. Left remote by default. See §7. |
| `rerank_docs` | `Qwen/Qwen3-Reranker-4B` (custom `/rerank`) | Re-orders candidate chunks | ⚠️ Possible, but needs a **separate reranker model** and a different endpoint shape. Left remote by default. See §7. |

**The chat LLM is the clean, high-value swap.** Your single `.gguf` chat model
plugs straight into `call_llm`; embeddings and reranking are optional extras
because they require *different* models, not just a different URL.

> **Note:** with the LLM local and embeddings/reranker still remote, you still
> need `EMBEDDER_API_KEY` set. If you want a fully offline run, do §7 as well.

---

## 2. How the swap works (config only, no code edits)

`main.py` already contains everything. In `DEFAULT_CONFIG` (top of `main.py`):

```python
"use_local_llm": False,                          # <- set True to go local
"local_llm_base_url": "http://127.0.0.1:8080/v1",# llama.cpp default port
"local_llm_model": "local-gguf",                 # any label; server serves your .gguf
"local_llm_api_key": "sk-no-key-required",       # ignored by llama.cpp
```

When `use_local_llm` is `True`, `call_llm` builds an OpenAI client pointed at
`local_llm_base_url` instead of the hackathon API. Nothing else in the pipeline
changes — the local server speaks the same `chat/completions` protocol.

You can toggle it **either** by editing the config **or** via environment
variables (handy for a `.env` file, no code change):

```dotenv
USE_LOCAL_LLM=true
LOCAL_LLM_BASE_URL=http://127.0.0.1:8080/v1
LOCAL_LLM_MODEL=local-gguf
```

Env vars win over the config defaults.

---

## 3. Install a server that serves `.gguf` (pick one)

Any OpenAI-compatible `.gguf` server works. Two easy options:

### Option A — `llama.cpp` (`llama-server`) — recommended, scriptable

1. Download a prebuilt release from
   <https://github.com/ggml-org/llama.cpp/releases> (e.g. the
   `llama-*-bin-win-*-x64.zip`), or install via winget:
   ```powershell
   winget install llama.cpp
   ```
   For NVIDIA GPUs pick a **CUDA** build; otherwise a CPU/Vulkan build is fine.
2. Unzip somewhere on `C:` (the tool location and the model location are
   independent — see §5).

### Option B — LM Studio (GUI) — easiest to click through

1. Install from <https://lmstudio.ai>.
2. Load your `.gguf`, open the **Developer / Local Server** tab, **Start Server**.
3. It exposes `http://127.0.0.1:1234/v1`. Set
   `local_llm_base_url` to `http://127.0.0.1:1234/v1` (note the port).

The rest of this guide uses `llama-server`.

---

## 4. Start the server

```powershell
llama-server -m "D:\models\your-model.gguf" --host 127.0.0.1 --port 8080 -c 8192
```

- `-m` — path to your `.gguf` (see §5 for the D-drive detail).
- `--port 8080` — must match the port in `local_llm_base_url`.
- `-c 8192` — context window; raise if your prompts are long, lower if you run out of RAM/VRAM.
- `-ngl 999` — (GPU builds) offload all layers to the GPU for speed. Drop it for CPU-only.

When it prints something like `main: server listening on 127.0.0.1:8080`, test it:

```powershell
curl http://127.0.0.1:8080/v1/models
```

The endpoint that `main.py` calls is `POST /v1/chat/completions`, which
`llama-server` implements — so once `/v1/models` responds, the pipeline will work.

---

## 5. The important part: model on `D:`, environment started from `C:`

**This just works, as long as you pass an absolute path.** The server's
*current working directory* (where you launched it from, e.g. `C:\...`) has
nothing to do with where the model file lives. `llama-server` opens the file
by the path you give `-m`; a full path with a drive letter is unambiguous.

Do this:

```powershell
# You are anywhere on C:, e.g. C:\Users\you\Nornickel_Hack_2026
llama-server -m "D:\models\your-model.gguf" --host 127.0.0.1 --port 8080
```

Rules that avoid every path pitfall:

1. **Always use an absolute path with the drive letter**: `D:\models\model.gguf`.
   Do **not** use a relative path like `..\models\model.gguf` — relative paths
   resolve against `C:` and will fail.
2. **Quote the path** if it contains spaces: `-m "D:\My Models\model.gguf"`.
3. Do **not** try `cd D:` first. In `cmd.exe`, plain `cd D:` does *not* switch
   drives, and you don't need to switch anyway — the absolute path is enough.
   (If you ever *do* want to be on `D:`, use `cd /d D:\models` in cmd, or just
   `Set-Location D:\models` in PowerShell.)
4. Forward slashes also work on Windows if you prefer:
   `-m "D:/models/your-model.gguf"`.

**`main.py` never touches the model path** — Python only talks to the server
over `http://127.0.0.1:8080`. So the C:/D: split only matters for the
`llama-server` command above, not for the pipeline. Once the server is up, the
drive the model sits on is invisible to `main.py`.

Optional convenience — keep the path in an env var so you don't retype it:

```powershell
$env:LLM_GGUF = "D:\models\your-model.gguf"
llama-server -m $env:LLM_GGUF --host 127.0.0.1 --port 8080
```

---

## 6. Run the pipeline against the local model

1. Start `llama-server` (§4/§5) and leave it running in its own terminal.
2. Enable local mode — either edit `DEFAULT_CONFIG` (`"use_local_llm": True`)
   **or** put the env vars from §2 in your `.env`.
3. Run the pipeline from your `C:` checkout as usual:
   ```powershell
   python main.py
   ```
4. Confirm the banner shows the local route:
   ```
   - LLM Model: local-gguf (LOCAL @ http://127.0.0.1:8080/v1)
   ```

If you kept embeddings/reranker remote, `EMBEDDER_API_KEY` must still be set in
`.env`.

---

## 7. (Optional) Also run embeddings / reranker locally — fully offline

Only needed if you want **zero** remote calls. Both require *extra* models.

### Embeddings
`llama.cpp` can serve an embedding model. Start a **second** server with an
embedding `.gguf` and the `--embedding` flag:

```powershell
llama-server -m "D:\models\your-embedding-model.gguf" --embedding --host 127.0.0.1 --port 8081
```

Then point `get_embeddings`/`get_embeddings_func` at `http://127.0.0.1:8081/v1`.
**Caveat:** `main.py` hardcodes the **1536**-dimension in a few spots
(zero-vector fallbacks and the `len(emb) == 1536` validation in
`multi_retrieval_with_rrf`). If your embedding model outputs a different size
(e.g. 768 or 1024), update those constants to match, and **delete the cached
`final_embeddings_cache.pkl`** so it rebuilds — mixing dimensions corrupts
cosine similarity.

### Reranker
`rerank_docs` calls a custom `POST /rerank` endpoint with a `results` payload.
`llama.cpp` can serve a reranking model (`--reranking`), but the response shape
differs, so `rerank_docs` would need small edits. A lower-effort alternative:
set `"reranker_top_k"` handling to just pass the retrieved chunks through
(the code already falls back to `candidate_chunks[:top_k]` when reranking
returns nothing), effectively skipping the reranker.

---

## 8. Troubleshooting

| Symptom | Fix |
|---|---|
| `Connection refused` on `127.0.0.1:8080` | Server not running, or port mismatch between `--port` and `local_llm_base_url`. |
| Banner still shows the remote model | `use_local_llm` is `False` and `USE_LOCAL_LLM` env not set/true. |
| `failed to load model` / file not found | Wrong `-m` path. Re-check the **absolute** `D:\...` path and quoting (§5). |
| Answers cut off | Raise `-c` (context) on the server and/or `llm_max_tokens` in config. |
| Very slow on CPU | Use a smaller/quantized `.gguf` (e.g. `Q4_K_M`), or a GPU build with `-ngl 999`. |
| `openai.APIError` about the key | Any non-empty string works locally; `local_llm_api_key` already defaults to `sk-no-key-required`. |
