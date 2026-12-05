# Remote Qwen3-8B Inference Server

Standalone OpenAI-compatible FastAPI server for `Qwen/Qwen3-8B` (4-bit NF4 quantized across 2x T4 or single/multi-GPU servers) with `<think>...</think>` stripping, optional Bearer auth, and `asyncio.Lock()` GPU serialization.

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `QWEN_MODEL_ID` | `Qwen/Qwen3-8B` | Hugging Face model ID or local path |
| `QWEN_LOAD_IN_4BIT` | `1` | Load 4-bit NF4 via `bitsandbytes` (`1`/`0`) |
| `QWEN_ENABLE_THINKING` | `1` | Default `enable_thinking` mode (`1`/`0`), overridable per request |
| `QWEN_MAX_NEW_TOKENS` | `1024` | Default `max_tokens` when omitted |
| `INFERENCE_API_KEY` | *(unset)* | Optional Bearer token required on `/v1/*` (`Authorization: Bearer <key>`) |
| `HOST` | `0.0.0.0` | Bind host |
| `PORT` | `8000` | Bind port |

---

## Kaggle 2x T4 Notebook (Copy-Paste)

Enable **GPU T4 x2** and **Internet** in Kaggle Notebook settings, then run in cells:

### 1. Install dependencies & upload/clone `qwen_server.py`

```bash
pip install -q fastapi "uvicorn[standard]" "transformers>=4.51.0" accelerate bitsandbytes sentencepiece safetensors pydantic
```

*(If running from a cloned repo, use `pip install -q -r inference_server/requirements.txt`.)*

### 2. Start the inference server in the background

```bash
export QWEN_MODEL_ID="Qwen/Qwen3-8B"
export QWEN_LOAD_IN_4BIT="1"
export QWEN_ENABLE_THINKING="1"
# Optional: protect public tunnel with an API key
# export INFERENCE_API_KEY="your-strong-secret"

nohup python inference_server/qwen_server.py > qwen_server.log 2>&1 &

# Wait until /health returns {"status":"ok",...} (first download takes a few minutes)
until curl -sf http://127.0.0.1:8000/health; do sleep 5; done
```

### 3A. Expose via Cloudflare Quick Tunnel (`cloudflared`, no account required)

```bash
wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared
chmod +x /usr/local/bin/cloudflared
cloudflared tunnel --url http://127.0.0.1:8000
```

Copy the printed `https://<random>.trycloudflare.com` URL. In **DataPilot OS -> Models -> Cloud / Remote Qwen**, set Base URL to `https://<random>.trycloudflare.com/v1` and Model to `Qwen/Qwen3-8B`.

### 3B. Expose via `ngrok` static domain (optional fixed URL)

```bash
pip install -q pyngrok
ngrok config add-authtoken "<YOUR_NGROK_AUTHTOKEN>"
ngrok http --domain="<your-static-domain>.ngrok-free.app" 8000
```

In **DataPilot OS**, set Base URL to `https://<your-static-domain>.ngrok-free.app/v1`.

---

## Company GPU Server

Install CUDA PyTorch (if not already installed), install `requirements.txt`, and run with a single worker (`--workers 1`) so weights load once into GPU memory:

```bash
pip install -r inference_server/requirements.txt

INFERENCE_API_KEY="replace-with-strong-secret" \
QWEN_MODEL_ID="Qwen/Qwen3-8B" \
QWEN_LOAD_IN_4BIT="1" \
QWEN_ENABLE_THINKING="1" \
HOST="0.0.0.0" \
PORT="8000" \
uvicorn inference_server.qwen_server:app --host 0.0.0.0 --port 8000 --workers 1
```
