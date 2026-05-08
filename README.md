# MiniMax Vision + Hermes Agent Integration Guide

> Source: Based on Hermes Agent source code analysis (v0.10.0)
> References: https://hermes.xaapi.ai/、https://hermes-agent.nousresearch.com/docs/

---

## Background

MiniMax's Vision Language Model (VLM) uses an API endpoint that is incompatible with the standard OpenAI Chat Completions format:

| Endpoint | Protocol | Image Support |
|----------|----------|---------------|
| `https://api.minimaxi.com/anthropic/v1/messages` | Anthropic Messages format | ❌ Image blocks are ignored |
| `https://api.minimaxi.com/v1/coding_plan/vlm` | MiniMax proprietary format (`prompt` + `image_url`) | ✅ Supported |

Hermes's built-in `minimax-cn` provider points to the `/anthropic` endpoint, which cannot process images directly. A protocol translation layer is required.

---

## Complete Setup Steps

### Step 1: Prepare MiniMax API Key

```bash
mkdir -p ~/.mmx
cat > ~/.mmx/config.json << 'EOF'
{
  "api_key": "YOUR_MINIMAX_API_KEY",
  "group_id": ""
}
EOF
chmod 600 ~/.mmx/config.json
```

**Note**: The `MINIMAX_CN_API_KEY` environment variable cannot be used with the `/v1/coding_plan/vlm` endpoint. The API key must be read from `config.json`.

---

### Step 2: Deploy Vision Wrapper Service

Create `/home/appuser/mmx-vision-server.py`:

```python
#!/usr/bin/env python3
"""
MiniMax Vision API wrapper server.
Receives OpenAI-format requests from Hermes auxiliary vision,
forwards them to MiniMax /v1/coding_plan/vlm endpoint.
"""

import json, os, base64, requests
from flask import Flask, request, jsonify

app = Flask(__name__)

CONFIG_PATH = os.path.expanduser("~/.mmx/config.json")
MIME_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}

def get_api_key():
    with open(CONFIG_PATH) as f:
        return json.load(f).get("api_key")

def download_image_as_base64(url: str) -> str:
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    ct = resp.headers.get("Content-Type", "image/jpeg").split(";")[0]
    ext = f".{ct.split('/')[-1]}"
    mime = MIME_TYPES.get(ext, ct)
    return f"data:{mime};base64,{base64.b64encode(resp.content).decode()}"

def extract_image_url(content):
    if isinstance(content, list):
        for item in content:
            if item.get("type") == "image_url":
                return item["image_url"].get("url")
    elif isinstance(content, str):
        return content
    return None

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    body = request.get_json()
    model = body.get("model", "MiniMax-M2.7")
    messages = body.get("messages", [])

    prompt = "Describe the image."
    image_url = None

    for msg in messages:
        content = msg.get("content", [])
        url = extract_image_url(content)
        if url:
            image_url = url
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "text":
                    prompt = item.get("text", prompt)
        elif isinstance(content, str) and not image_url:
            prompt = content

    if not image_url:
        return jsonify({"error": "No image_url provided"}), 400

    # Download remote URL as base64
    if image_url.startswith("http"):
        image_url = download_image_as_base64(image_url)

    api_key = get_api_key()
    payload = {"model": model, "prompt": prompt, "image_url": image_url}

    resp = requests.post(
        f"https://api.minimaxi.com/v1/coding_plan/vlm",
        json=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "mmx-cli/1.0.12",
        },
        timeout=60,
    )
    result = resp.json()

    if result.get("base_resp", {}).get("status_code") != 0:
        return jsonify({"error": result.get("base_resp", {}).get("status_msg", "VLM error")}), 500

    return jsonify({
        "id": result.get("id", "vision"),
        "object": "chat.completion",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": result.get("content", "")},
            "finish_reason": "stop",
        }],
        "model": model,
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)
```

Run the service in the background:

```bash
# Install dependencies (if not already installed)
pip install flask requests -t ~/.local/lib/python3.11/site-packages 2>/dev/null || \
pip install flask requests

# Start the service
nohup python3 /home/appuser/mmx-vision-server.py > /tmp/mmx-vision.log 2>&1 &

# Verify
curl http://127.0.0.1:8080/health
# Expected: {"status": "ok"}
```

---

### Step 3: Configure Hermes config.yaml

Edit `~/.hermes/config.yaml`:

```yaml
model:
  default: MiniMax-M2.7
  provider: minimax-cn
  base_url: https://api.minimaxi.com/anthropic

# MiniMax Vision Wrapper — custom provider definition
custom_providers:
  - name: mmx-vision
    base_url: http://127.0.0.1:8080/v1
    api_key: dummy
    models:
      mmx-vqa:
        supports_vision: true
        context_length: 128000

# auxiliary routing configuration
auxiliary:
  vision:
    provider: mmx-vision   # Use custom vision provider
    model: mmx-vqa          # Model name (must match custom_providers definition)
    timeout: 120
    download_timeout: 30

# Other auxiliaries remain auto
  web_extract:    { provider: auto }
  compression:    { provider: auto }
  session_search: { provider: auto }
```

---

### Step 4: Confirm image_input_mode

If `image_input_mode: text` is configured, images go through the `vision_analyze` tool (converted to text description first). To send images directly to the vision model, remove this line or set it to empty.

```yaml
agent:
  image_input_mode: text   # Optional: text (via tool) / remove or empty (native)
```

---

### Step 5: Restart Hermes

```bash
# If Hermes runs in gateway mode, restart it
hermes restart   # or the corresponding restart command

# If running in CLI mode, just restart the hermes process
```

---

### Step 6: Test

```bash
# Test wrapper locally
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mmx-vqa",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://httpbin.org/image/jpeg"}},
        {"type": "text", "text": "Describe this image"}
      ]
    }]
  }'
```

Send an image in Hermes and verify it gets recognized correctly.

---

## Architecture

```
User sends image
    │
    ▼
Hermes Agent
    │
    ▼
vision_analyze tool
(when image_input_mode: text)
    │
    ▼
auxiliary.vision.provider: mmx-vision
auxiliary.vision.base_url: http://127.0.0.1:8080/v1
    │
    ▼
┌─────────────────────────────────┐
│  mmx-vision-server.py (Flask)  │
│                                 │
│  Receives OpenAI /v1/chat/completions│
│  Extracts messages[].content[]  │
│    • image_url → base64        │
│    • text → prompt              │
│                                 │
│  Forwards to MiniMax VLM        │
│  POST /v1/coding_plan/vlm       │
│  Body: {model, prompt, image_url}│
└─────────────────────────────────┘
    │
    ▼
MiniMax API
https://api.minimaxi.com/v1/coding_plan/vlm
    │
    ▼
Returns image description → Hermes → User
```

---

## Why the Built-in minimax-cn Provider Doesn't Work

Source: Hermes Agent source code `agent/auxiliary_client.py`

```python
_ANTHROPIC_COMPAT_PROVIDERS = frozenset({"minimax", "minimax-cn"})
```

The built-in provider points to `https://api.minimaxi.com/anthropic`, which:
- Accepts Anthropic Messages format ✅
- But `image` blocks are ignored (input_tokens only 47, proving the image was not sent)

MiniMax's vision can only be used via the `/v1/coding_plan/vlm` endpoint — these are two completely different APIs.

---

## Related Source Files

| File | Purpose |
|------|---------|
| `agent/auxiliary_client.py` | Auxiliary routing logic, `_ANTHROPIC_COMPAT_PROVIDERS`, `resolve_vision_provider_client` |
| `agent/auxiliary_client.py:2510` | `_API_KEY_PROVIDER_AUX_MODELS["minimax-cn"] = "MiniMax-M2.7"` |
| `tools/vision_tools.py` | `vision_analyze` tool implementation, image download → base64 → messages |
| `hermes_cli/models.py:673` | `CANONICAL_PROVIDERS` list, `minimax-cn` registered here |
| `cli-config.yaml.example` | Complete configuration example |

---

## Notes

1. **API Key Location**: The wrapper reads from `~/.mmx/config.json`, not from the `MINIMAX_CN_API_KEY` environment variable
2. **Wrapper Must Run Independently**: Hermes calls the wrapper via HTTP, so the wrapper must be running before Hermes starts
3. **Port Binding**: The wrapper binds to `127.0.0.1:8080` and is not exposed externally
4. **API Key Security**: `~/.mmx/config.json` should have `chmod 600` permissions and should not be written into config.yaml
