# MiniMax Vision + Hermes Agent 接入指南

> 文档来源：基于 Hermes Agent 源码分析（v0.10.0）
> 参考：https://hermes.xaapi.ai/、https://hermes-agent.nousresearch.com/docs/

---

## 背景

MiniMax 的 vision 模型（VLM）使用的 API 端点与标准 OpenAI Chat Completions 不兼容：

| 端点 | 协议 | 图片支持 |
|------|------|---------|
| `https://api.minimaxi.com/anthropic/v1/messages` | Anthropic Messages 格式 | ❌ 图片 block 被忽略 |
| `https://api.minimaxi.com/v1/coding_plan/vlm` | MiniMax 专用格式（`prompt` + `image_url`） | ✅ 支持 |

Hermes 内置的 `minimax-cn` provider 指向的是 `/anthropic` 端点，无法直接处理图片。因此需要一个协议转换层。

---

## 完整操作步骤

### 第一步：准备 MiniMax API Key

```bash
mkdir -p ~/.mmx
cat > ~/.mmx/config.json << 'EOF'
{
  "api_key": "你的MiniMax API Key",
  "group_id": ""
}
EOF
chmod 600 ~/.mmx/config.json
```

**注意**：`MINIMAX_CN_API_KEY` 环境变量不能用于 `/v1/coding_plan/vlm` 端点，必须通过 `config.json` 读取。

---

### 第二步：部署 Vision Wrapper 服务

创建 `/home/appuser/mmx-vision-server.py`：

```python
#!/usr/bin/env python3
"""
MiniMax Vision API wrapper server.
接收 Hermes auxiliary vision 的 OpenAI 格式请求，
转发到 MiniMax /v1/coding_plan/vlm 端点。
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

    # 远程URL下载为base64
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

后台运行服务：

```bash
# 安装依赖（如果还没装）
pip install flask requests -t ~/.local/lib/python3.11/site-packages 2>/dev/null || \
pip install flask requests

# 启动服务
nohup python3 /home/appuser/mmx-vision-server.py > /tmp/mmx-vision.log 2>&1 &

# 验证
curl http://127.0.0.1:8080/health
# 应返回：{"status": "ok"}
```

---

### 第三步：配置 Hermes config.yaml

编辑 `~/.hermes/config.yaml`：

```yaml
model:
  default: MiniMax-M2.7
  provider: minimax-cn
  base_url: https://api.minimaxi.com/anthropic

# MiniMax Vision Wrapper — custom provider 定义
custom_providers:
  - name: mmx-vision
    base_url: http://127.0.0.1:8080/v1
    api_key: dummy
    models:
      mmx-vqa:
        supports_vision: true
        context_length: 128000

# auxiliary 路由配置
auxiliary:
  vision:
    provider: mmx-vision   # 使用自定义 vision provider
    model: mmx-vqa         # 模型名（与 custom_providers 中定义一致）
    timeout: 120
    download_timeout: 30

# 其他 auxiliary 保持 auto
  web_extract:    { provider: auto }
  compression:    { provider: auto }
  session_search: { provider: auto }
```

---

### 第四步：确认 image_input_mode

如果配置了 `image_input_mode: text`，图片会走 `vision_analyze` tool（先转文字描述再处理）。如果希望图片直接发给 vision 模型，把这行删掉或设为空。

```yaml
agent:
  image_input_mode: text   # 可选：text（走tool）/ 删除或留空（直接原生）
```

---

### 第五步：重启 Hermes

```bash
# 如果 Hermes 是 gateway 模式运行，重启
hermes restart   # 或对应的重启命令

# 如果是 CLI 模式，重启 hermes 进程即可
```

---

### 第六步：测试

```bash
# 本地测试 wrapper
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mmx-vqa",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://httpbin.org/image/jpeg"}},
        {"type": "text", "text": "描述这张图片"}
      ]
    }]
  }'
```

在 Hermes 里发一张图片，看能否正确识别。

---

## 架构图

```
用户发图片
    │
    ▼
Hermes Agent
    │
    ▼
vision_analyze tool
（当 image_input_mode: text 时）
    │
    ▼
auxiliary.vision.provider: mmx-vision
auxiliary.vision.base_url: http://127.0.0.1:8080/v1
    │
    ▼
┌─────────────────────────────────┐
│  mmx-vision-server.py（Flask）  │
│                                 │
│  接收 OpenAI /v1/chat/completions│
│  提取 messages[].content[]      │
│    • image_url → base64         │
│    • text → prompt              │
│                                 │
│  转发请求到 MiniMax VLM 端点    │
│  POST /v1/coding_plan/vlm       │
│  Body: {model, prompt, image_url}│
└─────────────────────────────────┘
    │
    ▼
MiniMax API
https://api.minimaxi.com/v1/coding_plan/vlm
    │
    ▼
返回图片描述 → Hermes → 用户
```

---

## 为什么不能直接用内置 minimax-cn provider

来源：Hermes Agent 源码 `agent/auxiliary_client.py`

```python
_ANTHROPIC_COMPAT_PROVIDERS = frozenset({"minimax", "minimax-cn"})
```

内置 provider 指向 `https://api.minimaxi.com/anthropic`，这个端点：
- 接受 Anthropic Messages 格式 ✅
- 但 `image` block 被忽略（input_tokens 只有 47，证明图片没传进去）

MiniMax 的 vision 只能用 `/v1/coding_plan/vlm` 端点，这是两个完全不同的 API。

---

## 相关源码文件

| 文件 | 作用 |
|------|------|
| `agent/auxiliary_client.py` | auxiliary 路由逻辑，`_ANTHROPIC_COMPAT_PROVIDERS`，`resolve_vision_provider_client` |
| `agent/auxiliary_client.py:2510` | `_API_KEY_PROVIDER_AUX_MODELS["minimax-cn"] = "MiniMax-M2.7"` |
| `tools/vision_tools.py` | `vision_analyze` tool 实现，图片下载→base64→messages |
| `hermes_cli/models.py:673` | `CANONICAL_PROVIDERS` 列表，`minimax-cn` 在此注册 |
| `cli-config.yaml.example` | 完整配置示例 |

---

## 注意事项

1. **API Key 读取位置**：wrapper 从 `~/.mmx/config.json` 读取，不走 `MINIMAX_CN_API_KEY` 环境变量
2. **Wrapper 必须独立运行**：Hermes 通过 HTTP 调用 wrapper，所以 wrapper 必须在 Hermes 启动前先跑起来
3. **端口绑定**：wrapper 绑定在 `127.0.0.1:8080`，不会暴露到外网
4. **API Key 安全**：`~/.mmx/config.json` 设为 `chmod 600`，不写入 config.yaml
