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
        "https://api.minimaxi.com/v1/coding_plan/vlm",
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
