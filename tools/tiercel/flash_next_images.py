#!/usr/bin/env python3
"""Check that the local Flash-Next HTTP server sees a change of pixels with the same prompt."""
import argparse
import base64
import http.client
import io
import json
import os

MODEL = "qwen3.8-flash-next-unsloth-ud-q4_k_xl"


def message(colour):
    from PIL import Image

    data = io.BytesIO()
    Image.new("RGB", (112, 112), colour).save(data, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode("ascii")
    return {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What single color fills this image? Answer with only the lowercase English color name."},
    ]}


def check(request):
    models = request("/v1/models")["data"]
    model = next((item for item in models if item["id"] == MODEL), None)
    if not model or "image" not in model.get("architecture", {}).get("input_modalities", []):
        raise SystemExit("Start the Flash-Next HTTP server with --mmproj and check the port.")
    for colour in ("red", "blue", "red", "blue"):
        result = request("/v1/chat/completions", {
            "model": MODEL, "temperature": 0, "max_tokens": 80, "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False}, "stream": False, "messages": [message(colour)],
        })
        answer = result["choices"][0]["message"]["content"] or ""
        if answer.strip(" .\n\r\t").lower() != colour:
            raise SystemExit(f"Unexpected answer to the {colour} picture. Check the image reader in the server log.")
        print(f"Identified the {colour} picture")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--port", type=int, default=8083)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be in 1..65535")
    key = os.environ.get("STRATA_API_KEY", "").strip()
    if not key:
        parser.error("Set the same STRATA_API_KEY as the server.")

    def request(path, data=None):
        client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
        try:
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            client.request("GET" if data is None else "POST", path, None if data is None else json.dumps(data), headers)
            response = client.getresponse()
            if response.status != 200:
                raise SystemExit(f"HTTP {response.status} for {path}. Check the server, port and key.")
            return json.load(response)
        finally:
            client.close()

    try:
        check(request)
    except (OSError, http.client.HTTPException, LookupError, TypeError, ValueError) as exc:
        raise SystemExit(f"Cannot check Flash-Next images. Check the local server and port {args.port}.") from exc


if __name__ == "__main__":
    main()
