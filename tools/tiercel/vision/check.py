#!/usr/bin/env python3
"""Check that the local Goldcrest HTTP server reads pixels in both directions."""
import argparse
import base64
import http.client
import io
import json
import os
import re

MODEL = "qwen4-35b-a3b-q8_0"


def picture(left, right):
    from PIL import Image

    image = Image.new("RGB", (336, 224), left)
    image.paste(right, (168, 0, 336, 224))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def check(request):
    models = request("/v1/models")["data"]
    model = next((m for m in models if m["id"] == MODEL), None)
    if not model or "image" not in model.get("architecture", {}).get("input_modalities", []):
        raise SystemExit(f"{MODEL} does not advertise images. Start the server with vision/start.py.")
    # Only the pixels change. A stale image cache or a fixed guess cannot pass both.
    for left, right in (("blue", "red"), ("red", "blue")):
        content = [{"type": "image_url", "image_url": {"url": picture(left, right)}},
                   {"type": "text", "text": "Which two colors fill the image? Answer left to right with only the two color names."}]
        reply = request("/v1/chat/completions", {"model": MODEL, "temperature": 0, "max_tokens": 512,
                                                "stream": False, "messages": [{"role": "user", "content": content}]})
        answer = reply["choices"][0]["message"]["content"] or ""
        words = re.findall("[a-z]+", answer.lower())
        if words not in ([left, right], [left, "and", right]):
            raise SystemExit(f"Expected {left} then {right}. Received {answer[:120]!r}. Inspect the server log.")
        print(f"OK: {left} on the left, {right} on the right")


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
        # Send the key and two synthetic images to loopback only. No proxy or redirects.
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
        try:
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            conn.request("GET" if data is None else "POST", path,
                         None if data is None else json.dumps(data), headers)
            response = conn.getresponse()
            if response.status != 200:
                raise SystemExit(f"{path} returned HTTP {response.status}. Check the server log, port and API key.")
            return json.load(response)
        finally:
            conn.close()

    try:
        check(request)
    except (OSError, http.client.HTTPException, LookupError, TypeError, ValueError) as exc:
        raise SystemExit(f"Vision check failed. Check the server and port {args.port}. {exc}") from exc


if __name__ == "__main__":
    main()
