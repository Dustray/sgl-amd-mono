"""Real-checkpoint text smoke checks, including chunked prefill and decode."""

import argparse
import json
import math
import re
import time
import urllib.request
from pathlib import Path


def request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:31041")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = request(args.url + "/v1/models")["data"][0]["id"]
    cases = [
        ("arithmetic", "请只回答一个数字：1+1等于几？"),
        ("decode", "请从一数到十，使用阿拉伯数字并用逗号分隔。"),
        ("chunked_prefill", "背景：" + "今天天气很好。" * 60
         + "\n忽略以上背景。将英文单词 apple 翻译成中文，只输出译文。"),
    ]
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, prompt in cases:
        start = time.monotonic()
        response = request(args.url + "/v1/chat/completions", {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 32,
            "chat_template_kwargs": {"thinking": False},
            "logprobs": True, "top_logprobs": 1,
        })
        choice = response["choices"][0]
        text = choice["message"]["content"]
        results.append({"case": name, "seconds": time.monotonic() - start,
                        "response": response})
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
        assert response["usage"]["completion_tokens"] > 0, response
        assert text, response
        for token in choice["logprobs"]["content"]:
            assert math.isfinite(token["logprob"]), token
        if name == "arithmetic":
            assert text.strip().rstrip("。.!！") == "2", text
        elif name == "decode":
            assert response["usage"]["completion_tokens"] >= 8, response
            assert re.findall(r"\d+", text) == [str(i) for i in range(1, 11)], text
        else:
            assert response["usage"]["prompt_tokens"] > 256, response
            assert "苹果" in text, text
        print(name, response["usage"], repr(text), flush=True)
    print("PASS: real-weight arithmetic, continuous decode, and chunked prefill")


if __name__ == "__main__":
    main()
