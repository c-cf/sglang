"""Reproduce duplicated text from the sglang detokenizer against a live server.

For each target sentence and stream_interval, the model echoes the sentence through
/generate at temperature 0 (or is forced to with --force-regex). The server's final
text is compared with a local decode of the returned output_ids; a mismatch where the
server text has extra, repeated characters is the bug.

Usage:
  python repro_client.py --base-url http://127.0.0.1:30000 --tokenizer Qwen/Qwen3-8B
  python repro_client.py --self-test
"""

import argparse
import json
import re
import sys

TEXTS = ["謝謝你🥹🥹", "好可愛🫶🫶", "收到🫡🫡 馬上處理", "我太難了🥲🫠"]
PREFIXES = ["", "好的！", "嗚嗚嗚", "沒問題，", "哈哈", "我知道了～"]


def parse_sse(lines):
    """Return the JSON chunks of a /generate SSE stream."""
    chunks = []
    for raw in lines:
        line = raw.decode() if isinstance(raw, bytes) else raw
        if not line.startswith("data: ") or line.strip() == "data: [DONE]":
            continue
        chunks.append(json.loads(line[len("data: ") :]))
    return chunks


def collect(chunks):
    """(text, output_ids, meta_info) of a stream, in cumulative or incremental mode."""
    last = chunks[-1]
    meta = last.get("meta_info", {})
    n = meta.get("completion_tokens")
    if n is not None and len(last.get("output_ids") or []) == n:
        return last.get("text") or "", list(last["output_ids"]), meta
    # incremental_streaming_output=True: each chunk carries a delta.
    text = "".join(c.get("text") or "" for c in chunks)
    ids = [i for c in chunks for i in (c.get("output_ids") or [])]
    return text, ids, meta


def extra_text(got, expected):
    """The substring `got` has on top of `expected` at the first difference, or None."""
    if len(got) <= len(expected):
        return None
    i = next((k for k in range(len(expected)) if got[k] != expected[k]), len(expected))
    n = len(got) - len(expected)
    return got[i : i + n] if got[:i] + got[i + n :] == expected else None


def run(args):
    import requests
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code
    )
    intervals = [int(x) for x in args.stream_intervals.split(",")]
    results = []
    for prefix in PREFIXES:
        for text in TEXTS:
            target = prefix + text
            prompt = tok.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": f"請只輸出下面這句話，一字不改，不要加任何其他文字：{target}",
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for k in intervals:
                for stream in (True, False) if args.with_nonstream else (True,):
                    sp = {
                        "temperature": 0,
                        "max_new_tokens": args.max_new_tokens,
                        "stream_interval": k,
                        "skip_special_tokens": True,
                    }
                    if args.force_regex:
                        sp["regex"] = re.escape(target)
                    body = {"text": prompt, "sampling_params": sp, "stream": stream}
                    r = requests.post(
                        f"{args.base_url}/generate",
                        json=body,
                        stream=stream,
                        timeout=600,
                    )
                    r.raise_for_status()
                    if stream:
                        got, ids, meta = collect(parse_sse(r.iter_lines()))
                    else:
                        out = r.json()
                        got, ids, meta = (
                            out["text"],
                            out["output_ids"],
                            out.get("meta_info", {}),
                        )
                    expected = tok.decode(ids, skip_special_tokens=True)
                    row = {
                        "target": target,
                        "stream_interval": k,
                        "stream": stream,
                        "match": got == expected,
                        "echoed_target": target in expected,
                        "extra": extra_text(got, expected),
                        "server_text": got,
                        "decoded_output_ids": expected,
                        "spec_meta": {
                            m: v for m, v in meta.items() if m.startswith("spec")
                        },
                    }
                    results.append(row)
                    flag = "OK " if row["match"] else "BAD"
                    print(
                        f"[{flag}] k={k} stream={stream!s:<5} {target!r:<24} "
                        + (
                            ""
                            if row["match"]
                            else f"server={got[:40]!r} extra={row['extra']!r}"
                        ),
                        flush=True,
                    )
    with open(args.out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("\nsummary (mismatches / requests):")
    for k in intervals:
        for stream in (True, False):
            rows = [
                r
                for r in results
                if r["stream_interval"] == k and r["stream"] == stream
            ]
            if rows:
                bad = sum(not r["match"] for r in rows)
                echo = sum(r["echoed_target"] for r in rows)
                print(
                    f"  stream_interval={k:<2} stream={stream!s:<5} {bad}/{len(rows)}   (echoed target in {echo}/{len(rows)})"
                )
    spec = [r["spec_meta"] for r in results if r["spec_meta"]]
    print("spec decoding meta seen:", spec[0] if spec else "none")
    print("results written to", args.out)


def self_test():
    sse = [
        b'data: {"text": "a", "output_ids": [1], "meta_info": {"completion_tokens": 1}}',
        b"",
        b'data: {"text": "ab", "output_ids": [1, 2], "meta_info": {"completion_tokens": 2}}',
        b"data: [DONE]",
    ]
    assert collect(parse_sse(sse))[:2] == ("ab", [1, 2])
    inc = [
        'data: {"text": "a", "output_ids": [1], "meta_info": {"completion_tokens": 1}}',
        'data: {"text": "b", "output_ids": [2], "meta_info": {"completion_tokens": 2}}',
    ]
    assert collect(parse_sse(inc))[:2] == ("ab", [1, 2])
    assert extra_text("謝謝你你🥹🥹", "謝謝你🥹🥹") == "你"
    assert extra_text("好可愛好可愛🫶🫶", "好可愛🫶🫶") == "好可愛"
    assert extra_text("abc", "abc") is None
    print("self-test passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p.add_argument("--tokenizer", help="HF id or path of the served model's tokenizer")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--stream-intervals", default="1,2,3,4")
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument(
        "--force-regex",
        action="store_true",
        help="constrain output to the exact target",
    )
    p.add_argument(
        "--with-nonstream", action="store_true", help="also send stream=false requests"
    )
    p.add_argument("--out", default="repro_results.json")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    else:
        if not a.tokenizer:
            sys.exit("--tokenizer is required")
        run(a)
