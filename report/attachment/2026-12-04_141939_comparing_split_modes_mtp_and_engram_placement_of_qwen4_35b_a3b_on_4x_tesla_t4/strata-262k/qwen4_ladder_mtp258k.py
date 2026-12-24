#!/usr/bin/env python3
"""Qwen4-35B-A3B strata-glimmer (MTP sidecar) ladder re-measurement to 258k.

Depth targets are the llama.cpp side's MEASURED depths (32093 / 64806 / 128788 /
196429 / 259601) so both engines are compared at matched context. Filler is
sized with the measured ~4.29 chars/token ratio of the qwen4 tokenizer on this
filler (llama.cpp run: 137718 chars -> 32093 tokens). Generation is 200 tokens
per stage, matching the original strata_ladder.py protocol.
"""
import json, time, urllib.request, sys

URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen4-35b-a3b-ud-q4_k_xl-strata"

def chat(prompt, max_tokens, cache=True):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9,
            "cache_prompt": cache, "stream": False}
    t0 = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=3600) as r:
        resp = json.loads(r.read())
    dt = time.perf_counter() - t0
    return resp.get("usage", {}), resp.get("timings", {}), dt

FILLER = ("Consider the following passage carefully and remember every detail in it for the questions "
          "that come later; the reading test continues for several thousand tokens in this benchmark. ")

RATIO = 4.29  # chars per token, measured: 137718 chars -> 32093 tokens (llama.cpp qwen4 run)

def build_prompt(target_tokens, depth_tag):
    n = max(1, int(target_tokens * RATIO / len(FILLER)))
    filler = FILLER * n
    tail = (f"\n\n[end of reading set {depth_tag}]\n\nAnswer with the single number that is 17*23.")
    return filler[: max(0, len(filler) + len(tail))] + tail

results = []

def do(name, target, gen, cache=True):
    p = build_prompt(target, name)
    usage, tm, dt = chat(p, gen, cache)
    rec = {"name": name, "target_tokens": target, "prompt_n": usage.get("prompt_tokens"),
           "completion_n": usage.get("completion_tokens"),
           "prefill_tps": round(tm.get("prompt_per_second") or 0, 1),
           "decode_tps": round(tm.get("predicted_per_second") or 0, 2),
           "prompt_ms": round(tm.get("prompt_ms") or 0), "predicted_ms": round(tm.get("predicted_ms") or 0),
           "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
           "wall_s": round(dt, 1)}
    results.append(rec)
    print(json.dumps(rec), flush=True)

# depth-0 prefill points and depth-0 decode (fresh context)
for name, tgt, gen, cache in [("d0-512", 512, 1, False), ("d0-2048", 2048, 1, False),
                              ("d0-8192", 8192, 1, False), ("d0-decode", 512, 200, False)]:
    try:
        do(name, tgt, gen, cache)
    except Exception as e:
        print(f"FAIL {name}: {e}", flush=True)
        results.append({"name": name, "error": str(e)})

# cumulative ladder at the llama.cpp side's measured depths
for name, tgt in [("32k", 32093), ("64k", 64806), ("128k", 128788), ("196k", 196429), ("258k", 259601)]:
    try:
        do(name, tgt, 200, True)
    except Exception as e:
        print(f"FAIL {name}: {e}", flush=True)
        results.append({"name": name, "error": str(e)})

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/qwen4_strata_ladder_mtp258k.json"
json.dump(results, open(out, "w"), indent=1)
print("LADDER_DONE", flush=True)
