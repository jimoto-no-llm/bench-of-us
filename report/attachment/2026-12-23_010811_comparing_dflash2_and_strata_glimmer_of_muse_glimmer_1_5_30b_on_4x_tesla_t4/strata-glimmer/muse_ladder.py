#!/usr/bin/env python3
"""Depth ladder + real-prompt decode correction for strata-glimmer (Muse Glimmer 1.5 30B).

Mirrors the llama-split-bench protocol: cumulative filler ladder
(32k/64k/128k/196k/258k, 1000 tokens generated per stage, cache_prompt on),
depth-0 prefill points (512/2048/8192) and depth-0 decode, then the three
built-in real-prompt proxies (1200 tokens each, fresh context).

Reads engine timings from the /v1/chat/completions response of terminal/serve
server.py (prompt_per_second / predicted_per_second).
"""
import json, time, urllib.request, sys

URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "muse-glimmer-1.5-30b-int4-q4_k-strata"

def post(path, payload, timeout=7200):
    req = urllib.request.Request("http://127.0.0.1:8081" + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read())
    dt = time.perf_counter() - t0
    return resp, dt

def chat(prompt, max_tokens, cache=True):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9,
            "cache_prompt": cache, "stream": False}
    resp, dt = post("/v1/chat/completions", body)
    return resp.get("usage", {}), resp.get("timings", {}), dt, resp["choices"][0]["message"]["content"]

FILLER = ("Consider the following passage carefully and remember every detail in it for the questions "
          "that come later; the reading test continues for several thousand tokens in this benchmark. ")

# The Muse Glimmer tokenizer packs this English filler at ~6.0 chars/token (measured:
# 115,200 chars -> 19,122 tokens), so size the filler with 6.0 to hit the target depths.
RATIO = 6.0

def build_prompt(target_tokens, depth_tag):
    n = max(1, int(target_tokens * RATIO / len(FILLER)))
    filler = FILLER * n
    tail = (f"\n\n[end of reading set {depth_tag}]\n\nAnswer with the single number that is 17*23.")
    return filler[: max(0, len(filler) + len(tail))] + tail

REAL_PROMPTS = [
    ("design", "次の設計判断を整理して: 単一のV100 32GBで262kコンテキストの推論を回すとき、"
               "KVキャッシュの型・重みの量子化・投機デコードの3つは互いにどう影響し合うか。"
               "トレードオフを表にまとめ、優先順位と根拠を示して。"),
    ("review", "長文の技術文書をレビューする立場で、次の観点を順に検討して: 主張の根拠が測定に基づいているか、"
               "見落とされている交絡因子はないか、結論を出す前に必要な追加検証は何か。"
               "それぞれ具体的な反例を挙げて説明して。"),
    ("qa",     "以下を自分の言葉で説明して: なぜGPUのGEMVは帯域律速になるのか、"
               "なぜ量子化ブロックのメモリ配置が実効帯域を変えるのか、"
               "そして帯域を測る際に論理バイト数と実DRAM転送量がずれるのはどんな時か。"),
]

results = []

def rec(**kw):
    results.append(kw)
    print(json.dumps(kw), flush=True)

def do_ladder(name, target, gen, cache=True):
    p = build_prompt(target, name)
    usage, tm, dt, text = chat(p, gen, cache=cache)
    rec(name=name, target_tokens=target, prompt_n=usage.get("prompt_tokens"),
        completion_n=usage.get("completion_tokens"),
        prefill_tps=round(tm.get("prompt_per_second") or 0, 1),
        decode_tps=round(tm.get("predicted_per_second") or 0, 2),
        prompt_ms=round(tm.get("prompt_ms") or 0), predicted_ms=round(tm.get("predicted_ms") or 0),
        draft_n=tm.get("draft_n"), draft_n_accepted=tm.get("draft_n_accepted"),
        wall_s=round(dt, 1))

def do_real(name, prompt):
    usage, tm, dt, text = chat(prompt, 1200, cache=False)
    rec(name=f"real-{name}", target_tokens=0, prompt_n=usage.get("prompt_tokens"),
        completion_n=usage.get("completion_tokens"),
        prefill_tps=round(tm.get("prompt_per_second") or 0, 1),
        decode_tps=round(tm.get("predicted_per_second") or 0, 2),
        prompt_ms=round(tm.get("prompt_ms") or 0), predicted_ms=round(tm.get("predicted_ms") or 0),
        draft_n=tm.get("draft_n"), draft_n_accepted=tm.get("draft_n_accepted"),
        wall_s=round(dt, 1))

# depth 0: fresh-prompt prefill points (gen 1) and depth-0 decode (200 tokens)
for name, tgt, gen, cache in [("d0-512", 512, 1, False), ("d0-2048", 2048, 1, False),
                              ("d0-8192", 8192, 1, False), ("d0-decode", 512, 200, False)]:
    try:
        do_ladder(name, tgt, gen, cache)
    except Exception as e:
        rec(name=name, error=str(e))

# cumulative ladder
for name, tgt in [("32k", 32000), ("64k", 64000), ("128k", 128000), ("196k", 196000), ("258k", 258000)]:
    try:
        do_ladder(name, tgt, 1000, cache=True)
    except Exception as e:
        rec(name=name, error=str(e))

# real-prompt correction (fresh context, 1200 tokens each)
for name, prompt in REAL_PROMPTS:
    try:
        do_real(name, prompt)
    except Exception as e:
        rec(name=f"real-{name}", error=str(e))

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/muse_ladder_results.json"
json.dump(results, open(out, "w"), indent=1, ensure_ascii=False)
print("LADDER_DONE", flush=True)
