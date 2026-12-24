#!/usr/bin/env python3
"""Muse Glimmer 1.5 strata-glimmer (DFlash-2) ladder re-measurement with the
EXACT llama-split-bench workload: numbered filler ("Sequence N: ...") + TAIL
("Continue the sequence with the next 100 numbered lines..."), temperature 0.0,
ignore_eos, 1000 generated tokens per stage, cache_prompt=True (cumulative).

Depth targets are the llama.cpp side's measured depths (29184 / 64806 / ...).
Filler ratio is adapted after each stage using the engine-reported prompt_n
(the numbered filler has no exact repeated blocks, so the engine's dedup path
should not trigger and prompt_n should be the true token count - verified
against the ratio drift after stage 1).
"""
import json, time, urllib.request, sys

URL = "http://127.0.0.1:8081/v1/chat/completions"
MODEL = "muse-glimmer-1.5-30b-int4-q4_k-strata"

TAIL = ("\n\nContinue the sequence with the next 100 numbered lines, in exactly "
        "the same style. Do not stop and do not summarize.")

UNIT = "Sequence {i}: the quick brown fox jumps over the lazy dog while we measure context tokens. "

def fill_text(n_chars):
    parts, total, i = [], 0, 1
    while total < n_chars:
        p = UNIT.format(i=i)
        parts.append(p)
        total += len(p)
        i += 1
    return "".join(parts)[:n_chars]

def chat(prompt, max_tokens, cache=True):
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
            "cache_prompt": cache, "stream": False, "ignore_eos": True}
    t0 = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=7200) as r:
        resp = json.loads(r.read())
    dt = time.perf_counter() - t0
    return resp.get("usage", {}), resp.get("timings", {}), dt

results = []

def do(name, target, gen, cache, ratio):
    prompt = fill_text(int(target * ratio)) + TAIL if target else "The capital of France is and the capital of Germany is"
    usage, tm, dt = chat(prompt, gen, cache)
    rec = {"name": name, "target_tokens": target, "prompt_chars": len(prompt),
           "prompt_n": usage.get("prompt_tokens"),
           "completion_n": usage.get("completion_tokens"),
           "prefill_tps": round(tm.get("prompt_per_second") or 0, 1),
           "decode_tps": round(tm.get("predicted_per_second") or 0, 2),
           "prompt_ms": round(tm.get("prompt_ms") or 0), "predicted_ms": round(tm.get("predicted_ms") or 0),
           "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
           "wall_s": round(dt, 1), "ratio_used": ratio}
    results.append(rec)
    print(json.dumps(rec), flush=True)
    if target and usage.get("prompt_tokens"):
        return (len(prompt) - len(TAIL)) / float(usage.get("prompt_tokens"))
    return ratio

out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/strata_llsb_ladder.json"
ratio = 4.72  # measured: llama.cpp muse run stage 1 = 137718 chars / 29184 tokens
# depth-0 decode (fresh, tiny prompt - the llama.cpp harness uses this as stage 0)
try:
    ratio = do("d0", 0, 1000, False, ratio) or ratio
except Exception as e:
    print(f"FAIL d0: {e}", flush=True)
    results.append({"name": "d0", "error": str(e)})

for name, tgt in [("32k", 29184), ("64k", 64806), ("128k", 128715), ("196k", 196380), ("258k", 257591)]:
    try:
        r = do(name, tgt, 1000, True, ratio)
        if r:
            ratio = r
    except Exception as e:
        print(f"FAIL {name}: {e}", flush=True)
        results.append({"name": name, "error": str(e)})

json.dump(results, open(out, "w"), indent=1)
print("LADDER_DONE", flush=True)
