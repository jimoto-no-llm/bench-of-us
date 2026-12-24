import json, time, urllib.request, sys

URL = "http://127.0.0.1:8080/v1/chat/completions"

def chat(prompt, max_tokens, timeout=3600):
    body = {"model": "qwen4-35b-a3b-ud-q4_k_xl-strata",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.7, "top_p": 0.9, "stream": False}
    t0 = time.perf_counter()
    with urllib.request.urlopen(urllib.request.Request(URL, data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"}), timeout=timeout) as r:
        resp = json.loads(r.read())
    dt = time.perf_counter() - t0
    return resp.get("usage", {}), resp.get("timings", {}), dt, resp["choices"][0]["message"]["content"]

FILLER = ("Consider the following passage carefully and remember every detail in it for the questions "
          "that come later; the reading test continues for several thousand tokens in this benchmark. ")

def build_prompt(target_tokens, depth_tag):
    # approx 1 token per 3.6 chars of this filler; the engine's real count is reported in usage
    n = max(1, int(target_tokens * 3.6 / len(FILLER)))
    filler = FILLER * n
    tail = (f"\n\n[end of reading set {depth_tag}]\n\nAnswer with the single number that is 17*23.")
    return filler[: max(0, len(filler) + len(tail))] + tail

results = []

def do(name, target, gen):
    p = build_prompt(target, name)
    usage, tm, dt, text = chat(p, gen)
    rec = {"name": name, "target_tokens": target, "prompt_n": usage.get("prompt_tokens"),
           "completion_n": usage.get("completion_tokens"),
           "prefill_tps": round(tm.get("prompt_per_second", 0), 1),
           "decode_tps": round(tm.get("predicted_per_second", 0), 2),
           "prompt_ms": round(tm.get("prompt_ms", 0)), "predicted_ms": round(tm.get("predicted_ms", 0)),
           "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted"),
           "wall_s": round(dt, 1)}
    results.append(rec)
    print(json.dumps(rec), flush=True)

for name, tgt in [("d0-512", 512, ), ("d0-2048", 2048), ("d0-8192", 8192)]:
    pass
for name, tgt, gen in [("d0-512", 512, 1), ("d0-2048", 2048, 1), ("d0-8192", 8192, 1),
                       ("d0-decode", 512, 200),
                       ("32k", 32000, 200), ("64k", 64000, 200), ("128k", 128000, 200),
                       ("196k", 196000, 200), ("258k", 258000, 200)]:
    try:
        do(name, tgt, gen)
    except Exception as e:
        print(f"FAIL {name}: {e}", flush=True)
        results.append({"name": name, "error": str(e)})

json.dump(results, open("/tmp/strata_ladder_results.json", "w"), indent=1)
print("LADDER_DONE", flush=True)
