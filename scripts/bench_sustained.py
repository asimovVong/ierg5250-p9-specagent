"""Does decode speed fall the longer the GPU stays busy? (no admin rights needed)

After an idle rest, stream one long generation and record when each chunk arrives; decode speed in 1-second bins
shows whether the chip slows itself down under sustained load (power or thermal management). Then rest for
different gaps and measure a short generation, to see how quickly speed comes back.

  bench_sustained.py --out <file.json> [--reps 3]
"""
import argparse
import json
import time
import uuid

from openai import OpenAI


def stream(client, max_tokens):
    t0 = time.perf_counter()
    times = []
    s = client.chat.completions.create(model="default_model", stream=True, temperature=0, max_tokens=max_tokens,
                                       messages=[{"role": "user", "content": f"[run {uuid.uuid4().hex[:8]}] Count from 1 "
                                                  "to 3000, separated by commas. Output only the numbers."}])
    for ch in s:
        if ch.choices and ch.choices[0].delta.content:
            times.append(time.perf_counter() - t0)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--rest", type=float, default=20.0)
    ap.add_argument("--long-tokens", type=int, default=1500)
    a = ap.parse_args()
    client = OpenAI(base_url=a.url, api_key="local", timeout=600, max_retries=0)
    stream(client, 32)  # load and warm up
    res = {"long": [], "recovery": []}
    for rep in range(a.reps):
        time.sleep(a.rest)
        res["long"].append({"rep": rep, "chunk_times_s": stream(client, a.long_tokens)})
        for gap in (0.0, 1.0, 3.0, 10.0):
            stream(client, 400)  # load the GPU for a while
            time.sleep(gap)
            t = stream(client, 120)
            res["recovery"].append({"rep": rep, "gap_s": gap, "chunk_times_s": t})
        print(f"rep {rep} done", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
