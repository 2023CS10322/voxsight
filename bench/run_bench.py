"""Benchmark a running server end to end.

    python -m voxsight.server            # terminal 1
    python bench/run_bench.py            # terminal 2  -> bench/results/

All latencies are measured on the client. TTFAB runs from the last speech sample
of the question to the first audio byte received. Barge-in runs from the first
speech sample of the interruption to the arrival of the stop message.
"""
import argparse
import asyncio
import json
import platform
import re
import time
import urllib.request
from pathlib import Path

import numpy as np

from client import ASSETS, Client

OUT = Path(__file__).resolve().parent / "results"


def stats(values):
    v = np.asarray(values, dtype=float)
    return {"n": len(v), "mean": round(float(v.mean()), 1),
            "p50": round(float(np.percentile(v, 50)), 1),
            "p90": round(float(np.percentile(v, 90)), 1),
            "p95": round(float(np.percentile(v, 95)), 1),
            "min": round(float(v.min()), 1), "max": round(float(v.max()), 1)}


def correct(answer, accept):
    return any(re.search(rf"\b{re.escape(a)}", answer.lower()) for a in accept)


async def ttfab_and_accuracy(c, cases, rounds):
    rows = []
    for r in range(rounds):
        for case in cases:
            await c.reset()
            await c.show(case["image"])
            res = await c.ask(case["id"])
            row = {"case": case["id"], "round": r, "image": case["image"],
                   "ttfab_ms": round(res["ttfab_ms"], 1), "heard": res["user"],
                   "answer": res["answer"], "correct": correct(res["answer"], case["accept"]),
                   **{k: res[k] for k in ("asr_done_ms", "llm_first_ms", "tts_first_ms",
                                          "commit_ms", "server_ttfab_ms")}}
            rows.append(row)
            print(f"[{r}] {case['id']:13s} {row['ttfab_ms']:6.0f} ms "
                  f"{'ok ' if row['correct'] else 'BAD'} {row['answer']!r}")
    return rows


async def scene_change(c, cases):
    """Stress case: the picture changes as the user starts to speak."""
    rows = []
    for i, case in enumerate(cases):
        await c.reset()
        await c.show(cases[i - 3]["image"])
        task = asyncio.ensure_future(c.ask(case["id"]))
        await asyncio.sleep(0.1)
        await c.show(case["image"], settle=0)
        res = await task
        rows.append({"case": case["id"], "ttfab_ms": round(res["ttfab_ms"], 1),
                     "answer": res["answer"], "correct": correct(res["answer"], case["accept"])})
        print(f"[change] {case['id']:13s} {res['ttfab_ms']:6.0f} ms {res['answer']!r}")
    return rows


async def barge_in(c, runs):
    rows = []
    for i in range(runs):
        await c.reset()
        await c.show(["cats", "living", "baseball"][i % 3])
        first = await c.ask("describe", finish=False)
        # vary the interruption point across the answer
        await asyncio.sleep(0.2 + 0.15 * (i % 4))
        mark = len(c.events)
        speech = c.say("interrupt")
        t_stop, _ = await c.wait(
            lambda m: m["type"] == "interrupt" and m["turn"] == first["turn"], mark)
        latency = (t_stop - (speech["t0"] + speech["onset"])) * 1000
        await asyncio.sleep(2.5)
        late = sum(1 for t, m in c.events if t > t_stop and m["type"] == "audio"
                   and m["turn"] == first["turn"])
        rows.append({"run": i, "onset_to_stop_ms": round(latency, 1), "late_audio_packets": late})
        print(f"[barge] {i} stop after {latency:5.0f} ms, late packets {late}")
    return rows


async def conversation(c):
    await c.reset()
    await c.show("green_three")
    turns = []
    for clip in ("count", "followup"):
        res = await c.ask(clip)
        turns.append({"user": res["user"], "answer": res["answer"],
                      "ttfab_ms": round(res["ttfab_ms"], 1)})
        print(f"[chat] {res['user']!r} -> {res['answer']!r}")
    return turns


def markdown(report):
    s = report["summary"]
    lines = ["# Benchmark results", "",
             f"Machine: {report['machine']}  |  date: {report['date']}", "",
             "| metric (ms) | n | mean | p50 | p90 | p95 | min | max |",
             "|---|---|---|---|---|---|---|---|"]
    for name, key in (("TTFAB, static scene", "ttfab"), ("TTFAB, scene changed mid-question",
                      "ttfab_scene_change"), ("Barge-in: speech onset to stop", "barge_in")):
        if key in s:
            x = s[key]
            lines.append(f"| {name} | {x['n']} | {x['mean']} | {x['p50']} | {x['p90']} "
                         f"| {x['p95']} | {x['min']} | {x['max']} |")
    lines += ["", f"- Turns under 500 ms: {s['under_500ms']}",
              f"- Answer accuracy: {s['accuracy']}",
              f"- Answer accuracy after a scene change: {s['accuracy_scene_change']}",
              f"- Barge-ins under 150 ms: {s['barge_under_150ms']}",
              f"- Audio packets received after a stop message: {s['late_audio_packets']}",
              "", "## Stage timings, p50, ms after the user stops speaking (server clock)", ""]
    for k, v in s["stages_p50"].items():
        lines.append(f"- {k}: {v}")
    lines += ["", "## Per case (first round)", "",
              "| case | heard | answer | correct | TTFAB ms |", "|---|---|---|---|---|"]
    for r in report["turns"]:
        if r["round"] == 0:
            lines.append(f"| {r['case']} | {r['heard']} | {r['answer']} "
                         f"| {'yes' if r['correct'] else 'no'} | {r['ttfab_ms']} |")
    return "\n".join(lines) + "\n"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8000/ws")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--barge-runs", type=int, default=12)
    ap.add_argument("--name", default="benchmark")
    args = ap.parse_args()
    http = args.url.replace("ws", "http", 1).rsplit("/", 1)[0]
    urllib.request.urlopen(http + "/health", timeout=5)
    cases = json.loads((ASSETS / "cases.json").read_text())

    async with Client(args.url) as c:
        turns = await ttfab_and_accuracy(c, cases, args.rounds)
        changed = await scene_change(c, cases)
        barges = await barge_in(c, args.barge_runs)
        chat = await conversation(c)

    lat = [r["ttfab_ms"] for r in turns]
    stop = [r["onset_to_stop_ms"] for r in barges]
    summary = {
        "ttfab": stats(lat),
        "ttfab_scene_change": stats([r["ttfab_ms"] for r in changed]),
        "under_500ms": f"{sum(x < 500 for x in lat)}/{len(lat)}",
        "accuracy": f"{sum(r['correct'] for r in turns)}/{len(turns)}",
        "accuracy_scene_change": f"{sum(r['correct'] for r in changed)}/{len(changed)}",
        "late_audio_packets": sum(r["late_audio_packets"] for r in barges),
        "stages_p50": {k: float(np.median([r[k] for r in turns])) for k in
                       ("asr_done_ms", "llm_first_ms", "tts_first_ms", "commit_ms",
                        "server_ttfab_ms")},
    }
    if stop:
        summary["barge_in"] = stats(stop)
    summary["barge_under_150ms"] = f"{sum(x < 150 for x in stop)}/{len(stop)}"
    report = {"machine": f"{platform.system()} {platform.machine()} "
                         f"{platform.processor()}".strip(),
              "date": time.strftime("%Y-%m-%d"), "summary": summary, "turns": turns,
              "scene_change": changed, "barge_in": barges, "conversation": chat}
    OUT.mkdir(exist_ok=True)
    (OUT / f"{args.name}.json").write_text(json.dumps(report, indent=2))
    (OUT / f"{args.name}.md").write_text(markdown(report))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
