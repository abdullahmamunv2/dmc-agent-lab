"""Build the crew run record from Localoy Lab session transcripts.

Usage: python3 record/extract_record.py <lab-home> <run-label> > record/<run-label>.md
Copies the raw transcripts to record/transcripts/<run-label>/ and prints a summary:
per-agent time span, turns, tool calls by name, and every message that came from outside the crew.
"""
import json, glob, os, sys, shutil, collections, datetime

home, label = os.path.expanduser(sys.argv[1]), sys.argv[2]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "transcripts", label)
os.makedirs(out, exist_ok=True)

names = {}
cast = os.path.join(home, "core", "agents")
for d in glob.glob(cast + "/*"):
    for fn in ("agent.json", "profile.json", "meta.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            try:
                names[os.path.basename(d)] = json.load(open(p)).get("name") or os.path.basename(d)
            except Exception:
                pass

def t(s): return datetime.datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")

rows_all, per = [], []
for f in sorted(glob.glob(cast + "/*/sessions/ses_*.jsonl")):
    agent = f.split("/")[-3]
    dst = os.path.join(out, agent); os.makedirs(dst, exist_ok=True)
    shutil.copy2(f, dst)
    rows = [json.loads(l) for l in open(f)]
    tools = collections.Counter(c["name"] for r in rows if r["kind"] == "assistant" for c in r.get("tool_calls") or [])
    models = collections.Counter(r.get("model") for r in rows if r["kind"] == "assistant")
    per.append((rows[0]["at"], agent, os.path.basename(f), rows, tools, models))
    rows_all += [(agent, r) for r in rows]
for f in glob.glob(home + "/core/boards/*/events.jsonl"):
    shutil.copy2(f, os.path.join(out, "board-events.jsonl"))

print(f"# Crew run record: {label}\n")
print(f"Source: Localoy Lab home `{home}`. Raw transcripts copied to `record/transcripts/{label}/`.")
print("Token and dollar cost were not recorded by this Lab build (assistant rows carry no usage).\n")
start = min(t(p[0]) for p in per); end = max(t(r["at"]) for _, r in rows_all)
print(f"Wall clock: {start:%Y-%m-%d %H:%M} to {end:%H:%M} UTC, {(end-start).total_seconds()/3600:.1f} h.\n")
print("| agent | session | start | end | hours | turns | tool calls | model |")
print("|---|---|---|---|---|---|---|---|")
for at, agent, ses, rows, tools, models in per:
    a, b = t(rows[0]["at"]), t(rows[-1]["at"])
    turns = sum(1 for r in rows if r["kind"] == "assistant")
    print(f"| {names.get(agent, agent)} | {ses[:-6]} | {a:%H:%M} | {b:%H:%M} | {(b-a).total_seconds()/3600:.2f} | {turns} | {sum(tools.values())} | {', '.join(m for m in models if m)} |")
tot = collections.Counter()
for p in per: tot += p[4]
print("\n## Tool calls, all agents\n")
print("| tool | calls |\n|---|---|")
for k, v in tot.most_common(): print(f"| {k} | {v} |")
print("\n## Messages from outside the crew\n")
print("Rows of kind `user` in the chief's inbox that are not crew reports (`⟦report` prefix): every intervention by the person (relayed by Claude Code).\n")
chief = min(per, key=lambda p: p[0])[1]   # the chief gets the first message
for agent, r in sorted(rows_all, key=lambda x: x[1]["at"]):
    if r["kind"] != "user" or agent != chief: continue
    txt = r.get("text", "")
    if txt.startswith("⟦"): continue
    print(f"### {r['at'][:19]} to {names.get(agent, agent)}\n\n```\n{txt}\n```\n")
