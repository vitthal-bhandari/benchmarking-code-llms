#!/usr/bin/env python3
"""Where do an agent's steps go? Sorts every command in saved trajectories by what it does, and finds loops.

  python scripts/analyze_step_kinds.py runs/<run> [runs/<run> ...] [--examples]

Kinds (first match wins): submit, source edit, scratch write (repro/test scripts), run/test, view file, search,
git history, git status/diff, other. A "loop" is 5 or more identical commands in a row; "repeat" is a command
already run earlier in the same task. Prints per run, then the runs together.
"""
import json, re, sys, glob, os, collections, statistics as st

KINDS = ["submit", "source edit", "scratch write", "run/test", "view file", "search", "git history",
         "git status/diff", "date/clock", "other"]


def commands(traj):
    out = []
    for m in traj["messages"]:
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if not calls:
            out.append(("<no tool call>", None))
        for tc in calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except Exception:
                args = {}
            out.append((args.get("command", "") if name == "bash" else f"<{name}>", name))
    return out


def kind(c):
    s = re.sub(r"^\s*(cd\s+\S+\s*(&&|;)\s*)+", "", c.strip())
    if c.startswith("<submit") or "COMPLETE_TASK_AND_SUBMIT" in c:
        return "submit"
    if re.fullmatch(r"date( [^|;&]*)?", s):
        return "date/clock"
    writes = re.findall(r"(?:>\s*|tee\s+(?:-a\s+)?)(['\"]?)(/?[\w./-]+\.\w+)\1", s)
    edits_inplace = re.search(r"\bsed\s+(-\w*\s+)*-i|\bperl\s+-\w*i|\bpatch\b|\bgit apply\b", s)
    py_write = re.search(r"python3?\b.*(open\([^)]*['\"][wa]['\"]|write_text|\.write\()", s, re.S)
    targets = [p for _, p in writes] + re.findall(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]", s)
    scratch = lambda p: bool(re.search(r"(^|/)(tmp/|test_|reproduce|repro|debug|check|verify)", p)) or not p.startswith("/testbed") and "/" in p and not p.startswith(("django", "astropy", "sympy", "src", "lib"))
    if edits_inplace or py_write or writes:
        if targets and all(scratch(p) for p in targets) and not edits_inplace:
            return "scratch write"
        return "source edit"
    if re.match(r"(timeout \d+\s+)?(python3?|pytest|\./runtests|tox|make\b|bash\s+\S+\.sh)", s) or re.search(r"\b(pytest|runtests\.py)\b", s):
        return "run/test"
    if re.match(r"git\s+(log|show|blame|reflog|rev-list|tag|branch)", s):
        return "git history"
    if re.match(r"git\s+(diff|status|stash|checkout|restore)", s):
        return "git status/diff"
    if re.match(r"(cat|head|tail|sed\s+-n|nl|awk|less|more|wc)\b", s):
        return "view file"
    if re.match(r"(grep|egrep|rg|find|ls|tree|locate|which|pip\s+(show|list)|python3? -c .*(import|__file__))\b", s):
        return "search"
    return "other"


def loops(cmds, k=5):
    """Steps inside runs of >= k identical consecutive commands, and the longest such run."""
    in_loop, longest, i = 0, 1, 0
    while i < len(cmds):
        j = i
        while j + 1 < len(cmds) and cmds[j + 1] == cmds[i]:
            j += 1
        n = j - i + 1
        longest = max(longest, n)
        if n >= k:
            in_loop += n
        i = j + 1
    return in_loop, longest


def reasoning_gaps(msgs):
    """Was the model's reasoning sent back? For each step with real reasoning, the next prompt's growth minus
    the visible text and command output (in tokens, about 3.6 chars each). About 0 = dropped; about the
    reasoning size = sent back. Also the share of steps with empty reasoning, first 50 vs after step 100."""
    turns = [(i, ((m.get("extra") or {}).get("response") or {}).get("usage") or {})
             for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    gaps, rlen = [], []
    for (i, u), (j, u2) in zip(turns, turns[1:]):
        p, p2 = u.get("prompt_tokens"), u2.get("prompt_tokens")
        r = len(msgs[i].get("reasoning_content") or "")
        if p is None or p2 is None or r < 400:
            continue
        vis = len(str(msgs[i].get("content") or "")) + len(json.dumps(msgs[i].get("tool_calls") or ""))
        obs = sum(len(str(msgs[k].get("content") or "")) for k in range(i + 1, j))
        gaps.append(p2 - p - (vis + obs) / 3.6)
        rlen.append(r / 3.6)
    e = [not (msgs[i].get("reasoning_content") or "").strip() for i, _ in turns]
    return gaps, rlen, (e[:50], e[100:])


def analyze(run, examples=False):
    rows = []
    for f in sorted(glob.glob(f"{run}/*/*.traj.json")):
        t = json.load(open(f))
        cs = [c for c, _ in commands(t)]
        ks = [kind(c) for c in cs]
        seen, rep = set(), 0
        for c in cs:
            rep += c in seen
            seen.add(c)
        in_loop, longest = loops(cs)
        cnt = collections.Counter(ks)
        gaps, rlen, empty = reasoning_gaps(t["messages"])
        rows.append(dict(gaps=gaps, rlen=rlen, empty=empty, nsteps=len(t["messages"]),
                         id=os.path.basename(os.path.dirname(f)), n=len(cs), kinds=cnt, repeat=rep, in_loop=in_loop,
                         longest=longest, exit=t["info"].get("exit_status"),
                         first_edit=next((i for i, k in enumerate(ks) if k == "source edit"), None),
                         edits=cnt["source edit"], loop_cmd=collections.Counter(cs).most_common(1)[0]))
    return rows


def report(name, rows, examples=False):
    if not rows:
        return
    N = sum(r["n"] for r in rows)
    print(f"\n{name}  tasks={len(rows)}  commands={N}  mean per task {N/len(rows):.0f}")
    tot = collections.Counter()
    for r in rows:
        tot.update(r["kinds"])
    print("  by kind:  " + "  ".join(f"{k} {100*tot[k]/N:.0f}%" for k in KINDS if tot[k]))
    print(f"  repeats of an earlier command: {100*sum(r['repeat'] for r in rows)/N:.0f}% of commands")
    loopy = [r for r in rows if r["in_loop"]]
    print(f"  inside loops (>=5 identical in a row): {100*sum(r['in_loop'] for r in rows)/N:.0f}% of commands, "
          f"in {len(loopy)} tasks; longest {max(r['longest'] for r in rows)}")
    fe = [r["first_edit"] for r in rows if r["first_edit"] is not None]
    print(f"  first source edit at step: median {st.median(fe) if fe else '-'}  (no edit in {len(rows)-len(fe)} tasks)"
          f"  | source edits per task: median {st.median(r['edits'] for r in rows)}")
    print("  exit:", dict(collections.Counter(r["exit"] for r in rows)))
    g = [x for r in rows for x in r["gaps"]]; rl = [x for r in rows for x in r["rlen"]]
    e0 = [x for r in rows for x in r["empty"][0]]; e1 = [x for r in rows for x in r["empty"][1]]
    if g:
        print(f"  reasoning sent back? prompt growth beyond visible text: median {st.median(g):.0f} tokens, against "
              f"reasoning of median {st.median(rl):.0f} ({'yes' if st.median(g) > 0.5 * st.median(rl) else 'NO'})")
    print(f"  empty reasoning: {100*sum(e0)/max(1,len(e0)):.0f}% of steps 0-49, "
          f"{100*sum(e1)/max(1,len(e1)):.0f}% after step 100" + ("" if e1 else " (no steps past 100)"))
    if examples:
        for r in sorted(rows, key=lambda r: -r["in_loop"])[:8]:
            c, n = r["loop_cmd"]
            print(f"    {r['id']}: {r['n']} steps, {r['in_loop']} in loops; most common x{n}: {c[:90]!r}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ex = "--examples" in sys.argv
    allrows = []
    for run in args:
        rows = analyze(run.rstrip("/"))
        report(os.path.basename(run.rstrip("/")), rows, ex)
        allrows += rows
    if len(args) > 1:
        report("ALL", allrows)
