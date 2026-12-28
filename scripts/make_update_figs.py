#!/usr/bin/env python3
"""Figures for the Dec 23 2026 advisor update (macOS only, no extra packages).

  python3 scripts/make_update_figs.py            # from results/advisor_update_dec23.json
  python3 scripts/make_update_figs.py --collect  # rebuild that file from runs/ and logs/ first

Writes paper/update_dec23/{fig_progress,fig_lockin,fig_outcomes}.pdf at their printed size, so text is 7 to 8 pt.
"""
import json, random, re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "results/advisor_update_dec23.json", ROOT / "paper/update_dec23"
REACT, ACM, INK, MUTE, GRID = "#2A78D6", "#1BAF7A", "#222222", "#666666", "#E4E4E4"
STAGE = ["starting point", "+ past reasoning", "+ new seed each step", "+ harness fixes", "+ editor and rule"]
P = "qwen35-9b-128k-v2.1env-pc"
RUNS = [[("", 1, 660082)], [("-rs", 1, 662057)], [("-rs-ss", 1, 668716)],
        [("-rs-ss-hf", s, 676149 + s) for s in (1, 2, 3)], [("-rs-ss-hf-tr-ed", 1, 680340)]]


def one(a):
    run, t = a
    d = ROOT / "runs" / run / t
    tr = json.loads((d / "memory_trace.json").read_text())
    msgs = json.loads((d / "raw_messages.json").read_text())["instance_messages"]
    c = [(x["function"]["name"], x["function"].get("arguments") or "") for m in msgs if m.get("role") == "assistant"
         for x in (m.get("tool_calls") or [])]
    best = r = 1
    for i in range(1, len(c)):
        r = r + 1 if c[i] == c[i - 1] else 1
        best = max(best, r)
    ok = json.loads((ROOT / "logs/apptainer_eval" / run / t / "report.json").read_text())["resolved"]
    return dict(calls=len(c), peak=tr["peak_ctx_tokens"], loop=best >= 5, ok=bool(ok), mc=sum(x[0] == "manage_context" for x in c))


def interval(runs, key, scale, B=10000):
    """95% range of the mean: redraw the tasks with replacement, a task's seeds stay together."""
    v = [scale * sum(R[i][key] for R in runs) / len(runs) for i in range(len(runs[0]))]
    rng, n = random.Random(0), len(v)
    m = sorted(sum(rng.choices(v, k=n)) / n for _ in range(B))
    return [m[int(0.025 * B)], m[int(0.975 * B) - 1]]


def collect():
    from multiprocessing import Pool
    tasks = (ROOT / "configs/verified_strat_100.txt").read_text().split()
    out = {"stages": STAGE, "arms": {}, "ci95": {}, "codes": []}
    with Pool(8) as pool:
        for arm, pol in (("ReAct", "none"), ("ACM", "acm")):
            out["arms"][arm], out["ci95"][arm] = [], []
            for st in RUNS:
                seeds, runs = [], []
                for suf, s, j in st:
                    R = pool.map(one, [(f"{P}{suf}_{pol}_s{s}_tillicum_{j}", t) for t in tasks], chunksize=20)
                    n = len(R); runs.append(R)
                    seeds.append(dict(job=j, seed=s, n=n, loop=sum(r["loop"] for r in R), calls=sum(r["calls"] for r in R) / n,
                                      peak=sum(r["peak"] for r in R) / n / 1000, ok=sum(r["ok"] for r in R),
                                      used_tool=sum(r["mc"] > 0 for r in R)))
                out["arms"][arm].append(seeds)
                out["ci95"][arm].append({k: interval(runs, k, f) for k, f in (("loop", 100), ("calls", 1), ("peak", 0.001), ("ok", 100))})
    import os
    procs = []
    for st in RUNS:
        dirs = [f"runs/{P}{suf}_{pol}_s{s}_tillicum_{j}" for suf, s, j in st for pol in ("none", "acm")]
        procs.append(subprocess.Popen([str(ROOT / "eval-venv/bin/python"), "scripts/code_failures.py", *dirs], cwd=ROOT, text=True,
                                      env={**os.environ, "HF_DATASETS_OFFLINE": "1"}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL))
    for p in procs:
        txt = p.communicate()[0]
        g = lambda k: sum(int(x) for x in re.findall(k, txt))
        out["codes"].append(dict(resolved=g(r"tasks, (\d+) resolved, \d+ failed"), no_patch=g(r"NO PATCH +(\d+)"),
                                 wrong=g(r"WRONG PATCH +(\d+)"), broke=g(r"BROKE EXISTING +(\d+)")))
    out["replay_samples_per_point"] = 120
    out["replay"] = {}
    arm = None
    for l in (ROOT / "results/loop_replay/tillicum_668227/summary.txt").read_text().splitlines():
        if l.startswith(("none:", "acm:")): arm = "ReAct" if l[0] == "n" else "ACM"
        m = re.match(r"  (plain|note_user) +(\d+) +\d+ +\d+% +(\d+)%", l)
        if m: out["replay"].setdefault(f"{arm} {m[1]}", []).append([int(m[2]), int(m[3])])
    DATA.write_text(json.dumps(out, indent=1))


def T(x, y, s, size=8, anchor="start", fill=INK, extra=""):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{fill}" {extra}>{s}</text>'


def L(x1, y1, x2, y2, c=GRID, w=0.5, dash=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"


def mark(x, y, arm, r=2.7):
    if arm == "ReAct":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{REACT}" stroke="#fff" stroke-width="0.7"/>'
    return f'<rect x="{x-r:.1f}" y="{y-r:.1f}" width="{2*r}" height="{2*r}" fill="{ACM}" stroke="#fff" stroke-width="0.7"/>'


def save(name, w, h, body):
    html = f'<!DOCTYPE html><meta charset="utf-8"><style>*{{margin:0;padding:0}}body{{background:#fff}}svg{{display:block}}text{{font-family:"Times New Roman",serif}}</style><svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">{"".join(body)}</svg>'
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "f.html"; f.write_text(html)
        subprocess.run([str(HTML2PDF), str(f), str(OUT / f"{name}.pdf"), str(w), str(h)], check=True)


def mean(v): return sum(v) / len(v)


def dashes(x1, x2, y, c, w=0.9, on=4, off=3):
    """A dashed line as separate strokes: some PDF viewers draw a faint solid line under a dash pattern."""
    out = []
    while x1 < x2: out.append(L(x1, y, min(x1 + on, x2), y, c, w)); x1 += on + off
    return out


def progress(D):
    W, H, pad, b = 455, 494, 10, []
    # name, y title, lowest and highest value on the axis, ticks, paper. (a) and (b) start a little below 0 to leave room for labels
    panels = [("loop", "(a) Loops", "Tasks with a loop (out of 100)", -9, 100, [0, 25, 50, 75, 100], None),
              ("calls", "(b) Tool calls", "Mean tool calls per task", 0, 300, [0, 50, 100, 150, 200, 250, 300], (74.7, 77.6)),
              ("peak", "(c) Peak context", "Mean peak context (K tokens)", 30, 110, [30, 50, 70, 90, 110], (59, 46)),
              ("ok", "(d) Pass@1", "Share of tasks solved (Pass@1)", 20, 80, [20, 30, 40, 50, 60, 70, 80], (48.9, 50.8))]
    b += [mark(48, 7, "ReAct", 3.2), T(55, 10, "A1 ReAct", 8.5), mark(110, 7, "ACM", 3.2), T(117, 10, "A3 ACM base", 8.5),
          L(188, 2, 188, 12, INK, 1.2), L(185.5, 2, 190.5, 2, INK, 1.2), L(185.5, 12, 190.5, 12, INK, 1.2),
          T(195, 10, "95% confidence interval", 8.5), *dashes(292, 313, 7, MUTE, 1), T(318, 10, "value in the ACM paper", 8.5)]
    b.append(f'<rect x="0.5" y="20" width="{W - 1}" height="19" fill="none" stroke="#000" stroke-width="0.9"/>')
    x = 9
    for n, (name, w) in enumerate((("Starting point", 72), ("Keep past reasoning", 93), ("New seed each step", 89), ("Harness fixes", 68), ("Editor and new tool rule", 0)), 1):
        b += [T(x, 32.4, n, 8.5, extra='font-weight="bold"'), T(x + 7.5, 32.4, name, 8.5)]; x += w + 5
    halo = 'stroke="#fff" stroke-width="2.2" stroke-linejoin="round" paint-order="stroke"'
    pw, ph = 195, 167
    for i, (k, title, ylab, lo_, hi_, ticks, paper) in enumerate(panels):
        F = (lambda v: f"{v / 100:.2f}") if k == "ok" else (lambda v: f"{v:.0f}")
        px, top = 29 + (i % 2) * 231, 54 + (i // 2) * 227
        bot, step = top + ph, pw / (6 if paper else 5)
        X = lambda s: px + step * (s + 0.5)
        Y = lambda v: bot - (v - lo_) / (hi_ - lo_) * ph
        cy = (top + bot) / 2
        b.append(T(px - 22, cy, ylab, 8.5, "middle", extra=f'transform="rotate(-90 {px - 22:.1f} {cy:.1f})"'))
        b += [L(px, top, px, bot, MUTE, 0.6), L(px, bot, px + pw, bot, MUTE, 0.6)]
        for t in ticks: b += [L(px - 2.5, Y(t), px, Y(t), MUTE, 0.6), T(px - 4.5, Y(t) + 2.6, f"{t / 100:.1f}" if k == "ok" else t, 7.5, "end", MUTE)]
        for s in range(5): b += [L(X(s), bot, X(s), bot + 2.5, MUTE, 0.6), T(X(s), bot + 11.5, s + 1, 8.5, "middle")]
        if paper: b += [L(X(5), bot, X(5), bot + 2.5, MUTE, 0.6), T(X(5), bot + 11.5, "Paper", 8.5, "middle")]
        b.append(T(X(2), bot + 22, "Step", 8.5, "middle"))
        b.append(T(px + pw / 2, bot + 37, title, 9.5, "middle", extra='font-weight="bold"'))
        arms = (("ReAct", REACT, -5.5), ("ACM", ACM, 5.5))
        m = {arm: [mean([s[k] for s in st]) for st in D["arms"][arm]] for arm, _, _ in arms}
        labels = []
        for a, (arm, c, dx) in enumerate(arms):
            if paper: b += dashes(px + 2, X(5) + dx - 3, Y(paper[a]), c)
            b.append('<polyline fill="none" stroke="%s" stroke-width="1.1" stroke-opacity="0.5" points="%s"/>' % (c, " ".join(f"{X(j) + dx:.1f},{Y(v):.1f}" for j, v in enumerate(m[arm]))))
        for a, (arm, c, dx) in enumerate(arms):
            other = arms[1 - a][0]
            for j, v in enumerate(m[arm]):
                lo, hi = D["ci95"][arm][j][k]
                b += [L(X(j) + dx, Y(lo), X(j) + dx, Y(hi), c, 1.3)] + [L(X(j) + dx - 2.6, Y(e), X(j) + dx + 2.6, Y(e), c, 1.3) for e in (lo, hi)]
                b.append(mark(X(j) + dx, Y(v), arm, 3))
                # the higher method is labeled above its interval, the lower one below
                y = Y(hi) - 3.5 if v > m[other][j] else Y(lo) + 9
                for q in sorted(paper or (), reverse=True):   # keep labels off the paper's lines
                    if v < m[other][j] and y - 7.5 < Y(q) < y + 2.5: y = Y(q) + 9
                labels.append(T(X(j) + dx, y, F(v), 8, "middle", extra=halo))
            if paper:
                b.append(mark(X(5) + dx, Y(paper[a]), arm, 3).replace(f'fill="{c}" stroke="#fff" stroke-width="0.7"', f'fill="#fff" stroke="{c}" stroke-width="1.1"'))
                labels.append(T(X(5) + dx, Y(paper[a]) + (-6 if paper[a] > paper[1 - a] else 11.5), F(paper[a]), 8, "middle", extra=halo))
        b += labels
    save("fig_progress", W + 2 * pad, H + 2 * pad, [f'<g transform="translate({pad} {pad})">'] + b + ["</g>"])


def lockin(D):
    W, H, b = 219, 166, []
    x0, x1, top, bot = 26, 166, 36, 136
    X = lambda d: x0 + 5 + (d - 1) / 9 * (x1 - x0 - 8)
    Y = lambda v: bot - v / 100 * (bot - top)
    b += [T(2, 10, "How often the next step repeats the same command", 8.2, extra='font-weight="bold"')]
    b += [mark(x0 + 6, 22, "ReAct"), T(x0 + 12, 24.6, "A1 ReAct"), mark(x0 + 64, 22, "ACM"), T(x0 + 70, 24.6, "A3 ACM base")]
    for t in (0, 25, 50, 75, 100): b += [L(x0, Y(t), x1, Y(t)), T(x0 - 3, Y(t) + 2.6, f"{t}%", 7, "end", MUTE)]
    for d in (1, 2, 3, 5, 10): b.append(T(X(d), bot + 10, d, 7.5, "middle"))
    for key, dash in (("plain", ""), ("note_user", "3 2")):
        for arm, c in (("ReAct", REACT), ("ACM", ACM)):
            pts = D["replay"][f"{arm} {key}"]
            b.append(f'<polyline fill="none" stroke="{c}" stroke-width="1.5" ' + (f'stroke-dasharray="{dash}" ' if dash else "") + 'points="' + " ".join(f"{X(d):.1f},{Y(v):.1f}" for d, v in pts) + '"/>')
            b += [mark(X(d), Y(v), arm) for d, v in pts]
            b.append(T(X(10) + 6, Y(pts[-1][1]) + 2.6, f"{pts[-1][1]}%", 7.5))
    b += [T(x1 + 25, Y(93) - 2, "no", 7.5), T(x1 + 25, Y(93) + 7, "change", 7.5), T(x1 + 25, Y(16) - 2, "with a", 7.5), T(x1 + 25, Y(16) + 7, "warning", 7.5)]
    b.append(T((x0 + x1) / 2, 160, "Copies of the step already in the context", 8, "middle"))
    save("fig_lockin", W, H, b)


OUTC = [("resolved", "Resolved", "#257DE0", "#fff"), ("no_patch", "No patch", "#BDBDBD", INK), ("wrong", "Wrong patch", "#E8609A", INK), ("broke", "Broke existing", "#008A17", "#fff")]


def outcomes(D):
    W, H, b = 219, 158, []
    x0, x1 = 77, 212
    lx = 2
    for k, name, c, _ in OUTC:
        b += [f'<rect x="{lx}" y="5" width="7" height="7" fill="{c}"/>', T(lx + 9.5, 11.4, name, 7.5)]
        lx += {"resolved": 47, "no_patch": 48, "wrong": 59, "broke": 0}[k]
    for i, c4 in enumerate(D["codes"]):
        n = sum(c4.values()); y = 22 + i * 21.5; x = x0
        b.append(T(x0 - 4, y + 9.6, f"{i+1} {STAGE[i]}", 7.5, "end"))
        for k, _, c, ink in OUTC:
            w = c4[k] / n * (x1 - x0)
            b.append(f'<rect x="{x+0.5:.2f}" y="{y}" width="{w-1:.2f}" height="14" fill="{c}"/>')
            b.append(T(x + w / 2, y + 9.8, f"{100 * c4[k] / n:.1f}".replace(".0", ""), 6.8, "middle", ink)); x += w
    for t in (0, 50, 100): b += [L(x0 + t / 100 * (x1 - x0), 127, x0 + t / 100 * (x1 - x0), 130, MUTE), T(x0 + t / 100 * (x1 - x0), 138, t, 7, "middle", MUTE)]
    b.append(T((x0 + x1) / 2, 150, "% of runs, both arms together", 8, "middle"))
    save("fig_outcomes", W, H, b)


def palette_check():
    """Neighbouring colors must stay apart in normal vision and under simulated protan / deutan vision (OKLab x100)."""
    lin = lambda c: c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    M = {"normal": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
         "protan": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
         "deutan": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]}
    def lab(h, m):
        r = [lin(int(h[i:i+2], 16) / 255) for i in (1, 3, 5)]
        r = [min(1, max(0, sum(a * b for a, b in zip(row, r)))) for row in M[m]]
        l = (0.4122214708*r[0] + 0.5363325363*r[1] + 0.0514459929*r[2]) ** (1/3)
        q = (0.2119034982*r[0] + 0.6806995451*r[1] + 0.1073969566*r[2]) ** (1/3)
        s = (0.0883024619*r[0] + 0.2817188376*r[1] + 0.6299787005*r[2]) ** (1/3)
        return (0.2104542553*l + 0.7936177850*q - 0.0040720468*s, 1.9779984951*l - 2.4285922050*q + 0.4505937099*s, 0.0259040371*l + 0.7827717662*q - 0.8086757660*s)
    o = [c for _, _, c, _ in OUTC]
    for a, c in [(REACT, ACM)] + list(zip(o, o[1:])):
        d = {m: 100 * sum((x - y) ** 2 for x, y in zip(lab(a, m), lab(c, m))) ** 0.5 for m in M}
        print(a, c, {k: round(v, 1) for k, v in d.items()}, "ok" if d["normal"] >= 15 and min(d.values()) >= 8 else "CLOSE")


if __name__ == "__main__":
    if "--collect" in sys.argv: collect()
    OUT.mkdir(parents=True, exist_ok=True)
    palette_check()
    with tempfile.TemporaryDirectory() as td:
        HTML2PDF = Path(td) / "html2pdf"
        subprocess.run(["swiftc", "-O", str(ROOT / "scripts/html2pdf.swift"), "-o", str(HTML2PDF)], check=True)
        D = json.loads(DATA.read_text())
        progress(D); lockin(D); outcomes(D)
    print("wrote", *(p.name for p in sorted(OUT.glob("*.pdf"))))
