#!/usr/bin/env python3
"""Are loop steps exact copies? usage: analyze_loop_copies.py runs/<run> [...]  (loops = 5+ identical commands in a row)
Only the first tool call of a step is compared. --ids FILE limits the count to the listed tasks."""
import json, glob, sys, collections
args=sys.argv[1:]; ids=None
if "--ids" in args: i=args.index("--ids"); ids=set(open(args[i+1]).read().split()); del args[i:i+2]
for pat in args:
    loops=[]; tasks=0; exact_tasks=near_tasks=near_steps=recent=steps=0
    for f in sorted(glob.glob(pat+"/*/*.traj.json")):
        if ids and f.split("/")[-2] not in ids: continue
        tasks+=1
        m=json.load(open(f))["messages"]; st=[]
        for i,x in enumerate(m):
            if x.get("role")=="assistant" and x.get("tool_calls"):
                out=str(m[i+1].get("content")) if i+1<len(m) else ""
                st.append((x["tool_calls"][0]["function"].get("arguments",""), (x.get("reasoning_content") or ""), (x.get("content") or ""), out))
        # near loop: 5+ steps in a row where each repeats the last step's command OR its (non-empty) reasoning word
        # for word. Catches a model that keeps the same thought but varies the command, which exact loops miss.
        cmd_run=rep_run=best_cmd=best_rep=1
        for t in range(1,len(st)):
            c=st[t][0]==st[t-1][0]; r=bool(st[t][1].strip()) and st[t][1]==st[t-1][1]
            cmd_run=cmd_run+1 if c else 1; rep_run=rep_run+1 if c or r else 1
            best_cmd=max(best_cmd,cmd_run); best_rep=max(best_rep,rep_run)
            near_steps+=r and not c; recent+=st[t][0] in {x[0] for x in st[max(0,t-10):t]}
        steps+=len(st); exact_tasks+=best_cmd>=5; near_tasks+=best_rep>=5 and best_cmd<5
        j=0
        while j<len(st):
            k=j
            while k+1<len(st) and st[k+1][0]==st[j][0]: k+=1
            L=k-j+1
            if L>=5:
                full=sum(1 for t in range(j+1,k+1) if st[t][1]==st[t-1][1] and st[t][2]==st[t-1][2])
                outsame=sum(1 for t in range(j+1,k+1) if st[t][3]==st[t-1][3])
                first_exact = st[j+1][1]==st[j][1] and st[j+1][2]==st[j][2]
                loops.append(dict(L=L,start=j,full=full,outsame=outsame,first_exact=first_exact,ends_run=(k==len(st)-1 or k>=len(st)-2),n=len(st),rlen=len(st[j][1])))
            j=k+1
    print(f"\n{pat.rstrip('/').split('/')[-1]}  tasks={tasks}  steps={steps}")
    print(f"  tasks with an exact loop: {exact_tasks};  with only a near loop: {near_tasks};  with neither: {tasks-exact_tasks-near_tasks}")
    print(f"  steps that reuse the last reasoning with a new command: {near_steps/max(1,steps):.1%};  steps whose command already ran in the last 10 steps: {recent/max(1,steps):.1%}")
    if not loops: print("  no loops"); continue
    rep=sum(l["L"]-1 for l in loops)
    print(f"  loops={len(loops)}")
    print(f"  repeats where the whole turn (reasoning+text) is identical to the previous: {sum(l['full'] for l in loops)}/{rep} = {sum(l['full'] for l in loops)/rep:.1%}")
    print(f"  repeats where the command output is identical: {sum(l['outsame'] for l in loops)/rep:.1%}")
    print(f"  loops whose FIRST repeat is already an exact copy: {sum(l['first_exact'] for l in loops)}/{len(loops)}")
    big=[l for l in loops if l['L']>=50]
    print(f"  loops of 50+: {len(big)}; of those running to the end of the run: {sum(l['ends_run'] for l in big)}")
    print(f"  loop start step, median: {sorted(l['start'] for l in loops)[len(loops)//2]};  length median {sorted(l['L'] for l in loops)[len(loops)//2]}")
    short=[l for l in loops if l['L']<50]
    print(f"  short loops (5-49): {len(short)}, exact-copy share inside them: {sum(l['full'] for l in short)/max(1,sum(l['L']-1 for l in short)):.1%}")
