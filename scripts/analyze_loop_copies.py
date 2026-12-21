#!/usr/bin/env python3
"""Are loop steps exact copies? usage: analyze_loop_copies.py runs/<run> [...]  (loops = 5+ identical commands in a row)"""
import json, glob, sys, collections
for pat in sys.argv[1:]:
    loops=[]; tasks=0
    for f in sorted(glob.glob(pat+"/*/*.traj.json")):
        tasks+=1
        m=json.load(open(f))["messages"]; st=[]
        for i,x in enumerate(m):
            if x.get("role")=="assistant" and x.get("tool_calls"):
                out=str(m[i+1].get("content")) if i+1<len(m) else ""
                st.append((x["tool_calls"][0]["function"].get("arguments",""), (x.get("reasoning_content") or ""), (x.get("content") or ""), out))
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
    if not loops: print(pat,"no loops"); continue
    rep=sum(l["L"]-1 for l in loops)
    print(f"\n{pat.split('/')[-1]}  tasks={tasks}  loops={len(loops)}")
    print(f"  repeats where the whole turn (reasoning+text) is identical to the previous: {sum(l['full'] for l in loops)}/{rep} = {sum(l['full'] for l in loops)/rep:.1%}")
    print(f"  repeats where the command output is identical: {sum(l['outsame'] for l in loops)/rep:.1%}")
    print(f"  loops whose FIRST repeat is already an exact copy: {sum(l['first_exact'] for l in loops)}/{len(loops)}")
    big=[l for l in loops if l['L']>=50]
    print(f"  loops of 50+: {len(big)}; of those running to the end of the run: {sum(l['ends_run'] for l in big)}")
    print(f"  loop start step, median: {sorted(l['start'] for l in loops)[len(loops)//2]};  length median {sorted(l['L'] for l in loops)[len(loops)//2]}")
    short=[l for l in loops if l['L']<50]
    print(f"  short loops (5-49): {len(short)}, exact-copy share inside them: {sum(l['full'] for l in short)/max(1,sum(l['L']-1 for l in short)):.1%}")
