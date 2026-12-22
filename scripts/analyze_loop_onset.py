#!/usr/bin/env python3
"""What happens in the steps right before a loop (Dec 21 2026, report.md "Loops, part 7").
A loop here is 5+ steps in a row with the same command AND the same output. Compares the steps before it with random
steps of tasks that never loop.   python3 scripts/analyze_loop_onset.py runs/<run> [runs/<run> ...]
"""
import json,glob,difflib,collections,statistics as st,random,re,sys
from pathlib import Path
RUNS=sys.argv[1:]; sys.path.insert(0,str(Path(__file__).parent))
random.seed(0)
def steps(f):
    m=json.load(open(f))["messages"];o=[]
    for i,x in enumerate(m):
        if x.get("role")=="assistant" and x.get("tool_calls"):
            u=((x.get("extra") or {}).get("response") or {}).get("usage") or {}
            f=x["tool_calls"][0]["function"]
            o.append(dict(c=f.get("name","")+f.get("arguments",""),r=(x.get("reasoning_content") or "").strip(),o=str(m[i+1].get("content")) if i+1<len(m) else "",pt=u.get("prompt_tokens")))
    return o
sim=lambda a,b: difflib.SequenceMatcher(None,a[:1500],b[:1500],autojunk=False).ratio() if a and b else 0
for arm in RUNS:
    S={f.split('/')[-2]:steps(f) for f in sorted(glob.glob(arm.rstrip('/')+'/*/*.traj.json'))}
    L={}
    esc=collections.Counter(); runs=collections.Counter()
    for t,s in S.items():
        i=0
        while i<len(s):
            k=i
            while k+1<len(s) and s[k+1]['c']==s[i]['c'] and s[k+1]['o']==s[i]['o']: k+=1
            n=k-i+1
            if n>=2:
                for d in (2,3,4,5):
                    if n>=d: runs[d]+=1; esc[d]+= n>=20 or (k>=len(s)-2 and n>=5)
            if n>=5 and t not in L: L[t]=i
            i=k+1
    print('\n==',arm,'tasks with loop (same cmd+output 5x):',len(L))
    for d in (2,3,4,5): print(f'  reached {d} identical steps in a row: {runs[d]} times; went on to 20+ or to the end: {esc[d]} ({esc[d]/max(1,runs[d]):.0%})')
    # reasoning similarity to previous step, by distance to loop start (index of first copy)
    print('  reasoning similarity to the previous step (median), steps before the looped step:')
    for off in (-10,-5,-4,-3,-2,-1,0,1):
        v=[sim(S[t][i+off]['r'],S[t][i+off-1]['r']) for t,i in L.items() if i+off-1>=0]
        ex=[S[t][i+off]['r']==S[t][i+off-1]['r'] for t,i in L.items() if i+off-1>=0]
        print(f'    {off:+d}: {st.median(v):.2f}  identical {sum(ex)/len(ex):.0%}  n={len(v)}')
    nl=[t for t in S if t not in L]; v=[];ex=[]
    for t in nl:
        s=S[t]
        for i in random.sample(range(5,len(s)),min(8,max(0,len(s)-5))) if len(s)>13 else []:
            v.append(sim(s[i]['r'],s[i-1]['r'])); ex.append(s[i]['r']==s[i-1]['r'])
    print(f'    tasks without a loop, random steps: {st.median(v):.2f}  identical {sum(ex)/len(ex):.0%}  n={len(v)}')
    print('  reasoning length at looped step, median:',st.median(len(S[t][i]['r']) for t,i in L.items()),' elsewhere:',st.median(len(x['r']) for t in nl for x in S[t]))
    out=[len(S[t][i]['o']) for t,i in L.items()]; print('  output chars at looped step median',st.median(out),'elsewhere',st.median(len(x['o']) for t in nl for x in S[t]))
    emp=lambda o: len(re.sub(r'<[^>]+>|\s|-?\d+','',o))==0
    print('  looped output empty:',sum(emp(S[t][i]['o']) for t,i in L.items()),'| nonzero return code:',sum('<returncode>0<' not in S[t][i]['o'] for t,i in L.items()), '| elsewhere empty %.0f%% nonzero %.0f%%'%(100*st.mean(emp(x['o']) for t in nl for x in S[t]),100*st.mean('<returncode>0<' not in x['o'] for t in nl for x in S[t])))
    print('  context at loop start, median tokens',st.median(S[t][i]['pt'] or 0 for t,i in L.items()),'step median',st.median(i+1 for i in L.values()))
    from analyze_step_kinds import kind
    dec=lambda c: json.loads(c[4:]).get('command','') if c.startswith('bash{') else c
    a=collections.Counter(kind(dec(S[t][i]['c'])) for t,i in L.items()); b=collections.Counter(kind(dec(x['c'])) for t in nl for x in S[t]); nb=sum(b.values())
    print('  kind of looped command:',{k:f'{v} ({v/len(L):.0%} vs {b[k]/nb:.0%} elsewhere)' for k,v in a.most_common()})
