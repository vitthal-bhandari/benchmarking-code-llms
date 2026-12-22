#!/usr/bin/env python3
"""Counts three harness problems (Dec 21 2026, report.md "Failure analysis of 662057"): /tmp files that vanish between
commands, patches lost because the model staged them, and runs that end with nothing submitted. Read from the commands
and outputs, so approximate.   python3 scripts/analyze_harness_gaps.py runs/<run> [runs/<run> ...]
"""
import json,glob,re,sys,collections
RUNS=sys.argv[1:]; sys.argv=['x']
import analyze_v21 as A
NOF=re.compile(r"No such file or directory|can't open file|cannot access")
TMP=re.compile(r"/tmp/[\w./-]+")
for d in RUNS:
  if d:
    d=d.rstrip('/')
    pr=json.load(open(d+'/preds.json')); n=0; c=collections.Counter(); ex=collections.defaultdict(list)
    for f in glob.glob(d+'/*/raw_messages.json'):
        t=f.split('/')[-2]; n+=1
        s=A.steps_of(json.load(open(f))['instance_messages']); mt=json.load(open(f.replace('raw_messages','memory_trace')))
        empty=not (pr.get(t,{}).get('model_patch') or '').strip()
        made=set(); lost=0; first=None; ok_reuse=0
        for i,x in enumerate(s):
            bad=NOF.search(x['out'])
            used=set(TMP.findall(x['cmd']))
            if bad:
                hit=[p for p in used if any(p==m or p.startswith(m+'/') or m.startswith(p+'/') for m in made) and p in x['out']]
                if hit and not re.search(r'rm -|mkdir|cat >',x['cmd']): lost+=1; first=first or i+1
            elif used & made and not re.search(r'cat >|mkdir|rm ',x['cmd']): ok_reuse+=1
            for m in re.findall(r"(?:>|mkdir -p|mkdir|tee|-O|cp \S+)\s*(/tmp/[\w./-]+)",x['cmd']): made.add(m.rstrip('/'))
        if made: c['made tmp']+=1
        if lost: c['tmp lost tasks']+=1; c['tmp lost steps']+=lost; ex['lost'].append((t,lost,first))
        c['tmp reuse ok steps']+=ok_reuse
        add=[i+1 for i,x in enumerate(s) if re.search(r'git add|git commit',x['cmd'])]
        if add: c['git add/commit']+=1; c['git add/commit & empty']+=empty; ex['add'].append((t,'empty' if empty else 'has patch'))
        if mt.get('submit_via') is None: c['via None']+=1; ex['none'].append(t)
        if re.search(r'git stash(?! pop| list| show| drop)',' '.join(x['cmd'] for x in s)): c['stash']+=1; c['stash & empty']+=empty
    print('\n',d.split('/')[-1],'n',n,dict(c)); 
    if '128k' in d: print('   lost',ex['lost'][:12],'\n   add',ex['add'],'\n   none',ex['none'])
