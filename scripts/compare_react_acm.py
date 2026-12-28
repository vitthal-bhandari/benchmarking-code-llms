"""ReAct vs untrained ACM over the four runs per arm of Dec 22-23 2026. Run from the repo root."""
import sys,random,itertools,json
sys.path.insert(0,"scripts")
from make_update_figs import one,P,ROOT
from multiprocessing import Pool
T=(ROOT/"configs/verified_strat_100.txt").read_text().split()
R=[("-rs-ss-hf",s,676149+s) for s in(1,2,3)]+[("-rs-ss-hf-tr-ed",1,680340)]
def ci(d,B=10000):
    g=random.Random(0); m=sorted(sum(g.choices(d,k=len(d)))/len(d) for _ in range(B)); return m[250],m[9749]
if __name__=="__main__":
    X={}
    with Pool(8) as p:
        for a,q in(("ReAct","none"),("ACM","acm")):
            for i,(f,s,j) in enumerate(R): X[a,i]=p.map(one,[(f"{P}{f}_{q}_s{s}_tillicum_{j}",t) for t in T],chunksize=20)
    M={"pass %":lambda r:100*r["ok"],"calls":lambda r:r["calls"],"peak K":lambda r:r["peak"]/1000,"loop %":lambda r:100*r["loop"],"over 62K %":lambda r:100*(r["peak"]>62259),"over 115K %":lambda r:100*(r["peak"]>=115000),"used manage %":lambda r:100*(r["mc"]>0)}
    for name,idx in(("four runs",(0,1,2,3)),("final setup",(3,))):
        print("==",name)
        for k,f in M.items():
            v={a:[sum(f(X[a,i][n]) for i in idx)/len(idx) for n in range(100)] for a in("ReAct","ACM")}
            d=[y-x for x,y in zip(v["ReAct"],v["ACM"])]; c=[ci(v["ReAct"]),ci(v["ACM"]),ci(d)]
            print(f"{k:14s} ReAct {sum(v['ReAct'])/100:6.1f} ({c[0][0]:.1f} to {c[0][1]:.1f})  ACM {sum(v['ACM'])/100:6.1f} ({c[1][0]:.1f} to {c[1][1]:.1f})  ACM-ReAct {sum(d)/100:+.1f} ({c[2][0]:+.1f} to {c[2][1]:+.1f})")
    dis=lambda p,q:sum(x["ok"]!=y["ok"] for x,y in zip(p,q))
    same=[dis(X[a,i],X[a,j]) for a in("ReAct","ACM") for i,j in itertools.combinations(range(3),2)]
    cross=[dis(X["ReAct",i],X["ACM",j]) for i in range(3) for j in range(3)]
    print("tasks that flip: same method",same,sum(same)/6," ReAct vs ACM",cross,sum(cross)/9)
    for lo,hi in((0,62.259),(62.259,999)):
        r=[x for v in X.values() for x in v if lo*1000<=x["peak"]<hi*1000]; print(f"peak {lo}-{hi}K: runs {len(r)} solved {sum(x['ok'] for x in r)}")
