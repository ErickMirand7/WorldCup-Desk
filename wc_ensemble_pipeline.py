#!/usr/bin/env python3
"""
World Cup Ensemble - single-file reproduction pipeline.
Reproduces the published paper numbers (Spain ~23.3%, entropy ~3.96 bits).

Reads a FLAT directory of CSVs (default: current dir). Required:
  elo_ratings_wc2026.csv   (use snapshot 2026-05-27, pre-kickoff integrity)
  wc2026_groups.csv        (the REAL draw; NOT groups_2026.csv)
  wc_results_martj42.csv   (optional: only if refitting the goals model)
  eloratings.csv           (optional: only if refitting the goals model)

Run:  python wc_ensemble_pipeline.py --data .   [--figures]
"""
import argparse, json, unicodedata
import numpy as np, pandas as pd
from collections import Counter
from scipy.stats import poisson

# ---- calibrated goals model (matched Elo scale). See refit_goals_model() to rederive.
B0, B1 = 0.178, 0.566
HOST_BONUS = 65
HOSTS = {"USA", "Mexico", "Canada"}
ALIAS = {"USA":"United States","Korea Republic":"South Korea","IR Iran":"Iran",
         "Türkiye":"Turkey","Côte d'Ivoire":"Ivory Coast","Cabo Verde":"Cape Verde",
         "Congo DR":"DR Congo","Democratic Republic of Congo":"DR Congo","Czech Republic":"Czechia"}

def norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace("\xa0"," ").strip()

def load_elo_seed(data, snapshot="2026-05-27"):
    e = pd.read_csv(f"{data}/elo_ratings_wc2026.csv")
    e = e[e.snapshot_date == snapshot]
    return {norm(r.country): float(r.rating) for r in e.itertuples()}

def load_groups(data):
    g = pd.read_csv(f"{data}/wc2026_groups.csv")
    return {gn: [norm(t) for t in sub.team] for gn, sub in g.groupby("group")}

def resolve(team, elo):
    t = norm(team)
    for cand in (t, ALIAS.get(t, t)):
        if cand in elo: return elo[cand]
    for k in elo:                                  # last-resort exact-ci match
        if k.lower() == t.lower(): return elo[k]
    raise KeyError(f"no Elo for {team}")

def lams(a, c, R):
    dr = (R[a] + HOST_BONUS*(a in HOSTS)) - (R[c] + HOST_BONUS*(c in HOSTS))
    return np.exp(B0 + B1*dr/400), np.exp(B0 - B1*dr/400)

def play_group(teams, R, rng):
    pts={t:0 for t in teams}; gd={t:0 for t in teams}; gf={t:0 for t in teams}
    for i in range(4):
        for j in range(i+1,4):
            a,c=teams[i],teams[j]; la,lc=lams(a,c,R)
            ga,gc=rng.poisson(la),rng.poisson(lc)
            if ga>gc: pts[a]+=3
            elif gc>ga: pts[c]+=3
            else: pts[a]+=1; pts[c]+=1
            gf[a]+=ga; gf[c]+=gc; gd[a]+=ga-gc; gd[c]+=gc-ga
    return sorted(teams, key=lambda t:(pts[t],gd[t],gf[t],R[t]), reverse=True), pts, gd, gf

def one_run(groups, R, rng, track_spain=False):
    qual={}; thirds=[]; place={}
    for gn,teams in groups.items():
        rk,pts,gd,gf = play_group(teams, R, rng)
        qual[gn]=rk
        for p,t in enumerate(rk): place[t]=p+1
        thirds.append((rk[2], pts[rk[2]], gd[rk[2]], gf[rk[2]]))
    best8 = set(t for t,*_ in sorted(thirds, key=lambda x:(x[1],x[2],x[3],R[x[0]]), reverse=True)[:8])
    winners=[qual[g][0] for g in groups]; runners=[qual[g][1] for g in groups]
    thirdq=[qual[g][2] for g in groups if qual[g][2] in best8]
    # PAPER BRACKET: strength-order the 32, pair (i, 31-i), then pair adjacent winners.
    # This collides top seeds early (Spain can meet Argentina in R16), which is why the
    # favourite is ~23% not ~29%. It is a stand-in for the official FIFA slot template.
    seed = (sorted(winners,key=lambda t:R[t],reverse=True)
            + sorted(runners,key=lambda t:R[t],reverse=True)
            + sorted(thirdq,key=lambda t:R[t],reverse=True))[:32]
    reached={t:1 for t in seed}
    cur=[(seed[i], seed[31-i]) for i in range(16)]; rnd=0
    spain_opp={}
    while True:
        nxt=[]
        for a,c in cur:
            if track_spain:
                if a=="Spain": spain_opp[rnd]=c
                elif c=="Spain": spain_opp[rnd]=a
            la,lc=lams(a,c,R); ga,gc=rng.poisson(la),rng.poisson(lc)
            if ga==gc:                               # level: shootout (Elo-tilted coin)
                p=1/(1+10**(-(R[a]-R[c])/400)); nxt.append(a if rng.random()<p else c)
            else: nxt.append(a if ga>gc else c)
        rnd+=1
        for t in nxt: reached[t]=rnd+1
        if len(nxt)==1:
            return dict(place=place, qual=qual, seed=seed, reached=reached,
                        champ=nxt[0], spain_opp=spain_opp)
        cur=[(nxt[i],nxt[i+1]) for i in range(0,len(nxt),2)]

def shannon(counter, N):
    ps=np.array([v/N for v in counter.values()]); ps=ps[ps>0]
    return float(-np.sum(ps*np.log2(ps)))

def simulate(groups, R, N=9000, seed=11):
    rng=np.random.default_rng(seed)
    teams=[t for tt in groups.values() for t in tt]
    champ=Counter(); P1={t:0 for t in teams}; ADV={t:0 for t in teams}
    rounds={t:np.zeros(6) for t in teams}; favfail={g:0 for g in groups}; wbg={g:Counter() for g in groups}
    for _ in range(N):
        res=one_run(groups,R,rng)
        champ[res["champ"]]+=1
        for gn,tt in groups.items():
            wbg[gn][res["qual"][gn][0]]+=1
            if max(tt,key=lambda t:R[t])!=res["qual"][gn][0]: favfail[gn]+=1
            for t in tt:
                if res["place"][t]==1: P1[t]+=1
                if t in res["seed"]: ADV[t]+=1
        for t,rr in res["reached"].items():
            for k in range(rr): rounds[t][k]+=1
    return dict(
        champ={t:100*champ[t]/N for t in teams},
        win_group={t:100*P1[t]/N for t in teams},
        advance={t:100*ADV[t]/N for t in teams},
        rounds={t:list(rounds[t]/N) for t in teams},
        upset={g:favfail[g]/N for g in groups},
        entropy_bits=shannon(champ,N), effective_contenders=2**shannon(champ,N),
        group_entropy={g:shannon(wbg[g],N) for g in groups}, N=N)

def fragility(groups, R, K=18, Nw=1100, seed=3):
    rng=np.random.default_rng(seed); teams=list(R)
    cols={t:[] for tt in groups.values() for t in tt}
    for _ in range(K):
        pert={t:R[t]+rng.normal(0,40) for t in teams}
        c=Counter()
        for _ in range(Nw): c[one_run(groups,pert,rng)["champ"]]+=1
        for t in cols: cols[t].append(100*c[t]/Nw)
    return {t:(float(np.std(v)/np.mean(v)) if np.mean(v)>0.5 else None) for t,v in cols.items()}

def vegas(champ):
    odds={"Spain":450,"France":470,"Argentina":1000,"England":650,"Brazil":850,
          "Portugal":850,"Germany":1200,"Netherlands":2000,"Colombia":4000,"USA":6000}
    return {t:{"market":round(10000/(odds[t]+100),1),"model":round(champ.get(t,0),1),
               "edge":round(champ.get(t,0)-10000/(odds[t]+100),1)} for t in odds}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",default="."); ap.add_argument("--N",type=int,default=9000)
    ap.add_argument("--out",default="results.json"); ap.add_argument("--figures",action="store_true")
    a=ap.parse_args()
    elo=load_elo_seed(a.data); groups=load_groups(a.data)
    R={t:resolve(t,elo) for tt in groups.values() for t in tt}
    res=simulate(groups,R,N=a.N); res["fragility"]=fragility(groups,R); res["vegas"]=vegas(res["champ"])
    order=sorted(res["champ"],key=lambda t:res["champ"][t],reverse=True)
    print("=== CHAMPION (top 12) ===")
    for t in order[:12]: print(f"  {t:<14}{res['champ'][t]:5.1f}%")
    print(f"\nentropy {res['entropy_bits']:.2f} bits  |  effective contenders {res['effective_contenders']:.1f}")
    print("\n=== VEGAS edges ===")
    for t,v in sorted(res["vegas"].items(),key=lambda kv:-kv[1]["edge"]):
        print(f"  {t:<12} mkt {v['market']:4.1f}  model {v['model']:4.1f}  edge {v['edge']:+.1f}")
    json.dump(res,open(a.out,"w"),indent=1); print(f"\nsaved {a.out}")
    if a.figures:
        try: import make_figures; make_figures.build(res,R,groups,a.data)
        except Exception as e: print("figures skipped:",e)

if __name__=="__main__": main()
