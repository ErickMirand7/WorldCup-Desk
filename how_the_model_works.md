# Ability and Disorder: How the Model Works, End to End

The complete walk through the model, from the raw data sitting on disk to the championship numbers on the desk. Read top to bottom and you will see every decision the forecast makes and why it makes it. The math and code are here for the people who want them. The words around them should stand on their own.

Two ideas carry the whole project. **Ability**, which is who is actually better once you strip away reputation. And **disorder**, which is how short and noisy a tournament is, so the best team usually does not win. Hold those two and the rest follows.

---

## 0. The question we are actually answering

Not "who will win the World Cup." No model answers that. The real question is: **what is each team's probability of winning, and where does the betting market have those probabilities wrong?** A probability is a humble thing. It admits that the same tournament, run again, ends differently. The entire point of the model is to produce honest probabilities and then act on the gaps between them and the prices.

---

## 1. The pipeline at a glance

Data flows one direction, left to right, with no step reaching back to change an earlier one.

```
raw data  ->  ability (Elo)  ->  goals model (Poisson)  ->  one tournament
          ->  9,000 tournaments (Monte Carlo)  ->  probabilities
          ->  calibration (temperature)  ->  edges vs market  ->  the read
```

Everything below is that line, slowly. Each stage takes the stage before it as a fixed input.

---

## 2. The data, and the one rule that governs it

The model reads a flat folder of CSV files. Each does one job.

| File | What it carries | Where it is used |
|---|---|---|
| `elo_ratings_wc2026.csv` | Pre kickoff Elo for all 48 teams, snapshot dated 27 May 2026 | The ability seed |
| `wc2026_groups.csv` | The real 2026 draw, twelve groups of four | The bracket |
| `wc_results_martj42.csv` | Historical international results | Fitting the goals model, backtests |
| `eloratings.csv` | Historical Elo through time | Elo gap at the moment of each past match |
| `fifa_2026_squads-2.csv` | Squad height and age | Factor testing |
| `matches.csv`, `statsbomb_match_team_stats.csv`, `bookings.csv`, `substitutions.csv`, `player_defense.csv`, `penalty_kicks.csv` | Match and player detail | Factor exploration, the lead lag test, the heat test |
| bookmaker moneylines (in code) | Market prices for the title | The edge layer |

**The one rule: nothing from during the tournament is allowed to inform the forecast.** The Elo seed is frozen at 27 May 2026, before a ball is kicked. The goals model is fit only on past tournaments. This sounds obvious and it is the single most common way a sports model lies to itself, by quietly letting the future leak into the past. The snapshot date is the guard against that.

One unglamorous but necessary piece is name handling. "Türkiye" and "Turkey," "Côte d'Ivoire" and "Ivory Coast," "Korea Republic" and "South Korea" all have to resolve to one team. A normalizer and an alias map do that, and a resolver raises an error rather than guess if a name has no Elo, so a typo fails loudly instead of silently dropping a team.

```python
def norm(s):
    return unicodedata.normalize("NFKC", str(s)).replace("\xa0"," ").strip()

def resolve(team, elo):
    t = norm(team)
    for cand in (t, ALIAS.get(t, t)):
        if cand in elo: return elo[cand]
    for k in elo:
        if k.lower() == t.lower(): return elo[k]
    raise KeyError(f"no Elo for {team}")
```

---

## 3. Ability: the Elo seed

Elo is a running score. You gain points for beating good teams, lose them for losing to weak ones, and the swing scales with the gap between you. It is the cleanest results based measure of strength football has. The model loads one snapshot and treats it as the truth about ability going in.

```python
def load_elo_seed(data, snapshot="2026-05-27"):
    e = pd.read_csv(f"{data}/elo_ratings_wc2026.csv")
    e = e[e.snapshot_date == snapshot]
    return {norm(r.country): float(r.rating) for r in e.itertuples()}
```

Hosts get a fixed bump, because home advantage is real and measured:

```python
HOST_BONUS = 65
HOSTS = {"USA", "Mexico", "Canada"}
```

That is the entire set of beliefs the model carries in: a number per team, plus 65 Elo for the three hosts. When the desk shows Spain at 2165 and Morocco at 1822, that gap is not an opinion. It is the input. The favorite is the favorite because the results say so, which is also why the model is comfortable fading a team like Morocco that the official rankings rate far higher than its results do.

---

## 4. Fitting the goals model

Ability tells you who is better. It does not tell you the score. For that we need a rule that turns an Elo gap into expected goals, and that rule has to be learned from history, not invented.

The rule is a **Poisson regression** (a generalized linear model with a log link) of goals on the Elo difference at the time of each historical match. In plain terms: line up thousands of past internationals, for each one compute the Elo gap that existed before kickoff, and ask what scoreline that gap produced on average. The fit, in shape, is:

```python
# refit_goals_model(), in shape:
# y  = goals scored by a team in a historical match
# x  = (team Elo - opponent Elo) / 400, at match time
import statsmodels.api as sm
X = sm.add_constant(elo_gap_over_400)
model = sm.GLM(goals, X, family=sm.families.Poisson()).fit()
B0, B1 = model.params           # -> 0.178, 0.566
```

The two numbers it returns are frozen and never touched again:

```python
B0, B1 = 0.178, 0.566
```

What they mean:

- `B0 = 0.178` is the **baseline**. Two even teams have a zero gap, so each expects `exp(0.178)`, a little over 1.1 goals. That is the per team scoring level of a tight international.
- `B1 = 0.566` is the **slope**, how hard the Elo gap bends the scoreline. The wider the gap, the more lopsided the expected score.

Fitting on history and then freezing is what keeps the goals model honest. It never sees 2026 results, so it cannot bend itself to fit them.

---

## 5. The match engine

With `B0`, `B1`, and the host bonus fixed, one function turns any pairing into two expected goal rates, called lambda:

```python
def lams(a, c, R):
    dr = (R[a] + HOST_BONUS*(a in HOSTS)) - (R[c] + HOST_BONUS*(c in HOSTS))
    return np.exp(B0 + B1*dr/400), np.exp(B0 - B1*dr/400)
```

The stronger team's lambda goes up by `B1*dr/400` and the weaker team's goes down by the same amount, so the gap pushes the score apart symmetrically.

Expected goals are not goals, though. To get a result you **draw** from the Poisson distribution, the natural law for counts of rare independent events, which is what goals in 90 minutes are:

```python
la, lc = lams(a, c, R)
ga, gc = rng.poisson(la), rng.poisson(lc)
```

This is why Poisson and not a single win probability: it hands back real scorelines, including the draws that decide groups and the 1 to 0 results that send favorites home. Run the same match twice and you get 2 to 1 then 0 to 0. A single match says almost nothing. Many matches say a lot.

---

## 6. Playing the tournament once

A group is a round robin. Play all six matches, award points, break ties on goal difference then goals then Elo:

```python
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
```

One full tournament plays all twelve groups, picks the eight best third place teams, seeds the 32 team knockout bracket, and plays it down to one. Knockout matches use the same Poisson draw, with one addition: a level match goes to a shootout, modeled as a coin tilted by the Elo gap.

```python
la,lc = lams(a,c,R); ga,gc = rng.poisson(la), rng.poisson(lc)
if ga==gc:                                  # level: shootout as an Elo-tilted coin
    p = 1/(1+10**(-(R[a]-R[c])/400))
    nxt.append(a if rng.random()<p else c)
else:
    nxt.append(a if ga>gc else c)
```

That shootout line, `1/(1+10**(-(R[a]-R[c])/400))`, is the classic Elo win probability. Remember it, it is the doorway to the temperature section.

One honest note on the bracket. It is seeded by strength as a stand in for FIFA's exact slot template:

```python
# strength-order the 32, pair (i, 31-i). This collides top seeds early
# (Spain can meet Argentina in the round of 16), which is why the favorite
# is about 23 percent, not about 29 percent.
seed = (sorted(winners, key=lambda t: R[t], reverse=True)
        + sorted(runners, key=lambda t: R[t], reverse=True)
        + sorted(thirdq,  key=lambda t: R[t], reverse=True))[:32]
```

This makes strong teams meet sooner than the real draw might, which deliberately drags the favorite's number down. It is the conservative choice. The desk's draw column covers the part of the path we do know in advance, the group stage, using the real groups.

---

## 7. Monte Carlo: nine thousand Julys

### What it is

Monte Carlo is a plain idea with a casino name: when a system is too tangled for a formula, simulate it with the right weighted dice many times and count what happens. You do not derive the answer, you sample it.

### Why here

A bracket cannot be solved in closed form. Spain's title chance depends on who wins their group, which eight teams sneak through as third place, who they then meet, who survives the far side of the draw, every match feeding the next. Writing one equation means summing over every path the tournament could take, and there are astronomically many. So we sample paths instead of listing them. Play the tournament, record the winner, repeat.

```python
def simulate(groups, R, N=9000, seed=11):
    rng=np.random.default_rng(seed)
    champ=Counter()
    for _ in range(N):
        res=one_run(groups, R, rng)
        champ[res["champ"]]+=1
    return {t: 100*champ[t]/N for t in champ}    # championship probability, in %
```

### The math

A team's estimated probability is just the fraction of tournaments it won:

```
p_hat = (tournaments won) / N
```

By the law of large numbers this converges on the true value as `N` grows. The wobble, the Monte Carlo standard error, shrinks like:

```
standard error  ~  sqrt( p*(1-p) / N )
```

At `N = 9,000` and a favorite near 24 percent, that error is about 0.4 of a point. Enough to rank teams and price edges, cheap enough to rerun on a laptop. The fixed `seed = 11` means the same 9,000 tournaments come back every time, so the published numbers are not a lucky run.

### Reading the spread

With 9,000 outcomes you can measure how open the field is, using Shannon entropy, the standard measure of uncertainty:

```python
def shannon(counter, N):
    ps=np.array([v/N for v in counter.values()]); ps=ps[ps>0]
    return float(-np.sum(ps*np.log2(ps)))
```

This field comes out near **3.96 bits**, and `2**3.96` is close to **16 effective contenders**. In plain words: even with a clear favorite, the tournament behaves like a coin toss among roughly sixteen teams. That single number is the thesis. A World Cup is too short to reliably crown the best team.

---

## 8. Did we earn the model? Validation

A model that fits the past is worthless if it cannot predict a tournament it has never seen. So before trusting any factor, we put it through a gauntlet.

- **Leave one tournament out.** Hide an entire World Cup, fit on the rest, predict the hidden one. Repeat for each. This is the only test that mimics the real task, forecasting a tournament the model has not touched.
- **Ranked probability score (RPS).** The scoring rule for ranked outcomes. It rewards probabilities that are both confident and correct and punishes confident and wrong. Lower is better. RPS, measured out of sample, is the judge.
- **Permutation calibrated skill gate.** The hard question. Shuffle a factor's values at random and see how much "skill" pure noise can fake. A real factor has to beat its own shuffled ghost. If it cannot, it was decoration.

The result of running every candidate through this gauntlet is the reason the model is small: only **Elo** clears it as a stable, out of sample predictor. That finding is not a shortcut. It is the conclusion of the validation, and it is what licenses the lean design in sections 3 through 7.

---

## 9. What we tried and dropped

The model is small because the bigger versions failed the gauntlet above. This is the work that keeps the rest from being a story we told ourselves.

**Lead and lag (momentum).** The idea that form carries: back a hot team early. Tested directly through autocorrelation of performance and lag terms for emerging sides. Momentum autocorrelation came in around **+0.002**, which is nothing, and the lag term around **−0.083**, small and if anything the wrong sign. The reason is clean: by the time form shows up, Elo has already absorbed it, because winning is what moves Elo. A separate momentum factor double counts and adds noise.

**Squad height, venue heat, GDP, population, squad age.** Each tested with leave one tournament out and the permutation gate. Height, heat, GDP, and population added nothing once ability was present. Squad age was faintly detectable and then destabilizing, helping in sample and hurting out of sample, the fingerprint of overfitting. The reason repeats: these are either already inside ability (a wealthy, populous footballing nation posts results, which is to say a high Elo) or they are noise dressed as signal. Adding them raised variance and worsened out of sample RPS. A smaller model that survives validation beats a bigger one that flatters it.

The heat factor deserves a flag, because it is where the project began and it sets up the next section.

---

## 10. Backtests

Validation proves the factors are real. Backtests prove the assembled model behaves sanely on history.

**Champion backtest, 1998 to 2022.** Run the full model on the last seven World Cups. The eventual champion landed in the model's **top 8 every time**, and the model gave the eventual champion an average of about **14.5 percent**, against **3.1 percent** for a blind one in thirty two guess. At the same time the pre tournament favorite actually won only **2 of those 7**. Both facts matter together. The model reliably finds the contenders, and it never pretends the favorite is safe, because history says the favorite usually is not.

**Calibration across editions.** Checking predicted win rates against actual outcomes across tournaments is what surfaced the one real flaw, the overconfidence at the very top, which the next section fixes.

---

## 11. Calibration and temperature

This is the heart of the project, so it gets the most room.

### The flaw: the favorite is not as safe as Elo thinks

Turned straight into a win probability, raw Elo is overconfident at the top. Checked against history, the model expected heavy favorites to win about **93 percent** of the time. They actually won about **76 percent**. Mean absolute calibration error sat near **0.065**. This is not Elo breaking, it is tournament football: a single match is short, and the better team loses more often than its rating says it should.

### Where the fix came from: a heat hypothesis that died

The first version of this project was about literal heat. The hypothesis: playing in heat far above your home climate suppresses performance, and the market underprices it. Clean idea, clean test, and it failed. The borderline effect we thought we saw above 28 degrees Celsius dissolved the moment we tested it at the match level rather than the tournament level. We killed it.

But the word stuck, because the thing we were circling was never weather. It was disorder. A tournament can run hot or cold in a sense that has nothing to do with the pitch, and physics already had the right vocabulary one field over.

### What Boltzmann is, in one breath

In statistical mechanics, a system can occupy many states, each with an energy, and the **Boltzmann distribution** says the probability of a state falls off exponentially with its energy, scaled by a temperature `T`:

```
P(state)  ~  exp( -Energy / (k * T) )
```

Temperature is the disorder knob. Cold (`T` low) and the system collapses into its lowest energy state: order, the favorite always wins. Hot (`T` high) and energy differences stop mattering, every state becomes about equally likely: noise, a coin toss. It is the most reused idea in physics and it is really just a precise way of saying "how much does being better actually matter right now."

### The connection that makes it click

Look again at the Elo win probability from the shootout code:

```
P(A beats B)  =  1 / (1 + 10^(-(R_A - R_B)/400))
```

That is a **two state Boltzmann distribution**. Two outcomes, A wins or B wins. The Elo gap plays the role of the energy difference. The constant 400 sets an implicit temperature of one. The logistic curve every Elo user takes for granted is, mathematically, the same softmax physics uses to fill energy states.

So make the hidden temperature a dial:

```
P(A beats B)  =  1 / (1 + 10^(-(R_A - R_B)/(400 * T)))
```

In code, temperature enters the goals model and the shootout the same way, by dividing the Elo gap:

```python
def lams_T(a, c, R, T=1.0):
    dr = (R[a] + HOST_BONUS*(a in HOSTS)) - (R[c] + HOST_BONUS*(c in HOSTS))
    return np.exp(B0 + B1*(dr/T)/400), np.exp(B0 - B1*(dr/T)/400)

# level knockout, temperature-aware shootout:
p = 1/(1 + 10**(-(R[a]-R[b])/(400*T)))
```

What `T` does to a match:

- `T = 1` is standard Elo, the model as published.
- `T > 1` (hot) shrinks the effective gap. Favorites melt toward a coin flip, upsets become common.
- `T < 1` (cold) stretches the gap. The stronger side wins almost every time, the bracket goes chalk.

A match is one sample from this distribution. When Elo "breaks down," when Saudi Arabia beats Argentina, that is not the model failing. That is the system not sitting in its ground state, which any positive temperature guarantees happens at some rate. Temperature is the honest name for the fact that 90 minutes is a noisy measurement of a 2165 versus 1822 gap.

### One knob, two jobs

Section 11 found that real tournaments run hotter than raw Elo predicts: favorites win 76 percent when the cold formula says 93. That is a calibration problem with a one parameter fix. Raise the effective temperature until the model's favorite win rate matches history, and the overconfidence is gone. Temperature is not a fudge bolted on afterward, it is the knob the calibration data was pointing at all along.

And because it is one clean parameter, it does double duty. The same `T` that calibrates the simulation is the chaos slider on the desk. Sweep it from cold to hot, rerun the 9,000 tournaments at each setting, and watch the championship probabilities spread: Spain's number bleeds away, entropy climbs, the dark horses lift off the floor. The slider is not a toy. It is the model's own temperature, exposed as a control, so you can decide how hot you think this particular July will run.

That is the title. Ability sets where each team starts. Temperature sets how much that start survives contact with a tournament. Ability and disorder.

---

## 12. From probability to position: the market layer

A probability is only actionable next to a price. The market quotes title odds as American moneylines, which convert to an implied probability and then to an edge against the model.

```python
def vegas(champ):
    odds={"Spain":450,"France":470,"Argentina":1000,"England":650,"Brazil":850,
          "Portugal":850,"Germany":1200,"Netherlands":2000,"Colombia":4000,"USA":6000}
    return {t:{"market":round(10000/(odds[t]+100),1),
               "model":round(champ.get(t,0),1),
               "edge":round(champ.get(t,0)-10000/(odds[t]+100),1)} for t in odds}
```

For a positive moneyline, implied probability is `10000/(odds+100)`. Spain at +450 implies about 18.2 percent, Argentina at +1000 implies about 9.1 percent. Two things to know:

- These implied numbers include the **vig**, the bookmaker's margin, so across all teams they sum to more than 100 percent. The market is tilted house ward by construction.
- **Edge = model minus market.** Positive edge means the model thinks a team is underpriced.

The decision framework reads straight off the edge:

- **BUY** where the model sits well above the price. Argentina is the headline, near 15 percent in the model against about 9 percent implied. Colombia is a smaller buy.
- **FADE** where the model sits well below the price. France, England, and Brazil, where the market pays for reputation and attacking names the results do not back, and Germany.
- **HOLD** where the two roughly agree. Spain, where the model likes the team but the price is close to fair.

This is the layer that turns a forecast into a position, and it is why the desk frames everything as BUY, HOLD, FADE rather than simply listing probabilities.

---

## 13. How much to trust a number: fragility

A probability can be solid or it can be a knife edge that flips with a tiny change in the inputs. To tell them apart, we jiggle the Elo ratings with random noise and re run, then measure how much each team's number moves.

```python
def fragility(groups, R, K=18, Nw=1100, seed=3):
    rng=np.random.default_rng(seed); teams=list(R)
    cols={t:[] for tt in groups.values() for t in tt}
    for _ in range(K):
        pert={t:R[t]+rng.normal(0,40) for t in teams}   # nudge every Elo by noise
        c=Counter()
        for _ in range(Nw): c[one_run(groups,pert,rng)["champ"]]+=1
        for t in cols: cols[t].append(100*c[t]/Nw)
    return {t:(float(np.std(v)/np.mean(v)) if np.mean(v)>0.5 else None) for t,v in cols.items()}
```

Each team gets a coefficient of variation, the spread of its probability divided by its average. A **low** value means the number is structural, it survives small errors in the exact rating, trust it. A **high** value means the number is fragile, it hangs on the precise Elo, treat it with caution. This is the difference between a probability you can bet and one that is an artifact of a single decimal place.

---

## 14. The output

Putting it all together, the headline of the forecast:

- A clear favorite, Spain, near the low to mid 20s in percent, on top ability and the softest group draw.
- A deep field behind it, with Argentina, France, England, Portugal, Colombia, and Brazil all live.
- Entropy near 3.96 bits, about 16 effective contenders, the field is wide open.
- The favorite reliably found by the model in backtests, and reliably failing to win most of the time, both true at once.
- A clear position list: BUY Argentina, lean buy Colombia, FADE France, England, Brazil, Germany, HOLD Spain.

The desk is just these outputs made interactive. Ability and draw explain where a team starts. The chaos slider is the temperature from section 11. Price, fair, and edge are the market layer from section 12. Entropy is the openness from section 7. Every panel traces back to a stage in this document.

---

## 15. Reproducibility and limitations

**To reproduce.** Goals model `B0 = 0.178`, `B1 = 0.566`, fit once on historical results and frozen. Host bonus `+65` for USA, Mexico, Canada. Ability seed from the 27 May 2026 Elo snapshot, pre kickoff. Simulation `N = 9,000`, `seed = 11`, full 48 team bracket. Field openness about 3.96 bits. Validation by leave one tournament out and a permutation calibrated skill gate, where only Elo clears.

**Limitations, stated plainly.**

- The knockout bracket is strength seeded, a conservative stand in for FIFA's exact slot template, which lowers the favorite's number.
- The model knows ability, not news. A key injury or a manager change after 27 May is invisible to it until it shows up in results, which it cannot, because the seed is frozen.
- Goals are modeled as two independent Poisson draws. Real matches have some score correlation the model does not capture, a known and small simplification.
- Probabilities are not promises. A 24 percent favorite loses about three times out of four, and that is the model working, not failing.

Every number on the desk traces back to these lines. Change the seed and you get a slightly different run inside the Monte Carlo error band. Change the temperature and you get a different July. Nothing else moves without a reason you can point to.
