# The Temperature of a Tournament

*A Monte Carlo forecast of the 2026 World Cup, and why the best team probably will not win.*

![Header](image.png)

By: Erick Miranda

## Abstract

While this isn't peer reviewed or anything, I am going to format it as an academic study for fun, since the thing it is built from is a research style paper I linked above. My goal was to forecast the 2026 World Cup using public data. I fed that into a Monte Carlo simulation of the real 2026 draw, ran the tournament nine thousand times, and read off every probability. Spain finishes on top at about 23 percent, Argentina looks underpriced against the betting market, and the field stays open enough that roughly 16 of the 48 teams are realistically alive.

I made a trading desk that outlines the findings of this paper. I used Claude to help me make it and it looks pretty cool. If you are betting on the World Cup I hope this can help. My model says Argentina is the best value pick (even though I kind of hate that), as well as Colombia. After opening week, I think Portugal and Brazil are overhyped. I think England, France, Germany, and Argentina look about as expected. Qatar and Ivory Coast I think are real dark horses that can make a Cinderella run, as well as Morocco and DR Congo.

> Embed: https://erickmirand7.github.io/WorldCup-Desk/

## Introduction

My motivation is that I was bored waiting for my new job to start, and the "Winners Stays" commercial makes me feel like a kid every time it comes on. So, having way too much time on my hands and maybe wanting to do something with it, I figured I would try to predict a winner.

> Video: https://youtu.be/eGUor824a74?si=uTu-EqCj7xO3nPz5

I decided recently to try something new in the spirit of the World Cup. I wanted to predict a winner and see if I could find something the Vegas betting odds may be missing. Every time I see the "Winners Stays" commercial, it is like something primal awakens inside of me.

Anyways, because of this I decided to have a little fun and try to find a hidden factor that affects winning the most, or maybe a hidden player who will become the next Mbappe or Enzo. I wanted to see if I could predict the World Cup with just math.

## Methodology

To make this possible and reproducible, I documented my steps gathering the data and the pipeline I made to create this forecast. After a lot of literature review (which I cited at the end) I came up with my main sources: Kaggle and GitHub. These had the best CSVs and were easy to obtain. I started by thinking of every factor that makes a winner, like historical goals, economic advantage, red cards, averages of sizes, and other things I could trend. So I had to figure out which tables I wanted to make and pull from. It was a lot of back and forth on Claude and ChatGPT cleaning these tables and turning them into a pipeline. Because I pulled from so many different CSVs across the Kaggle and GitHub deposits, things like dates written five different ways, and the same country listed as "Korea Republic" in one file and "South Korea" in another, merged the tables incorrectly.

In my first run, the Women's World Cup was sitting inside a file I assumed was men's only, so I attached it to the wrong ratings until I noticed the numbers looked wrong. Cleaning the files was annoying, and I am very happy I live in this time period.

![Concept of the data pipeline](concept_data_pipeline.png)

Once that was done, I outlined how I wanted to use this data to make a World Cup prediction. In my full paper review of this I went more in depth, but essentially, I picked the main factors that affect winning (Elo plus others) to create the base for a model. That then helped with building a simulation of the tournament, all the insights, and how it compares to the market odds.

![The pipeline](fig_pipeline.png)

Data Sources (I will link a folder with all the CSVs and files):

- jfjelstul/worldcup, the Fjelstul World Cup Database: tournament history, 1930 to 2026 (WorldCups.csv).
- martj42/international_results: every international result, 1872 to present, the match record the Elo is read from.
- 2026 FIFA World Cup, Historical Elo Ratings (Kaggle): the pre-kickoff Elo seed.
- statsbomb/open-data: event-level match and player data, squads, penalties, and cards.

## The Model

I needed to model how likely something was, so a probability distribution. I knew I needed something that counts whole numbers like goals over a fixed period. So I chose a Poisson distribution. I got the idea from a Dixon and Coles paper that is pretty old but really intuitive, and something I knew from my past statistics classes.

> PDF: https://www.ajbuckeconbikesail.net/wkpapers/Airports/MVPoisson/soccer_betting.pdf

Governing Equation:

$$
P(g = k) = \frac{\lambda^{k} e^{-\lambda}}{k!}
$$

- **P(g = k)** is the probability that a team's goals (g) land on a specific number (k).
- **λ (lambda)** is the team's expected goals for that match, the parameter that sets the whole distribution.
- **k** is the specific goal count being evaluated.
- **e** is Euler's number.
- **k!** is k factorial, which keeps the probabilities scaled so they add up to 1.

The Poisson distribution itself (Siméon Poisson, 1837) is the standard law for counting rare, roughly independent events in a fixed window, which is a fair description of goals in 90 minutes. Modeling football scores this way goes back to Maher in 1982.

![Poisson scoreline distribution](image.png)

Using this as a base, a Python script pulls each team's strength from the historical match record (their Elo, since that has memory) along with squad data, and returns an expected-goals number for both sides. That expected-goals number, called lambda, is not a guess. It comes from a Poisson regression of historical goals on the Elo gap between the two teams, fit once and then frozen. Writing the rating gap as Δr (defined in the next section) and the two fitted constants β0 and β1:

$$
\lambda_{\text{team}} = \exp\left(\beta_0 + \beta_1 \cdot \frac{\Delta r}{400}\right), \quad \lambda_{\text{opp}} = \exp\left(\beta_0 - \beta_1 \cdot \frac{\Delta r}{400}\right)
$$

with β0 = 0.178 and β1 = 0.566. The log shape is a generalized linear model (Nelder and Wedderburn, 1972), which keeps goals positive and makes the rating gap push the two scores apart symmetrically. This is the bridge of the whole model: Elo sets the gap, the gap sets lambda, lambda feeds the Poisson above. From there I can build the rest, but first I needed to find which factors affect goal scoring the most. In the report I made, I have more code snippets of the files I used.

> PDF: https://jhanley.biostat.mcgill.ca/bios601/Likelihood/NelderWedderburn1972.pdf

```python
import numpy as np
from scipy.stats import poisson

# The equation
def goal_prob(k, lam):
    return poisson.pmf(k, lam)

# How the simulation runs
B0, B1, HOST_BONUS = 0.178, 0.566, 65
HOSTS = {"USA", "Mexico", "Canada"}

def expected_goals(a, c, R):
    dr = (R[a] + HOST_BONUS*(a in HOSTS)) - (R[c] + HOST_BONUS*(c in HOSTS))
    return np.exp(B0 + B1*dr/400), np.exp(B0 - B1*dr/400)   # lambda_a, lambda_c

rng = np.random.default_rng(11)
la, lc = expected_goals("Spain", "Morocco", R)
ga, gc = rng.poisson(la), rng.poisson(lc)
```

## The Factor Selection

Once I had a starting point, I had to look at factors for the distribution. I wanted to give every team a strength rating so I could simulate all the matches. For that rating I chose Elo, the same system developed for chess. I started with Elo because it has memory and absorbs a lot about a team while avoiding redundancy. It is built on results: who beat whom, by what margin, and when. It also updates recursively, which is where the memory comes from. Every match adjusts the rating built by every match before it, so a team's number at kickoff is the output of its entire competitive history, weighted towards match day. That is why I made it the foundation of my model. Before testing any other predictor, I wanted the one variable that looks only at raw, demonstrated ability, and then to see whether anything else could improve on it. Kind of like a control variable.

### Elo

Every international result since 1872 updates each team's score. Winning a match transfers points from the loser, and the size of the transfer scales with how unexpected the result was. This is Arpad Elo's system, built for chess and published in 1978, borrowed whole. Each rating is nudged toward the result by a learning rate K (I use 20), and that recursive nudging is where the memory comes from.

```python
def update_elo(r_w, r_l, k=20):
    e_w = 1 / (1 + 10 ** ((r_l - r_w) / 400))
    r_w_new = r_w + k * (1 - e_w)
    r_l_new = r_l + k * (0 - (1 - e_w))
    return round(r_w_new, 1), round(r_l_new, 1)
```

The expected score for a team, the part that drives everything downstream, is just the logistic of the rating gap:

$$
E = \frac{1}{1 + 10^{(R_{\text{opp}} - R)/400}}
$$

That divisor of 400 is a convention, not a law. It only sets a 400-point gap to mean ten-to-one odds. Hold that thought, because freeing it is the whole trick in the temperature section.

### Other Factors

I wanted to see if anything besides Elo influences football matches. I thought of heat first, because this is the first World Cup played across such a large land mass. I wondered whether a match in Mexico versus one in Canada would create unfair advantages or change outcomes. I also considered wealth and age, because I thought they might be hidden influences people were not talking about.

- **Venue heat**: extreme temperatures might fatigue squads (because of a really cool paper I read, and also the Democratic Republic of Congo national team is training in Houston and has the worst heat disadvantage, LOL).
- **National wealth**: better academies, facilities, and preparation.
- **Average squad age**: too young might mean inexperience, too old might mean decline.
- **League concentration**: English versus Spanish styles of play and their influence on a team.
- **Average squad height**: taller sides might win more aerial duels and set pieces.

The two I was most interested in were heat and league concentration. I wondered whether the number of a country's players in the Premier League or Serie A would make a team weaker against certain opponents. There is more work to do on both, but I wanted to keep the scope small and the test fair.

## Testing the Factors

The method I used is leave-one-tournament-out cross-validation paired with a permutation null. For each candidate, the model is retrained with that factor added and then evaluated on entire tournaments it was never trained on. Two separate numbers come out of that, and they are easy to confuse, so I want to be precise. The first is the ranked probability score (RPS), the forecast-quality metric, where lower means a sharper, better-calibrated forecast. The second is a permutation p-value: I shuffle the factor's values at random many times and ask how often pure noise reproduces the RPS improvement the real factor gave. A factor only counts if that p-value clears the usual bar, below 0.05. Games within one tournament share teams, venues, and conditions, and the Elo ratings are built from the surrounding matches, so removing a whole tournament keeps the test honest instead of letting the model peek at correlated matches.

![Factor confidence intervals](fig_factor_ci.png)

In data science a core idea is that a predictive model is judged by how it performs on data it has not seen, not the data used to build it, which is the entire reason data science holds observations back rather than fitting and scoring on the same set. For this problem that means withholding a whole tournament at a time: matches within one are not independent, and the Elo ratings are drawn from neighboring games, so partitioning matches at random would leak correlated observations across the train and test boundary and inflate the apparent skill of whatever factor I am testing.

![Train and test split](image.png)

Originally I considered k-fold or a bootstrap, and if I had many more candidate factors or a much larger, cleaner dataset, a heavier model-selection approach would be worth the complexity. For six factors and a sample this size, this simple method is enough. If I repeat this, trying a different sampling technique would be a good way to compare results and test the model's validity.

An unfortunate roadblock was that I could not test most of these factors as fairly as I tested Elo. Squad data like height and age only exists for two or three recent tournaments, because before 2018 it gets much harder to find clean rosters and build averages. For Elo I had 22 World Cups to validate against, and for the squad factors I had two. So the verdicts on those are softer than the verdict on Elo.

But when I looked at the trend over the years, the thing I noticed was stability. As shown below, the average height and age of World Cup squads have been close to flat across 2018, 2022, and 2026, height around 182.5 cm and age around 27.7 years. To test my idea that this stability would lead to no big net effect on my model, I synthesized 22 tournaments holding the squad profile at these stable values and re-ran the gate, and as expected the factor added almost nothing. While not definitive proof, it is good enough for this study.

Wealth, heat, and league concentration turned out to be duds too, and that is the part I find most interesting. They are not irrelevant to football. They are already inside Elo. A country that pours money into youth academies, prepares for a hot climate, or has an economy that sustains a deep football culture shows all of it on the pitch over time, which shows that Elo is not just built from the scoreboard. By the time I add those factors, Elo has already eaten them.

![Squad profile over time](fig_squad_time.png)

```python
import numpy as np

def permutation_test(factor_values, outcomes, model, n_permutations=1000):
    baseline_rps = model.score(factor_values, outcomes)
    null_dist = [
        model.score(np.random.permutation(factor_values), outcomes)
        for _ in range(n_permutations)
    ]
    p_value = np.mean(np.array(null_dist) <= baseline_rps)
    return p_value
```

## Elo Limits

One thing I noticed after all this testing is that no matter how you change the factors, Elo dominates the simulation.

After watching so many matches, and a few live results from this tournament as I wrote this up, I started to notice something. In games like Qatar's late equalizer and Ivory Coast's upset win, I do not think Elo matters as much in close or late games.

I kind of knew this from playing, too. Late in a match, when fouls start piling up because everyone is tired, skill differences matter a lot less. It is more a willpower competition to win, but that is really hard to measure.

I knew I needed a randomness factor in my model somewhere because of this. When this paper is done, I am going to focus on historic match data and find at what minute in a match Elo, skill, and pedigree all break down.

So I decided to use entropy, and the fun idea of treating the tournament like a system with a temperature, because why not, I am a chemical engineer and everything is just an ideal gas anyways.

## Entropy: How Open Is It?

A good forecast is not only about who wins, but how certain that win is. So I measured the uncertainty of the whole tournament with entropy, which is borrowed from information theory.

$$
H = -\sum_t p_t \log_2 p_t
$$

This is Claude Shannon's entropy, from the 1948 paper that founded information theory. In bits, it measures how uncertain "who wins" is across all 48 teams. Raise two to it and you get the effective number of teams really in the race:

$$
N_{\text{eff}} = 2^{H}
$$

You do not need the math to use the result. Entropy turns the full list of championship probabilities into a single count of how many teams are really in the race. For 2026 it comes out to 3.96 bits, which works out to about 16 live contenders out of 48. Forty-eight teams entered. Sixteen of them have a realistic shot by Elo standards. This is kind of where I start to wonder if Elo is a fair base, and whether a new approach was needed where I looked at how flawed Elo is, but that is a subject for the follow-up to this paper.

![Field openness](figure_01_field_openness.png)
*Figure 1: Each contender's championship probability, with the entropy result annotated. The race comes out at 3.96 bits, about 16 of 48 teams realistically alive: a clear favorite over a long tail.*

The reason I reached for entropy is that it answers the question a forecast usually dodges. "Spain 23 percent" sounds precise, but it hides whether the other 77 is split between two teams or forty. Entropy is the one number that says which. A low value means the race is basically settled; a high value means it is wide open. That is the angle the whole back half of this piece is built on.

The same number works on a single group, and it ranks them by how open they are.

![Group openness](figure_02_group_openness.png)
*Figure 2: The twelve groups ranked by how open they are, measured as the entropy of the group winner. Group D sits near a four-way toss-up at the top; Group H, Spain's, is the most settled at the bottom.*

Group D comes out near a four-way toss-up, almost maximum disorder. Group H is nearly settled, with one clear favorite. That is a useful thing to know before a ball is kicked: it tells you which groups to watch.

Entropy measures the openness. It does not explain it. That question is what turned this from a forecast into something I had not seen in other World Cup models.

## Temperature: When Elo Breaks Down

I started thinking about the chaos the way a chemical engineer thinks about a system that runs hot or cold, and the analogy turned out to be exact at its core. The Elo win law, the formula that turns a rating gap into a win probability, is mathematically a Boltzmann distribution, the same equation that governs particles at a temperature.

Here is why that is exact and not a vibe. The two-state Boltzmann distribution, the one that decides whether a particle sits in state A or state B at temperature T, is:

$$
P(\text{A}) = \frac{e^{-E_A/kT}}{e^{-E_A/kT} + e^{-E_B/kT}} = \frac{1}{1 + e^{-(E_B - E_A)/kT}}
$$

Now write the Elo win law using the identity 10^x = e^{x \ln 10}, with the rating gap as d:

$$
P = \frac{1}{1 + 10^{-d/400}} = \frac{1}{1 + e^{-(d\,\ln 10)/400}}
$$

Line the two up. The rating gap d is the energy difference, and the constant 400 divided by ln 10 is the temperature kT. The 400 you take for granted in every Elo calculation was a temperature all along. Freeing it into a knob T is reading the physics that was already there:

$$
P = \frac{1}{1 + 10^{-d/(400\,T)}}
$$

The constant normally sits at 400. Freeing it into a temperature T is the whole trick. Run the tournament cold and the better team always wins, and entropy goes to zero. Run it hot and ratings stop mattering, every tie becomes a coin flip, and the field spreads toward random. The real World Cup runs warm: ability still rules, but disorder gets a real vote.

![Field opens with temperature](figure_03_temperature_sweep.png)
*Figure 3: Championship probability for the top teams as tournament temperature rises from cold to hot. Spain's line sinks, the dark horses climb, and the field flattens toward random as entropy increases. This is the chaos slider as a single frame.*

The picture is the cleanest way to see it. The curve maps a rating gap to a win probability. Cold makes it steep, so even a small edge is decisive. Hot flattens it toward a coin flip, so even a big edge barely helps. Same equation, one knob.

![Same equation, one knob](figure_04_temperature_curve.png)
*Figure 4: Win probability versus Elo rating gap at three temperatures. Cold is a steep S-curve where small edges decide; hot is nearly flat at fifty-fifty. Same equation, one knob.*

I will admit I got carried away at first and tried to push the metaphor into quantum mechanics and literal gas particles. I cut all of that. The honest version keeps the one piece that is exact, the Boltzmann equation, borrows the idea of an activation barrier from chemical kinetics to describe an upset (a big rating gap is a high barrier; heat lowers it), and labels the rest as a language rather than a measurement. Knowing what to throw away was most of the work.

I can even measure the warmth. Real World Cup scorelines are more spread out than a clean Poisson allows: the variance-to-mean ratio of goals is about 1.40, not 1.00. A pure Poisson has variance equal to its mean, so that ratio is 1 by construction, and anything above 1 is the over-dispersion I am measuring:

$$
\text{VMR} = \frac{\operatorname{Var}(g)}{\mathbb{E}[g]}
$$

When I feed that exact over-dispersion back into the simulation, the field opens from roughly 16 contenders to about 18, and Spain slips a couple of points, but the order does not change. Chaos widens the race without rewriting it. That is the whole thesis in one experiment.

So what is temperature made of? Not a hidden variable I missed. It is the pile-up of ability-blind shocks: a red card, a missed sitter, a deflection, a penalty, a goalkeeper's perfect night. None of them care who is better, which is exactly why they create upsets. The factors that failed to predict who wins are most of what decides how surely it happens.

## The Evidence

A metaphor is not proof, so I went to the record, men's World Cup only. When a favorite gets a red card, its win rate falls from 62 percent to 27. When a level knockout game goes to penalties, the favorite's edge collapses from 76 percent to a 55 percent coin flip. (One catch along the way: the Women's World Cup had slipped into my match file and was being matched to men's ratings by country name. I caught it because the numbers looked slightly off, filtered it out, and the story held. That suspicion is the habit that killing the heat hypothesis beat into me.)

And the upsets are real, not model failures. Senegal beat France in 2002. Morocco beat Portugal in 2022. Japan beat Spain in 2022. These are the exact tail events the entropy is built to contain. Two of them are Spain losing, which is a useful reminder that even a favorite spends most of its life not winning.

## The Forecast

With the gate applied and the engine built, I simulated the real 2026 draw nine thousand times. That phrase deserves a picture, because it is the heart of the method. A single simulation plays all 104 matches once, lets the luck fall where it may, and crowns one champion. Run once, you have learned almost nothing, because that winner is partly an accident. Run it nine thousand times and count how often each team comes out on top, and the accidents average out into a probability. That probability is just the win share, and its wobble is the binomial standard error, which at nine thousand runs lands around a single point:

$$
\hat{p} = \frac{\#\{\text{sims won}\}}{N}, \qquad \mathrm{SE}(\hat{p}) \approx \sqrt{\frac{\hat{p}\,(1-\hat{p})}{N}}
$$

![One simulated tournament](figure_05_twenty_champions.png)
*Figure 5: Twenty single simulated tournaments, each crowning a different champion drawn by the model's own probabilities. One run teaches you almost nothing; the spread across thousands is the forecast. (You can swap this for one full bracket exported from a single pipeline run.)*

![Championship probability](figure_06_championship_probability.png)
*Figure 6: The headline result. Top teams by championship probability with plus-or-minus-one-point Monte Carlo error bars. A clear favorite, then a long flat tail, and nobody at one in four.*

Spain wins, at 23 percent, carrying a Monte-Carlo margin of about plus or minus one point. Argentina is second near 15, France and England behind, then a long flat tail. Nobody reaches one in four, because even the best team has to win up to seven straight knockout games.

Here is Spain's road as a funnel.

![Spain's road](figure_07_spain_funnel.png)
*Figure 7: Spain's survival funnel, the probability of reaching each round from 100 percent down to champion at 23. Even the favorite gets whittled down stage by stage.*

Start at 100 percent. Advance from the group at 99, then survive the Round of 32 to reach the Round of 16 at 92, and watch it fall from there: 59 to the quarters, 42 to the semis, 32 to the final, 23 champion. Even the favorite gets whittled down round by round. One caveat: the model seeds the knockout bracket by strength, not the official slot template, so a top seed can meet another strong side as early as the Round of 16. That is why Spain's steepest drop is early, the 92 to 59 step, even though its real group draw is the softest in the field.

### Is it the team, or the draw?

A fair objection: maybe Spain leads because it got an easy group, not because it is good. So I tested it directly with a counterfactual. I held Spain in its exact easy group and bracket slot, then reset its rating to the field average and reran everything. Its title probability collapsed from 23 percent to below 1. The draw is worth almost nothing; the rating is worth almost everything. Advancing is cheap in a 48-team field. Winning is dear, because a per-match edge has to survive seven rounds, and only a real one does.

### Which forecasts to trust

Not every probability is equally solid. I paired each one with a fragility score: how much a team's number moves when I nudge its rating within reasonable uncertainty. A low-fragility team would still be a contender even if I have its rating slightly wrong. A high-fragility one is a creature of its exact number.

![Fragility versus probability](figure_08_fragility.png)
*Figure 8: Each contender plotted by championship probability against fragility. Spain sits in the trustworthy corner, high and steady, while fragile mid-table sides hold their number only at their exact rating.*

Spain sits in the best corner, strong and steady together, so its 23 percent does not lean on a knife edge. Several mid-table sides hold their probability only at their precise rating, so I trust those less than the point estimate suggests. The corner to trust is high probability that also survives being slightly wrong.

## Versus Vegas

Once I had a probability for every team, I could do the thing I most wanted to do: argue with the bookmakers. A betting line is not a prediction, it is a price, and it bakes in millions of dollars of public opinion. My model prices the same teams from a different starting point, pure demonstrated ability, so wherever the two disagree is where something interesting is happening.

I converted the published odds into implied probabilities and subtracted my model. For a positive American line o, the implied probability is just 100 divided by o plus 100, so Argentina's +1000 becomes 9.1 percent:

$$
p_{\text{implied}} = \frac{100}{o + 100} \quad (o > 0)
$$

The rule I set was simple: a real edge is the model above the market, and a buy also has to be stable, low fragility, so I am not betting on a number that falls apart if the rating is slightly off.

| Team | Odds | Market | Model | Edge | Fragility |
| --- | --- | --- | --- | --- | --- |
| Argentina | +1000 | 9.1% | 14.5% | +5.4 | 0.39 |
| Spain | +450 | 18.2% | 23.3% | +5.1 | 0.26 |
| Colombia | +4000 | 2.4% | 3.9% | +1.5 | 0.37 |
| Netherlands | +2000 | 4.8% | 3.7% | -1.0 | 0.41 |
| Germany | +1200 | 7.7% | 2.2% | -5.5 | 0.48 |

![Model edge versus market](figure_09_market_edge.png)
*Figure 9: Model probability minus market-implied probability per team. Argentina and Spain are the green buys; Germany and the big European names are the red fades.*

Argentina is the clear one. The market prices them near 9 percent and my model says 14.5, a five-point gap, with a stable enough number to back. Spain is underpriced too. On the other side, Germany and the big European names carry a premium the record does not support; those are fades.

The honest part: an earlier version of my model claimed a +17 point edge on Spain, which was absurd. That was the model being over-sharpened, too confident in its rating gaps. Matched properly to the Elo scale, the edge is +5, which is large but believable. A forecast that disagrees with the market by 17 points is usually wrong about itself, not about the world. And to be clear, this is analysis, not financial advice.

## The Players

A forecast over teams is satisfying, but football is played by people, so I built a second model that never sees the team forecast at all. It looks only at players. It takes each player's goals per appearance, shrinks it toward the pool average so a hot streak in five caps does not fool it, adjusts for age and experience, and strips out the household names everyone already knows. What is left is a list of undervalued scorers, the hidden gems.

| Player | Team | Goals/Caps | Score |
| --- | --- | --- | --- |
| A. El Kaabi | Morocco | 36/71 | +0.224 |
| M. Oyarzabal | Spain | 25/53 | +0.184 |
| Brahim Díaz | Morocco | 15/26 | +0.168 |
| Ferran Torres | Spain | 24/57 | +0.133 |
| I. Saibari | Morocco | 9/30 | +0.127 |

![The hidden gems](figure_10_hidden_gems.png)
*Figure 10: The undervalued scorers by value score, bars colored by national team. The Morocco and Spain clustering, the same teams the Elo model already likes, is the point of the figure.*

Here is the part I did not plan. Those gems cluster on exactly the teams the Elo model already likes. Three of the top ten are Moroccan (El Kaabi, Brahim Díaz, Saibari), two are Spanish (Oyarzabal, Ferran Torres), three are Japanese. A signal built only from goals per cap, blind to my forecast, points at the same contenders my forecast points at. That is the closest thing to independent corroboration I got in the whole project: two different models, looking at two different things, agreeing.

Team by team it makes sense too. Morocco projects just below the championship scoring line, and its three gems are the difference between an early exit and a side that can reach the benchmark on a given night. Spain's two are depth, not saviors, a good team with more attacking options than people credit.

## When the Favorite Falls

Everyone asks the same thing when they see Spain at 23: if Spain loses, who wins? I answered it directly by rerunning the tournament in every world where Spain does not lift the trophy.

| Team | Title % | If Spain out % |
| --- | --- | --- |
| Argentina | 14.6 | 19.4 |
| France | 11.5 | 15.3 |
| England | 6.4 | 8.5 |
| Brazil | 4.2 | 5.6 |
| Colombia | 3.9 | 5.1 |

The crown passes first by quality. Argentina inherits the most, jumping from 14.6 percent to 19.4, then France and England. Argentina's path, of course, is Messi's, and France's runs through Mbappé.

But here is the twist, and it is my favorite finding in the whole project. The inheritors are not the teams that gain from chaos. When I crank the temperature up, Argentina and France lose ground, because disorder squeezes the top of the field together. The biggest winners from a hot tournament are the middle of the pack: Ecuador, Colombia, Croatia. A dark horse, by definition, is a team that needs the tournament to be messy, and mess is what lifts it. Chaos does not promote the second seed. It lifts the whole pack.

## Reproducing It

I wanted every number in this to be reproducible, not just trustworthy on my word. The whole thing runs as a pipeline of small Python scripts, each one auditable, off a flat folder of data: tens of thousands of international matches back to 1872, the official 2026 squad lists, penalty and red-card records, and a single live odds capture for the market section.

The one rule that cannot be broken is the snapshot. The Elo seed is frozen at the May 27, 2026 reading, two weeks before kickoff. If a rating ever updates with a result from the tournament itself, the future has leaked into the forecast and the whole thing is worthless. Everything keys off that date.

```python
elo    = load_elo_seed(DATA, snapshot="2026-05-27")   # frozen, no leakage
groups = load_groups(DATA)
R      = {t: resolve(t, elo) for g in groups.values() for t in g}
forecast = simulate(groups, R, N=9000, seed=11)        # fixed seed, lands on Spain ~23% every run
```

```bash
# the core forecast, lands on Spain 23% every time
python wc_ensemble_pipeline.py --data ../data

# the supporting analyses, one script per figure
python make_figures.py        --data ../data   # the core charts
python make_calibration.py    --data ../data   # is Elo good (men's WC)
python make_temperature.py    --data ../data   # the thermalization curve
python make_chaos_evidence.py --data ../data   # red cards and shootouts
python make_funnel.py         --data ../data   # Spain's road
python player_value.py        --data ../data   # the hidden gems
```

The core forecast is nine thousand simulations on a fixed seed (11), so it lands on Spain at 23 percent every time you run it. The full set of scripts redraws every figure here: the factor test, the calibration, the bracket, the temperature curve, the gems, the market edges. Nothing is hand-tuned and nothing is fit to a result the model should not have seen.

One note for anyone clicking through. The interactive desk linked in the abstract runs the same engine as a separate live configuration, so its headline favorite can read about a point higher than this paper. The fixed-seed numbers in this write-up are the canonical ones.

## What I Took Away

The one-line version of the model is this: ability sets the mean, temperature sets the spread. Ability tells you who is most likely. Temperature tells you how lightly to hold that. Spain is the best team in the world right now and will probably not win the World Cup, and both are true at once.

The lesson under the lesson is the heat hypothesis I killed early. The forecast only got good after I let my favorite idea fail and followed the data somewhere duller and truer. The version of this project where I protected my clever thesis would have been more original and completely wrong. The version where I let it die is the one worth reading.

And on opening weekend, Türkiye walked in a 58 percent favorite and walked out a loser. The model would have shrugged. The better team lost. It happens four times in ten. The World Cup is not a coronation. It is a temperature, and this summer it is running warm.

**Data sources**

- Fjelstul, J. C. (2023). *The Fjelstul World Cup Database* (v1.2.0) [Data set]. GitHub. github.com/jfjelstul/worldcup
- Jürisoo, M. (2024). *International football results from 1872 to present* [Data set]. GitHub. github.com/martj42/international_results
- *2026 FIFA World Cup, Historical Elo Ratings* [Data set]. Kaggle. (add exact dataset URL)
- Dixon, M. J., & Coles, S. G. (1997). *Modelling Association Football Scores and Inefficiencies in the Football Betting Market*. Applied Statistics, 46(2), 265-280.
- Matsuoka De Aragão, M. (2015). *Economic Impacts of the FIFA World Cup in Developing Countries* [Honors thesis]. Western Michigan University.
- Mullan, D., Barr, I., Brannigan, N., Flood, N., Gibson, O. R., Hambly, C., Kennedy-Asser, A. T., Kielt, A. C., Matthews, T., & Orr, M. (2025). Extreme heat risk and the potential implications for the scheduling of football matches at the 2026 FIFA World Cup. *International Journal of Biometeorology, 69*, 753-763. doi.org/10.1007/s00484-025-02852-4
- StatsBomb. (2023). *StatsBomb Open Data* [Data set]. GitHub. github.com/statsbomb/open-data
