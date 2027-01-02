# Three probabilistic graphical models

A probabilistic graphical model writes a problem as a graph: a node for each uncertain quantity, an arrow where one
directly influences another, and a small table of probabilities at each node. The graph says which quantities can be
reasoned about separately, and which only through others. This page reads three parts of the study that way:

1. **The model ranking is already one.** The shrinkage behind it is a three-level graph, and the graph explains why
   one failure moves a small model's ranking so little.
2. **The fault tree, rebuilt as a Bayesian network.** The same model of data loss, with its shared causes as nodes. A
   tree runs from causes to the loss. The network also runs backwards, from what was seen to its likely causes.
3. **A hidden Markov model of drive health.** A drive's health is never observed, only its SMART signals. The model
   infers three hidden states from those signals, without being told which drives failed.

Code: `src/bbrel/pgm.py` and `scripts/graphical_models.py` (parts 1 and 2, figures 90 and 91), `src/bbrel/health.py`
and `scripts/health_hmm.py` (part 3, figure 92), `tests/test_pgm.py`. Results: `reports/graphical_models.json`,
`reports/health_hmm.json` and `reports/tables/{shrinkage_by_graph,health_hmm_*}.csv`.

## 1. The model ranking as a graph

![The shrinkage model as a graph, and what it does](../reports/figures/90_shrinkage_graph.png)

The study ranks drive models by a failure ratio: failures divided by the number expected for drives of the same ages
(`bbrel.shrinkage`). A ratio from two failures is mostly luck, so each ratio is shrunk toward what drive models are
usually like. Written as a graph, that method has three levels:

    a, b  -->  θ_m  -->  O_m  <--  E_m          for each of the 49 drive models m

- **O** is a model's failures and **E** the number expected for its ages. Both are observed.
- **θ** is the model's true failure ratio. Nobody observes it. Given θ, failures are Poisson with mean θ × E.
- **a, b** describe what drive models are usually like: θ is drawn from a gamma distribution with those two
  numbers. They are fitted to all 49 models at once.

Three things can be read off the graph without any algebra:

- **Models inform each other only through the top node.** No arrow joins two models. One model's failures change what
  is believed about another only by changing a and b, the shared picture. This is what "borrowing strength" means.
- **Given the top node, the models are independent.** That is why each model's answer has a closed form, and why the
  study's larger version of this graph (a Weibull life model per drive model, `bbrel.hierarchical`) can update one
  model at a time inside its sampler.
- **The update is a tug of war.** With a and b fixed, a model's ratio is (O + a) ÷ (E + b). The model's own data
  pulls with weight E ÷ (E + b), and the shared picture with the rest.

The fitted prior is a = 1.92 and b = 1.30, a typical ratio of 1.47. Two models show the range:

| Drive model | Failures | Expected | Raw ratio | Weight on its own data | Shrunk ratio |
|---|---|---|---|---|---|
| ST16000NM002H | 1 | 0.14 | 7.1 | 10 % | 2.0 |
| MG07ACA14TA | 2,357 | 3,544 | 0.67 | over 99.9 % | 0.67 |

All 49 models move toward the prior, most of them by very little. The script recomputes every model's shrunk ratio
from the graph's update rule, and each matches the published ranking exactly.

## 2. The fault tree as a Bayesian network

![The network and what evidence does to it](../reports/figures/91_loss_network.png)

The [fault tree](one-year-study.md#a-fault-tree-for-data-loss) says a 17+3 group loses data when 4 of its 20 drives are
down at once, or when 3 are down and the rebuild meets a pending sector. A tree's basic events are independent. The
drives are not: a group's drives share a frailty (some groups are simply worse), a fleet-wide cluster raises every
drive's rate at once, and a drive is a little likelier to fail while its group already has one down. The tree handles
this from outside, by averaging its answer over those conditions.

The network puts the shared causes inside the model, as nodes with arrows into every drive:

| Node | What it is | Where its numbers come from |
|---|---|---|
| Tome frailty | The group's failure rate against the average, in 12 levels | Variance 1.09, fitted to the tomes seen with two drives down |
| Cluster week | A fleet-wide cluster is on | 4.9 % of weeks, at 2.1× the rate |
| Drive down (× 20) | Failed and not yet rebuilt | 1.41 % a year, 4.0 days to rebuild; 1.12× while another is down |
| Drives down | How many of the 20 | Counted from the 20 drive nodes |
| Pending sector | The rebuild's read meets an unreadable sector | 35 %, measured on the tome-mates of failed drives |
| Whole group, stripe, data lost | The tree's three events | Fixed by the layout: 4 down, or 3 down and a pending sector |

It has 46 nodes and 103 arrows. Two checks say it is the same model as the tree:

- **With the shared causes switched off, it returns the tree's number.** The chance that a group is in a lost state at
  a random moment is 1.42 × 10⁻⁹, against the tree's 1.42 × 10⁻⁹ for independent failures.
- **The library and a direct calculation agree.** The network was built in pgmpy and solved by exact inference
  (variable elimination). The same quantities computed by plain enumeration match to 15 decimal places.

With the shared causes on, the chance is 1.63 × 10⁻⁸, 11.5 times higher, and 98.8 % of it comes through the stripe
branch, as in the tree.

**What the network adds is the reverse question.** Given evidence at any node, it returns what that says about every
other node:

| What is known | Chance a cluster week is on | The group's failure rate, against average | Chance the group has lost data |
|---|---|---|---|
| Nothing | 4.9 % | 1.0× | 1.6 × 10⁻⁸ |
| One of its drives is down | 9.8 % | 2.1× | 1.5 × 10⁻⁵ |
| It has lost data | 32 % | 4.2× | |
| A scrub has just found no pending sector | | | 1.9 × 10⁻¹⁰ |

- **A failed drive is evidence about its group.** A group with a drive down is probably a worse-than-average group,
  and it is twice as likely to be in a cluster week. Its chance of being in a lost state is about 930 times the
  everyday figure. That is the case for rebuilding it first.
- **A loss points at shared causes.** If a group lost data, the chance that a fleet-wide cluster was on is 32 %, more
  than six times its usual 4.9 %, and the group was probably failing at about four times the average rate.
- **A clean scrub is worth more than any other single fact.** With the pending-sector path closed, the chance falls
  84-fold, because only the four-drive path remains.

## 3. A hidden Markov model of drive health

![The health model](../reports/figures/92_health_hmm.png)

Nobody observes a drive's health. What is observed is a daily line of SMART counters. A hidden Markov model treats
health as a hidden state that changes slowly, and each day's reading as a noisy sign of it:

    healthy  -->  degrading  -->  failing          hidden; one state a day, and no way back
       |             |              |
    symbol        symbol         symbol            seen: one of 12 a day

The symbol is built from the alarm rule's own signals: the pending-sector level (none, 1 to 7, 8 or more), whether the
drive has reported uncorrectable errors, and whether its reallocated sectors grew in the last week. The model was
fitted to 28,026 drives over two years (17 million drive-days), with no information about which drives failed. It
learned what each state looks like and how long a drive stays in it:

| State | Days with no signal | A pending sector | Uncorrectable errors | Reallocated sectors grew | Stays, on average |
|---|---|---|---|---|---|
| Healthy | 99.98 % | 0 % | 0 % | 0.02 % | 33 years |
| Degrading | 74 % | 13 % | 0 % | 14 % | 179 days |
| Failing | 0.1 % | 57 % | 58 % | 10 % | does not leave |

**The states mean something.** On 28,052 other drives, each day was given the state the model thought likeliest from
the readings up to that day, and then checked against what followed:

| State believed | Share of drive-days | Failures within 30 days, per 1,000 drive-days | Against healthy |
|---|---|---|---|
| Healthy | 96.1 % | 0.41 | 1× |
| Degrading | 1.3 % | 9.4 | 23× |
| Failing | 2.7 % | 26 | 65× |

Of the 724 failures among those drives, the model had believed the drive was failing beforehand in 490 (68 %), a
median of 102 days ahead (middle half: 32 to 249 days). In 166 (23 %) the drive never left the healthy state: it
failed with no signal at all, which no model built on these signals can catch.

**As an alarm, it ties the rule in use.** "Swap when the model believes the drive is failing" was set on the year to
September 2025 and judged on the year after, on the A/B test's drives and cost metric:

| Alarm | Cost per 1,000 drives, 2025–26 | Failures caught | Swaps per 1,000 |
|---|---|---|---|
| No alarms | 75.2 | | |
| The rule in use | 59.7 | 53 % | 24.5 |
| The model: failing | 60.1 | 51 % | 23.4 |
| Rule B (adds reallocated-sector growth) | 76.7 | 60 % | 46.5 |
| The model: degrading or failing | 76.9 | 59 % | 46.3 |

The model gains nothing over the simple rule, and this is the useful finding. Its "failing" state is, in effect, the
rule in use: uncorrectable errors or pending sectors. Its "degrading" state is what rule B adds: reallocated-sector
growth and the odd pending sector. Left to find structure by itself, the model found the same two tiers the
[designed experiment](alarm-doe.md) compared, and alarming on the lower tier costs the same extra either way.

What the model does add is a description: a degrading drive fails within a month 23 times as often as a healthy one,
stays that way for about six months, and is not yet worth swapping at 10 planned swaps per failure.

## Limitations of part 3

- **Three one-way states are a choice, not the best fit.** On the unseen drives, a model with four states fits better,
  and so does a three-state model that is free to move back (table below). Signals do go quiet: pending sectors
  clear. I kept three one-way states because they can be named and acted on.

  | States | Moves | Log-likelihood per drive-day, unseen drives | BIC |
  |---|---|---|---|
  | 2 | forward only | −0.0608 | 2,091,000 |
  | 3 | forward only | −0.0523 | 1,797,000 |
  | 4 | forward only | −0.0410 | 1,409,000 |
  | 3 | any | −0.0454 | 1,563,000 |

- **The "failing" state partly follows from the counters.** Reported uncorrectable errors never reset, so a drive
  that shows them shows them for good. A state that cannot be left is what that produces.
- **A day's symbol depends on the state alone.** Real readings also depend on yesterday's reading. The model's
  certainty is therefore overstated, which is why the alarm barely changes between a 50 % and a 99.9 % threshold.
- **One fit, one year judged.** The alarm comparison is 2025–26 only, and I put no interval on it. The model and the
  rule in use differ by 0.4 per 1,000 drives, which is small beside the 17 that separates the two rules.
- **A replay.** As in the A/B test, a swap is counted, not carried out.

## Limitations of parts 1 and 2

- **The network is a snapshot.** It gives the chance of each state at a random moment. The fault tree also gives a
  yearly frequency (4.6 × 10⁻⁶ per group-year), which needs rates as well as probabilities.
- **It is the tree's model, not a new measurement.** Every number in the network is one the tree already used. It
  agrees with the tree by construction, and adds only what follows from running the same model backwards.
- **Shared causes the data can't measure are still missing:** an enclosure, a software fault, an operator's mistake.
  The network would take them as further parent nodes if they could be given numbers.
- **The frailty is cut into 12 levels.** Forty levels give the same answers to four figures.
- **"One drive is down" means a named drive**, with the dependence counted for the other nineteen.
