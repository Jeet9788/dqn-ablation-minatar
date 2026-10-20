# Video script (5 minutes)

Speaker A and Speaker B: decide who is who. Each block is one slide; the time range is the target. The same text is in the slides' speaker notes.

## Slide 1: DQN Component Ablation on MinAtar

[0:00–0:20, Speaker A] Hi, we're Jeet Patel and Yash Patil. Our project asks a practical question: the well-known rankings of DQN improvements were measured with huge compute budgets. Do they still hold when you can only afford a short run on a laptop?

## Slide 2: The question

[0:20–1:00, Speaker A] DQN has five popular add-ons: double Q-learning, a dueling head, prioritized replay, multi-step returns, and noisy networks. Rainbow, by Hessel and colleagues, combined them and ranked them using 200 million Atari frames, and found prioritized replay and multi-step returns mattered most. Obando-Ceron and Castro later repeated this on MinAtar, but still with about half a day of GPU per agent. Most students and practitioners train for a few hundred thousand steps. So we asked: at 500 thousand steps, does each component's contribution match the published ranking?

## Slide 3: What we did

[1:00–1:45, Speaker B] We wrote one DQN implementation where each component is a switch, and every configuration shares identical hyperparameters; a unit test enforces that. We trained seven configurations: plain DQN, each component alone, and all five together, on two MinAtar games, Breakout and Space Invaders, with three seeds each. That's 42 runs, about 94 CPU-hours, all on our laptop. We measured the final score, the area under the learning curve, which rewards learning early, and for every comparison a 95% confidence interval.

## Slide 4: Learning curves: Breakout

[1:45–2:25, Speaker B] Here each panel is one component in color against plain DQN in gray, averaged over three seeds with a one-standard-deviation band. On Breakout, n-step returns, bottom left, end highest, about +3.4 points over base, with very consistent seeds. Double DQN is second. The combined agent, bottom right, pulls ahead early but the others catch up by the end. Notice how wide the gray band is: seed noise is large.

## Slide 5: Learning curves: Space Invaders

[2:25–3:00, Speaker A] On Space Invaders the combined agent is clearly best: +20.6 points over base, and every seed beat 52. Noisy nets and n-step come next. Prioritized replay is actually below base for most of training. And one base seed scored 56 while the other two scored 28, which makes this game's comparisons very noisy.

## Slide 6: Does the ranking hold?

[3:00–3:50, Speaker A] Comparing to the published results: multi-step returns are the one thing all three studies agree on. They were the strongest single component for us, ranking first or second on both games, and both papers found them important. That makes sense: n-step targets speed up credit assignment from the very first updates, so they don't need a big budget. The disagreement is prioritized replay. Rainbow called it most crucial; for us it ranked last on average. Interestingly, Obando-Ceron and Castro, who added components to plain DQN on MinAtar like we did, also didn't find it among the most helpful. So PER's value may depend on the rest of the agent or on a longer budget.

## Slide 7: The caveat: three seeds aren't enough

[3:50–4:35, Speaker B] The most important finding is about method. With three seeds, none of these differences is statistically significant: every 95% confidence interval includes zero, as the error bars show. Using our observed effect sizes, detecting most of them reliably would take tens of seeds per configuration; only n-step on Breakout and the combined agent on Space Invaders could be confirmed with a handful. So at small budgets, a ranking from three seeds is a hypothesis, not a conclusion, which is exactly what Henderson et al. and Agarwal et al. warn about.

## Slide 8: Takeaways

[4:35–5:00, Speaker A] To sum up: if you have a small budget, add multi-step returns first. Don't expect prioritized replay to pay off in a short run. And report confidence intervals, because with a few seeds the noise is as large as the effects. Our code, all 42 run logs, and the script that regenerates every figure are in our repository. Thank you.
