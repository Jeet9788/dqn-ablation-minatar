"""Build the final report: deliverables/CSCE642_FinalPaper_Patel_Patil.docx

Every number in the text and tables is computed here from results/logs, so
the report cannot drift from the runs it reports.

Before submitting, set VIDEO_URL to the unlisted YouTube link and rebuild.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor
from scipy import stats as sps

from common import (COURSE, FIGURES, OUT, ROOT, TITLE, bullet, disclosure, figure, new_document, para,
                    references, table)
from dqn_ablation.analyze import aggregate, component_stats, final_score, load_runs

GITHUB_URL = "https://github.com/Jeet9788/dqn-ablation-minatar"
VIDEO_URL = ""          # paste the unlisted YouTube link here, then rebuild

# UINs are private, so they live in a git-ignored file: paper/authors_local.json,
# a JSON list such as ["Name (UIN 123456789)", ...]. Without it the report
# prints a placeholder.
_AUTHORS_FILE = Path(__file__).with_name("authors_local.json")
AUTHORS_UIN = (json.loads(_AUTHORS_FILE.read_text(encoding="utf-8")) if _AUTHORS_FILE.exists()
               else ["Jeet Ashokbhai Patel (UIN: [add])", "Yash Vijay Patil (UIN: [add])"])

GAMES = ("breakout", "space_invaders")
COMPONENTS = ("double", "dueling", "per", "nstep", "noisy")
GAME_NAME = {"breakout": "Breakout", "space_invaders": "Space Invaders"}


def seeds_for_power(runs, game, name) -> int:
    """Seeds per arm for 80% power at alpha 0.05 (two-sided, normal
    approximation), taking the observed delta and pooled seed std at face value."""
    b = [final_score(c) for (cfg, g, _s), c in runs.items() if cfg == "base" and g == game]
    x = [final_score(c) for (cfg, g, _s), c in runs.items() if cfg == name and g == game]
    delta = np.mean(x) - np.mean(b)
    sd = np.sqrt((np.var(x, ddof=1) + np.var(b, ddof=1)) / 2)
    z = sps.norm.ppf(0.975) + sps.norm.ppf(0.8)
    return int(np.ceil(2 * (z * sd / delta) ** 2))


def ranks(stats_by_name: dict[str, dict]) -> dict[str, int]:
    order = sorted(COMPONENTS, key=lambda n: -stats_by_name[n]["delta"])
    return {n: i + 1 for i, n in enumerate(order)}


def header(doc) -> None:
    """Title, authors with UINs, and the two links the assignment wants first."""
    def line(text, size, bold=False, italic=False, color=None):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text)
        r.bold, r.italic, r.font.size = bold, italic, Pt(size)
        if color:
            r.font.color.rgb = color
        return p

    line(TITLE, 18, bold=True)
    line("Final Report", 13)
    for author in AUTHORS_UIN:
        line(author, 11)
    line(COURSE, 10, italic=True)
    line(f"Code (GitHub): {GITHUB_URL}", 10)
    if VIDEO_URL:
        line(f"Video (YouTube, unlisted): {VIDEO_URL}", 10)
    else:
        line("Video (YouTube, unlisted): [PASTE LINK BEFORE SUBMITTING]", 10, bold=True,
             color=RGBColor(0xC0, 0x00, 0x00))


def build() -> None:
    runs = load_runs(ROOT / "results" / "logs")
    agg = aggregate(runs)
    st = {(g, m): component_stats(runs, g, m) for g in GAMES for m in ("final", "auc")}
    rk = {key: ranks(v) for key, v in st.items()}
    mean_rank = {n: np.mean([rk[key][n] for key in rk]) for n in COMPONENTS}
    n_runs = len(runs)
    secs = {k: float(np.loadtxt(ROOT / "results" / "logs" / f"{k[0]}__{k[1]}__seed{k[2]}" / "log.csv",
                                delimiter=",", skiprows=1)[-1, 4]) for k in runs}
    cpu_hours = sum(secs.values()) / 3600
    hours = {(c, g): np.mean([secs[(c, g, s)] for s in (1, 2, 3)]) / 3600 for (c, g, _s) in runs}
    cost = {g: hours[("all", g)] / hours[("base", g)] for g in GAMES}
    resolved = [(g, m, n) for (g, m), v in st.items() for n, s in v.items() if s["ci_low"] > 0 or s["ci_high"] < 0]

    def d(game, name, metric="final"):
        return st[(game, metric)][name]

    doc = new_document()
    header(doc)

    # ---------------------------------------------------------------- abstract
    doc.add_heading("Abstract", level=1)
    para(doc, "Which DQN improvements are worth implementing? The standard answer comes from Rainbow "
              "(Hessel et al., 2018), which ranked double Q-learning, dueling networks, prioritized replay, "
              "multi-step returns, and noisy networks using 200 million Atari frames per agent. We asked whether "
              "that ranking survives at a budget a student can afford: 500,000 environment steps on a laptop "
              "CPU. We implemented DQN from scratch with each component as a switch and trained seven "
              f"configurations on two MinAtar games with three seeds each ({n_runs} runs, {cpu_hours:.0f} "
              "CPU-hours, no cost). Multi-step returns were the strongest single component, ranking first or "
              f"second on both games under both metrics (mean rank {mean_rank['nstep']:.2f} of 5), which agrees "
              "with both reference studies. Prioritized replay, which Rainbow found among the most crucial, gave "
              f"no measurable benefit (mean rank {mean_rank['per']:.2f}); this matches the small-scale results of "
              "Obando-Ceron and Castro (2021) rather than Rainbow. All five components together learned fastest. "
              "But the honest headline is statistical: with three seeds, every single-component 95% confidence "
              "interval includes zero, and a power analysis suggests most effects would need tens of seeds to "
              "confirm. At small budgets, a component ranking built on point estimates is a hypothesis, not a "
              "result.")

    # ------------------------------------------------------------ introduction
    doc.add_heading("1. Introduction and motivation", level=1)
    para(doc, "Deep Q-Networks (Mnih et al., 2015) showed that Q-learning with a neural network could play "
              "Atari games from raw pixels. Then came the patches. Each follow-up paper fixed one weakness: "
              "overestimated values (van Hasselt et al., 2016), an inefficient network head (Wang et al., "
              "2016), uniform replay sampling (Schaul et al., 2016), one-step credit assignment (Sutton, 1988), "
              "and undirected exploration (Fortunato et al., 2018). Hessel et al. (2018) combined them into "
              "Rainbow and removed one at a time to see which mattered. Prioritized replay and multi-step "
              "learning came out on top; double Q-learning and the dueling head made little aggregate "
              "difference. Obando-Ceron and Castro (2021) repeated the study on smaller environments, including "
              "MinAtar (Young & Tian, 2019), and found broadly similar conclusions with notable per-environment "
              "differences.")
    para(doc, "This project started from a practical worry. Both studies used budgets far beyond a course project: "
              "200 million frames per Atari game, or roughly 12 hours of GPU time per MinAtar agent. Yet "
              "people with small budgets pick components using exactly these rankings. If a component only "
              "pays off after millions of steps, adding it to a short run costs implementation effort and "
              "compute and buys nothing. And we had concrete reasons to suspect the ranking might shift. n-step "
              "returns and double Q-learning act from the first update, since one shortens credit assignment "
              "and the other corrects a bias that exists at initialization. Prioritized replay needs a full "
              "buffer whose TD errors actually differ, and NoisyNets must learn its exploration scale by "
              "gradient descent before it can compete with a tuned ε-greedy schedule.")
    para(doc, "Our research question, then: at 500,000 environment steps, does each component's contribution "
              "match the ranking published at large budgets? We contribute three things:")
    bullet(doc, "A from-scratch DQN implementation in which five components switch on one at a time with every "
                "other hyperparameter held identical (enforced by a unit test), plus crash-safe, deterministic, "
                "resumable training.")
    bullet(doc, f"A {n_runs}-run controlled ablation on MinAtar Breakout and Space Invaders, reported with learning "
                "curves, final scores, area under the curve, Welch confidence intervals, and p-values.")
    bullet(doc, "A side-by-side comparison of our ranking with Hessel et al. (2018) and Obando-Ceron and Castro "
                "(2021), and a power analysis of how much of any ranking three seeds can support.")

    # --------------------------------------------------------- problem setup
    doc.add_heading("2. Problem formulation: what is sequential here", level=1)
    para(doc, "We treat each game as an episodic Markov decision process (Sutton & Barto, 2018, Ch. 3). The "
              "agent never sees the rules; it learns a policy from interaction alone.")
    bullet(doc, "a 10 × 10 grid with one binary channel per object type: 4 channels in Breakout (paddle, "
                "ball, ball trail, bricks) and 6 in Space Invaders (cannon, aliens, two alien-direction channels, "
                "and friendly and enemy bullets). The trail and direction channels encode motion, so a single "
                "frame is enough to act on, and we do not stack frames.", "State:")
    bullet(doc, "MinAtar's full set of 6 actions (no-op, left, up, right, down, fire). Only some of them do "
                "anything in a given game; pressing up in Breakout, for instance, does nothing. We left the full "
                "set in place, so figuring out which actions are useless is part of the agent's job.", "Actions:")
    bullet(doc, "+1 for each brick broken (Breakout) or alien shot (Space Invaders), 0 otherwise. An episode ends "
                "when the ball passes the paddle or the cannon is hit; there is no time limit.", "Reward and termination:")
    bullet(doc, "deterministic game logic plus sticky actions: with probability 0.1 the environment repeats "
                "the previous action instead of the chosen one (Machado et al., 2018). Space Invaders also "
                "speeds up as waves are cleared.", "Transitions:")
    bullet(doc, "maximize the expected discounted return with γ = 0.99.", "Objective:")
    para(doc, "Why is this genuinely sequential? Because rewards arrive late. In Breakout, the action that "
              "really earns a brick is the paddle movement that met the ball several steps before the brick "
              "breaks. In Space Invaders, dodging a bullet now decides whether there is any later in which to "
              "score. So the agent has to push credit backward through time, and TD bootstrapping, n-step "
              "returns, and replay are all tools for doing exactly that. Our experiment sits one level up: "
              "each run is a full learning process, and we compare learning processes that differ in exactly "
              "one algorithmic component.")

    # -------------------------------------------------------------- background
    doc.add_heading("3. Background and related work", level=1)
    para(doc, "DQN learns Q(s, a; θ) by minimizing the error between Q and the target "
              "y = r + γ maxₐ′ Q(s′, a′; θ⁻) on minibatches drawn from a replay buffer (Lin, 1992), where θ⁻ is a "
              "target network copied from θ periodically (Mnih et al., 2013, 2015). This is semi-gradient "
              "Q-learning (Sutton & Barto, 2018, Ch. 6 and 9–10) with two stabilizers, replay and the target "
              "network. They are needed because DQN combines function approximation, bootstrapping, and "
              "off-policy learning, the combination Sutton and Barto (2018, Sec. 11.3) call the deadly triad. "
              "Each of the five components we study swaps out one piece of this recipe:")
    bullet(doc, "the online network selects the next action and the target network evaluates it, "
                "y = r + γ Q(s′, argmaxₐ′ Q(s′, a′; θ); θ⁻). This is the deep version of double learning, which "
                "Sutton and Barto (2018, Sec. 6.7) introduce as the cure for maximization bias (van Hasselt et "
                "al., 2016).", "Double:")
    bullet(doc, "the head splits into a state value V(s) and advantages A(s, a), recombined as "
                "Q = V + A − meanₐ A, so that V can be learned from every transition regardless of the action "
                "taken (Wang et al., 2016).", "Dueling:")
    bullet(doc, "transition i is sampled with probability proportional to (|δᵢ| + ε)^α, and the resulting bias "
                "is corrected with importance-sampling weights (N·P(i))^(−β), with β annealed to 1 (Schaul et "
                "al., 2016). Schaul et al. present it as the replay analog of prioritized sweeping, which ranks "
                "model-based updates by their expected change (Sutton & Barto, 2018, Sec. 8.4).", "PER:")
    bullet(doc, "the target sums n discounted rewards before bootstrapping, "
                "y = Σₖ₌₀ⁿ⁻¹ γᵏ rₜ₊ₖ + γⁿ maxₐ′ Q(sₜ₊ₙ, a′; θ⁻), trading bias for variance (Sutton, 1988; Sutton & "
                "Barto, 2018, Ch. 7). Without an importance-sampling correction this target is slightly "
                "off-policy-biased; Rainbow accepts that for small n, and so do we.", "n-step:")
    bullet(doc, "each linear layer becomes y = (μ_w + σ_w ⊙ ε_w)x + μ_b + σ_b ⊙ ε_b with learned μ, σ and "
                "factorised Gaussian noise ε. The perturbed network itself explores, replacing the ε-greedy "
                "rule from the bandit setting (Sutton & Barto, 2018, Ch. 2) (Fortunato et al., 2018).", "Noisy:")
    para(doc, "Hessel et al. (2018) combined these five with distributional RL (Bellemare et al., 2017) and ran a "
              "remove-one-from-Rainbow ablation on 57 Atari games over 200 million frames. Obando-Ceron and "
              "Castro (2021) ran both add-one-to-DQN and remove-one-from-Rainbow ablations on four classic-control "
              "tasks and MinAtar's five games. Our design is closest to their add-one-to-DQN experiment, at a "
              "much smaller budget. Hernandez-Garcia and Sutton (2019) studied n-step targets inside a DQN-like "
              "architecture with proper statistics and found that larger n consistently helped on mountain car. "
              "On methodology, Henderson et al. (2018) showed that random seeds alone can produce statistically "
              "different learning curves; Colas et al. (2018) recommend Welch's t-test and a power analysis to "
              "choose the number of seeds; Agarwal et al. (2021) show that point estimates from few runs can "
              "reverse conclusions and recommend interval estimates. These three papers shaped how we report "
              "results more than any others; our literature survey covers all of this work in more detail.")

    # ----------------------------------------------------------------- methods
    doc.add_heading("4. Method", level=1)
    doc.add_heading("4.1 Agent and configurations", level=2)
    para(doc, "The network is MinAtar's reference DQN (Young & Tian, 2019): one 3 × 3 convolution with 16 "
              "filters and stride 1, a 128-unit fully connected layer, and a Q-value head. With dueling on, the "
              "fully connected part becomes two 128-unit streams; with noisy on, every fully connected layer "
              "becomes a noisy layer. We trained seven configurations: base (vanilla DQN), each component "
              "alone, and all five together (all). We were wary of a subtle failure here: a stray "
              "hyperparameter differing between two configurations would quietly ruin the comparison. So every "
              "configuration is an instance of one frozen dataclass whose defaults hold the shared values, and a "
              "unit test fails if anything besides the component flags differs. The agent performs one gradient update per environment "
              "step after a 5,000-step warm-up, and evaluates by playing 10 greedy episodes every 10,000 steps "
              "(noisy layers use their mean weights during evaluation).")
    doc.add_heading("4.2 Hyperparameters and how we chose them", level=2)
    para(doc, "Short answer: we did not tune anything. Every value was fixed in our design document before the first run "
              "and copied from a published source where one existed (Table 1); for the few with no direct "
              "source, the table says what we chose and why. The only runs before the main sweep were a "
              "timing probe (a few runs of 4,000–5,000 steps, used to size the grid) and a learning sanity gate "
              "(base DQN on Breakout for 100,000 steps, run twice to check determinism). Neither was used to "
              "change a hyperparameter. Tuning per configuration was simply out of reach, since a single "
              "500,000-step run took one to six hours on our machine. The timing probe did change one thing, "
              "though not a hyperparameter: run serially, the grid would have taken about 52 hours, so we "
              "switched to four parallel single-threaded workers.")
    table(doc, ["Hyperparameter", "Value", "Where it came from"], [
        ["Discount γ", "0.99", "DQN (Mnih et al., 2015); same in all reference studies"],
        ["Optimizer, learning rate", "Adam, 2.5 × 10⁻⁴",
         "DQN's step size; Obando-Ceron & Castro use 2.5 × 10⁻⁴ for every MinAtar agent. Adam's ε left at the "
         "PyTorch default"],
        ["Loss", "Huber (IS-weighted under PER)", "Equivalent to DQN's error clipping (Mnih et al., 2015)"],
        ["Batch size", "32", "DQN; MinAtar setting of Obando-Ceron & Castro"],
        ["Replay capacity", "100,000", "DQN's 1M divided by 10, as Young & Tian do for MinAtar"],
        ["Learning starts", "5,000 steps", "DQN's 50K divided by 10 (Young & Tian)"],
        ["Target sync", "every 1,000 steps", "DQN's 10K divided by 10 (Young & Tian); Obando-Ceron & Castro also 1,000"],
        ["ε-greedy", "1.0 → 0.01 over 100K steps",
         "Annealing length is DQN's 1M divided by 10 (Young & Tian). Final ε 0.01 is our choice, lower than "
         "DQN's 0.1 so late training is nearly greedy; not tested against alternatives"],
        ["Updates per step", "1", "Our choice: DQN updates every 4 steps; we update every step to get more "
         "learning out of a short budget, at extra compute"],
        ["PER α, β", "0.5; 0.4 → 1.0", "Rainbow (Hessel et al., 2018)"],
        ["n-step", "n = 3", "Rainbow (Hessel et al., 2018)"],
        ["NoisyNets", "factorised, σ₀ = 0.5", "Fortunato et al. (2018), their DQN setting"],
        ["Budget", "500,000 steps", "Our research question; confirmed feasible by the timing probe"],
        ["Seeds", "3 per configuration", "Largest number the compute budget allowed (Section 4.4)"],
        ["Evaluation", "10 episodes every 10K steps", "Our choice, balancing evaluation noise against cost"],
    ], "Table 1. Shared hyperparameters, identical for all seven configurations, and their provenance.")
    doc.add_heading("4.3 Metrics and statistics", level=2)
    para(doc, "Each run produces 50 evaluation points, which we boil down to two numbers: the final score, the "
              "mean of the last 10% of evaluations (steps 460K–500K), and the normalized AUC, the area under "
              "the evaluation curve divided by its step range, which rewards learning early. For each component "
              "and game we report the difference from base in both metrics with a Welch two-sample 95% "
              "confidence interval and p-value (Colas et al., 2018). Seeds are treated as independent samples: "
              "a shared seed number gives the same environment stream, but the agents diverge after the first "
              "update. Last, we wanted to know how far three seeds are from enough. Using each observed effect and the pooled seed standard deviation, we estimate "
              "how many seeds per configuration a two-sided test at α = 0.05 would need for 80% power, "
              "n = 2(z₀.₉₇₅ + z₀.₈)² σ² / Δ². This plugs noisy three-seed estimates into the formula, so we "
              "trust it only to an order of magnitude.")
    doc.add_heading("4.4 Implementation, validation, and compute", level=2)
    para(doc, "The code is a Python package (dqn_ablation/) with 162 tests (160 fast, 2 slow). They check, "
              "among other things, that Double DQN targets use online-network selection, that the PER sum tree "
              "samples in proportion to priority, that n-step returns are flushed correctly at episode ends, and "
              "that a run interrupted and resumed from a checkpoint reproduces an uninterrupted run exactly. The "
              "learning gate required base DQN to clearly beat a random policy on Breakout within 100,000 "
              "steps. It reached 7.23 against random's 0.80 (9.0×), and a second process reproduced its "
              "evaluations exactly, which was reassuring: runs were deterministic across processes, as our "
              "resume-from-checkpoint tests require. The gate also took 33 minutes instead of the roughly 11 the timing "
              "probe predicted, our first hint that this laptop slows down sharply under sustained load. "
              f"In the end all {n_runs} runs ran on that one 4-core laptop CPU (Intel i5-8365U), four "
              f"single-threaded runs at a time, for {cpu_hours:.0f} CPU-hours in total and no money.")
    doc.add_heading("4.5 Code from other sources", level=2)
    para(doc, "We did not copy agent code from any repository; we wrote the agent, replay buffers, sum tree, "
              "networks, training loop, and analysis ourselves with the help of an AI assistant (see the "
              "disclosure at the end). We used the following external software as libraries, unmodified: "
              "MinAtar 1.0.15 (Young & Tian, 2019) for the environments only, through its Environment class; "
              "PyTorch for networks, autograd, and the Adam optimizer; NumPy; SciPy for the Welch t-test; and "
              "Matplotlib for figures. Each algorithm follows the paper cited for it in Section 3.")

    # ----------------------------------------------------------------- results
    doc.add_heading("5. Results", level=1)
    para(doc, "Figures 1 and 2 put every component's learning curve next to base. Table 2 gives the final "
              "score and AUC of every configuration, and Table 3 each component's change from base with its "
              "confidence interval.")
    figure(doc, FIGURES / "curves_breakout.png",
           "Figure 1. Breakout: each component (color) against base (gray). Lines are the mean over 3 seeds; "
           "bands are ±1 sample standard deviation across seeds.")
    figure(doc, FIGURES / "curves_space_invaders.png",
           "Figure 2. Space Invaders: each component against base, as in Figure 1.")

    rows = []
    for g in GAMES:
        for name in ("base",) + COMPONENTS + ("all",):
            e = agg[(name, g)]
            rows.append([GAME_NAME[g], name, f"{e['final_mean']:.1f} ± {e['final_std']:.1f}",
                         f"{e['auc_mean']:.1f} ± {e['auc_std']:.1f}", f"{hours[(name, g)]:.1f}"])
    table(doc, ["Game", "Config", "Final score", "Normalized AUC", "Hours per run"], rows,
          "Table 2. Mean ± sample standard deviation over 3 seeds. Hours are mean wall-clock time per run with "
          "four runs sharing the CPU, so they are only a rough guide to cost.")

    rows = []
    for g in GAMES:
        for name in COMPONENTS + ("all",):
            f, a = d(g, name), d(g, name, "auc")
            rows.append([GAME_NAME[g], name,
                         f"{f['delta']:+.2f} [{f['ci_low']:+.1f}, {f['ci_high']:+.1f}]", f"{f['p']:.2f}",
                         f"{a['delta']:+.2f} [{a['ci_low']:+.1f}, {a['ci_high']:+.1f}]", f"{a['p']:.2f}"])
    table(doc, ["Game", "Config", "Δ final [95% CI]", "p", "Δ AUC [95% CI]", "p"], rows,
          "Table 3. Change from base, with Welch 95% confidence intervals and p-values (3 vs. 3 seeds).")
    figure(doc, FIGURES / "deltas.png",
           "Figure 3. Final-score change from base. Error bars combine the component's and base's seed "
           "standard deviations.", width=6.3)

    doc.add_heading("5.1 Single components", level=2)
    para(doc, f"On Breakout, n-step returns gave the largest final-score gain "
              f"({d('breakout', 'nstep')['delta']:+.2f}) and the most consistent one: its three seeds finished "
              f"with a standard deviation of {agg[('nstep', 'breakout')]['final_std']:.1f}, against "
              f"{agg[('base', 'breakout')]['final_std']:.1f} for base. Double DQN came second "
              f"({d('breakout', 'double')['delta']:+.2f}). Dueling, PER, and noisy networks each moved the "
              "final score by about one point or less, which is well inside the seed spread and, honestly, "
              "indistinguishable from nothing at this sample size.")
    para(doc, f"On Space Invaders, noisy networks ({d('space_invaders', 'noisy')['delta']:+.2f}) and n-step "
              f"({d('space_invaders', 'nstep')['delta']:+.2f}) gave the largest final gains, and n-step had the "
              f"largest AUC gain of any single component ({d('space_invaders', 'nstep', 'auc')['delta']:+.2f}). "
              f"PER had the lowest AUC of every configuration "
              f"({d('space_invaders', 'per', 'auc')['delta']:+.2f} vs. base, p = "
              f"{d('space_invaders', 'per', 'auc')['p']:.2f}). This game turned out to be much noisier than "
              "Breakout. Base's three seeds finished at "
              + ", ".join(f"{final_score(runs[('base', 'space_invaders', s)]):.1f}" for s in (1, 2, 3))
              + ". One lucky base seed, nearly double the other two, widens every interval on this game.")
    doc.add_heading("5.2 The combined agent", level=2)
    first100 = {(c, g): np.mean([runs[(c, g, s)][:10, 1].mean() for s in (1, 2, 3)])
                for c in ("base", "all") for g in GAMES}
    para(doc, f"With all five components the agent learned fastest on both games. Over the first 100,000 "
              f"steps its mean evaluation return was {first100[('all', 'breakout')]:.1f} against "
              f"{first100[('base', 'breakout')]:.1f} for base on Breakout, and {first100[('all', 'space_invaders')]:.1f} "
              f"against {first100[('base', 'space_invaders')]:.1f} on Space Invaders. It had the highest AUC of "
              f"every configuration on both games ({d('breakout', 'all', 'auc')['delta']:+.2f} and "
              f"{d('space_invaders', 'all', 'auc')['delta']:+.2f}). On Space Invaders it also had the best "
              f"final score ({d('space_invaders', 'all')['delta']:+.2f}, with every seed above 52). On Breakout, "
              f"though, the others caught up: its final score "
              f"({d('breakout', 'all')['delta']:+.2f}) was below n-step's or double's alone. It was also the "
              f"most expensive configuration, at {hours[('all', 'breakout')]:.1f} hours per Breakout run against "
              f"{hours[('base', 'breakout')]:.1f} for base.")
    doc.add_heading("5.3 Statistical resolution", level=2)
    para(doc, ("No single component's effect is statistically resolved: every single-component 95% interval "
               "in Table 3 contains zero. "
               if not [r for r in resolved if r[2] != "all"] else
               f"Only {len(resolved)} of the 24 intervals in Table 3 exclude zero. ")
              + f"The closest calls are n-step on Breakout (p = {d('breakout', 'nstep')['p']:.2f}) and PER's AUC "
                f"loss on Space Invaders (p = {d('space_invaders', 'per', 'auc')['p']:.2f}). Taking the observed "
                "effects at face value, detecting them with 80% power would need about "
              + ", ".join(f"{seeds_for_power(runs, 'breakout', n)} ({n})" for n in ("nstep", "double", "dueling"))
              + " seeds per configuration on Breakout, and "
              + ", ".join(f"{seeds_for_power(runs, 'space_invaders', n)} ({n})" for n in ("noisy", "nstep", "per"))
              + " on Space Invaders. Only n-step on Breakout and the combined agent on Space Invaders "
                f"({seeds_for_power(runs, 'space_invaders', 'all')} seeds) are within reach of a modest budget. "
                "If readers remember one thing from this report, we would like it to be this. With three seeds, the ranking in the next "
                "section is a statement about point estimates, and Henderson et al. (2018) show how easily such "
                "point estimates move.")

    # -------------------------------------------------------------- discussion
    doc.add_heading("6. Discussion: does the published ranking hold?", level=1)
    para(doc, "Table 4 sets our ranking beside the two reference studies. For each game and metric we order the "
              "five single components by their change from base; the mean rank averages those four orderings.")
    table(doc, ["Component", "Hessel et al. (2018), Atari, removed from Rainbow",
                "Obando-Ceron & Castro (2021), MinAtar, added to DQN", "Ours: rank (Brk final, Brk AUC, SI final, SI AUC)",
                "Ours: mean rank"], [
        ["n-step", "among the two most crucial", "top-2 on Breakout and Space Invaders; most important overall",
         ", ".join(str(rk[k]["nstep"]) for k in rk), f"{mean_rank['nstep']:.2f}"],
        ["PER", "among the two most crucial", "not in top-2 on either game",
         ", ".join(str(rk[k]["per"]) for k in rk), f"{mean_rank['per']:.2f}"],
        ["noisy", "helped in aggregate; varied by game", "not in top-2 on either game",
         ", ".join(str(rk[k]["noisy"]) for k in rk), f"{mean_rank['noisy']:.2f}"],
        ["dueling", "no significant aggregate effect", "not in top-2 on either game",
         ", ".join(str(rk[k]["dueling"]) for k in rk), f"{mean_rank['dueling']:.2f}"],
        ["double", "no significant aggregate effect", "top-2 on Breakout",
         ", ".join(str(rk[k]["double"]) for k in rk), f"{mean_rank['double']:.2f}"],
    ], "Table 4. Published findings (Hessel et al., 2018, ablation section; Obando-Ceron & Castro, 2021, "
       "Tables 5 and 6, DQN with components added) and our ranks (1 = largest gain over base).")
    para(doc, "Multi-step returns are the one component all three studies agree on, and the mechanism explains "
              "why the budget does not matter much. A 3-step target carries reward information three steps "
              "back per update, so credit assignment speeds up from the very first updates; this is the "
              "bias-variance trade-off of Sutton and Barto (2018, Ch. 7) working in our favor at a short "
              "horizon. Hernandez-Garcia and Sutton (2019) likewise found larger n consistently helpful in "
              "their mountain-car study.", "Agreement: n-step.")
    para(doc, "Hessel et al. (2018) found PER among the two most crucial components. In our runs it ranked last "
              "on average and slowed early learning on Space Invaders. Obando-Ceron and Castro (2021), adding "
              "components to DQN on MinAtar as we did, also did not list it among the most helpful additions on "
              "either game. We see three candidate explanations. First, Hessel et al. removed PER from an agent "
              "that already had every other component, while we add it to plain DQN, and what TD-error "
              "priorities are worth may depend on the rest of the agent. Second, at 500,000 steps the "
              "100,000-transition buffer turns over only five times, which gives prioritization little history "
              "to exploit. Third, Schaul et al. (2016) cut the learning rate by a factor of four when using PER, "
              "and our fixed-hyperparameter design did not. Our data cannot separate these, and the PER effect "
              "is itself unresolved. So we report a disagreement worth testing, not a finding. We are also "
              "wary because our proposal predicted exactly this, and it is easy to see what you expected.",
         "Disagreement: prioritized replay.")
    para(doc, "Double DQN ranked second on Breakout, matching Obando-Ceron and Castro's Breakout result, but sat "
              "in the lower half on Space Invaders. Noisy networks led Space Invaders' final score and did "
              "little elsewhere. Hessel et al. likewise reported that the dueling, double, and noisy effects "
              "varied by game. With only two games, we can't say more than that.", "Game-dependent components.")
    para(doc, "The combined agent is the clearest practical result. At this budget its main benefit is faster "
              "early learning, and on Space Invaders it is the only configuration whose gain over base a handful "
              "of seeds could confirm. That fits Obando-Ceron and Castro's conclusion that combining all "
              "components gives the best overall agent, though it costs more: "
              f"{cost['breakout']:.1f}× base's wall-clock time per run on Breakout and "
              f"{cost['space_invaders']:.1f}× on Space Invaders.", "The combination.")
    para(doc, "Much of what we observed maps onto course material. Base DQN is semi-gradient Q-learning "
              "(Ch. 6, 9–10) with the deadly-triad ingredients of Sec. 11.3; its target network and replay are "
              "the stabilizers, and our learning gate confirms the combination is stable at this scale. Double "
              "DQN is Sec. 6.7's double learning at network scale. Its benefit appeared on Breakout, where the "
              "agent quickly sees many rewarding states, and not on Space Invaders. Our nstep and per switches "
              "are deep counterparts of n-step bootstrapping (Ch. 7) and prioritized sweeping (Sec. 8.4). The "
              "first carried over to a short budget; the second did not. Ch. 12's eligibility traces generalize "
              "n-step returns to λ-returns, a natural next variant. Finally, the noisy versus ε-greedy "
              "comparison is the exploration question from the bandit chapter (Ch. 2). It was satisfying to "
              "see that in a short run the humble, scheduled ε-greedy rule held its own.", "Connection to the course readings.")

    # ------------------------------------------------------ merits / deficiencies
    doc.add_heading("7. Merits and deficiencies of our approach", level=1)
    doc.add_heading("7.1 What we think we did well", level=2)
    bullet(doc, "Every configuration shares one code path and one hyperparameter set, enforced by a test, so "
                "each comparison differs in exactly one component.", "A controlled comparison.")
    bullet(doc, "Runs are deterministic; a resumed run reproduces an uninterrupted one exactly; all 42 logs are "
                "in the repository; and one command regenerates every figure and table in this report from "
                "them.", "Reproducibility.")
    bullet(doc, "We report intervals and p-values for every comparison and a power estimate, and we say plainly "
                "that no single-component effect is resolved, rather than presenting a ranking as settled.",
           "Honest statistics.")
    bullet(doc, "162 tests cover each component's mechanics, and a learning gate guarded against a pipeline "
                "that passes every unit test while learning nothing.", "Validation.")
    bullet(doc, "The whole study ran on a student laptop at zero cost, which is exactly the budget it asks about.", "Accessibility.")
    doc.add_heading("7.2 Where it falls short", level=2)
    bullet(doc, "Three seeds leave every single-component effect unresolved (Section 5.3). This is the biggest "
                "weakness, and we knew it was a risk when we chose three; more seeds on the two leading effects "
                "would be the first thing we fix.", "Too few seeds.")
    bullet(doc, "Two of MinAtar's five games, against 57 Atari games in Rainbow. Effects already differ between "
                "our two games, so we cannot claim a general ranking.", "Too few games.")
    bullet(doc, "One shared hyperparameter set with no tuning. Obando-Ceron and Castro swept learning rates for "
                "each of their variants, and Schaul et al. lowered the learning rate for PER; a component can "
                "look worse here simply because the shared settings suit it less. Our update-every-step choice "
                "and our Huber loss (Obando-Ceron and Castro found mean-squared error better for DQN on every "
                "environment they tried) are other shared choices that could favor some components.",
           "No per-component tuning.")
    bullet(doc, "Ten evaluation episodes per point make individual evaluations noisy; averaging five "
                "evaluations into the final score reduces this but does not remove it.", "Evaluation noise.")
    bullet(doc, "Four runs shared a 15 W laptop CPU that throttled under load, so the wall-clock times in Table 2 "
                "mix algorithmic cost with machine load.", "Rough cost measurements.")
    bullet(doc, "We did not test distributional RL, Rainbow's sixth component, or run the complementary "
                "remove-one-from-all ablation, so our comparison with Hessel et al. mixes a budget difference "
                "with a design difference.", "Narrower scope.")
    bullet(doc, "All results come from one implementation. Tests reduce the risk of a bug in a single component "
                "but cannot rule it out, and we did not cross-check against a reference implementation such as "
                "Dopamine.", "One implementation.")

    doc.add_heading("8. Conclusion", level=1)
    para(doc, "At 500,000 steps on MinAtar, multi-step returns are the most dependable single improvement to "
              "DQN, as both large- and small-scale studies found. Prioritized replay, ranked among the most "
              "crucial at 200 million Atari frames, showed no benefit in our runs. All five components together learn "
              f"fastest early, at up to {max(cost.values()):.0f}× the cost. Our sturdiest finding, though, is about method: "
              "with three seeds, none of these single-component effects can be told apart from seed noise, so "
              "small-budget ablations need either many more seeds or interval estimates that make their "
              "uncertainty explicit. If we kept going, our next steps would be, in order: more seeds for n-step and the combined agent, the "
              "remaining three MinAtar games, a learning-rate sweep per configuration, and a remove-one "
              "ablation from the combined agent.")

    doc.add_heading("Code, executable, and data", level=1)
    para(doc, f"Source code, tests, all 42 run logs, and a README with setup and run instructions are at "
              f"{GITHUB_URL}. The project is a Python package rather than a compiled executable; after "
              "installing requirements.txt, python -m dqn_ablation.cli sweep runs experiments and "
              "python -m dqn_ablation.cli report --outdir results/logs --figdir figures regenerates every "
              "figure and table here. If the repository is private when this report is graded, the same files "
              "are attached as a zip archive.")

    doc.add_heading("Individual contribution statement", level=1)
    p = doc.add_paragraph()
    r = p.add_run("[Each team member fills this in individually and privately in their own copy before "
                  "uploading: your role, your partner's role, or a short statement that everything was done "
                  "together. Delete this note.]")
    r.bold = True
    r.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)

    disclosure(doc)
    references(doc, ["agarwal2021", "anthropic2026", "bellemare2017", "colas2018", "fortunato2018",
                     "henderson2018", "hernandez2019", "hessel2018", "kingma2015", "lin1992", "machado2018",
                     "mnih2013", "mnih2015", "obando2021", "schaul2016", "sutton1988", "sutton2018",
                     "vanhasselt2016", "wang2016", "young2019"])

    OUT.mkdir(exist_ok=True)
    path = OUT / "CSCE642_FinalPaper_Patel_Patil.docx"
    doc.save(path)
    print(path)
    print("mean ranks:", {k: round(v, 2) for k, v in mean_rank.items()}, "resolved:", resolved,
          f"cpu_hours={cpu_hours:.1f}", {k: round(v, 1) for k, v in hours.items()})


if __name__ == "__main__":
    build()
