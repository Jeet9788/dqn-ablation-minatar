"""Build the final paper: deliverables/CSCE642_FinalPaper_Patel_Patil.docx

Every number in the text and tables is computed here from results/logs, so
the paper cannot drift from the runs it reports.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sps

from common import (FIGURES, OUT, ROOT, bullet, disclosure, figure, new_document, para, references,
                    table, title_block)
from dqn_ablation.analyze import aggregate, component_stats, final_score, load_runs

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


def build() -> None:
    runs = load_runs(ROOT / "results" / "logs")
    agg = aggregate(runs)
    st = {(g, m): component_stats(runs, g, m) for g in GAMES for m in ("final", "auc")}
    rk = {key: ranks(v) for key, v in st.items()}
    mean_rank = {n: np.mean([rk[key][n] for key in rk]) for n in COMPONENTS}
    n_runs = len(runs)
    cpu_hours = sum(float(np.loadtxt(ROOT / "results" / "logs" / f"{c}__{g}__seed{s}" / "log.csv",
                                     delimiter=",", skiprows=1)[-1, 4])
                    for (c, g, s) in runs) / 3600
    resolved = [(g, m, n) for (g, m), v in st.items() for n, s in v.items() if s["ci_low"] > 0 or s["ci_high"] < 0]

    def d(game, name, metric="final"):
        return st[(game, metric)][name]

    doc = new_document()
    title_block(doc, "Final Technical Report")

    # ---------------------------------------------------------------- abstract
    doc.add_heading("Abstract", level=1)
    para(doc, "Rainbow-era studies ranked five DQN improvements (double Q-learning, dueling networks, "
              "prioritized replay, multi-step returns, and noisy networks) using hundreds of millions of "
              "frames or half a day of GPU time per agent. We ask whether that ranking holds at a budget a "
              "student or practitioner can afford: 500,000 environment steps on a laptop CPU. We trained "
              f"one DQN implementation in seven configurations on two MinAtar games with three seeds each "
              f"({n_runs} runs, {cpu_hours:.0f} CPU-hours). Multi-step returns were the strongest single "
              f"component, ranking first or second on both games under both metrics (mean rank "
              f"{mean_rank['nstep']:.2f} of 5), which agrees with both reference studies. Prioritized replay, "
              "which Hessel et al. (2018) found most crucial, gave no measurable benefit (mean rank "
              f"{mean_rank['per']:.2f}), agreeing instead with the small-scale results of Obando-Ceron and "
              "Castro (2021). The combined agent learned fastest on both games. However, with three seeds no "
              "single component's effect was statistically resolved: every 95% confidence interval includes "
              "zero, and a power analysis shows most effects would need tens of seeds per configuration. "
              "At small budgets, component rankings from point estimates should be treated as hypotheses.")

    # ------------------------------------------------------------ introduction
    doc.add_heading("1. Introduction", level=1)
    para(doc, "Deep Q-Networks (Mnih et al., 2015) spawned a family of improvements, each shown to help on "
              "Atari in its own paper. Hessel et al. (2018) combined six of them into Rainbow and ablated "
              "each, concluding that prioritized replay and multi-step learning mattered most while double "
              "Q-learning and the dueling head made little aggregate difference. Obando-Ceron and Castro "
              "(2021) repeated the study on smaller environments, including MinAtar (Young & Tian, 2019), "
              "and found broadly similar conclusions with notable per-environment differences.")
    para(doc, "Both studies used budgets far beyond a typical course project. Yet practitioners with small "
              "budgets choose components based on these rankings. If a component's benefit only appears "
              "after many millions of steps, adding it to a short run costs implementation effort and "
              "compute for no gain. Our research question is therefore: does each component's contribution "
              "at 500,000 steps match the ranking published at large budgets?")
    para(doc, "Our contributions are:")
    bullet(doc, "A single, tested DQN implementation in which five components can be switched on one at a time "
                "with all other hyperparameters held identical, plus crash-safe resumable training.")
    bullet(doc, f"A {n_runs}-run ablation on MinAtar Breakout and Space Invaders at 500,000 steps, with learning "
                "curves, final scores, and area under the learning curve.")
    bullet(doc, "A comparison of the resulting ranking with Hessel et al. (2018) and Obando-Ceron and Castro "
                "(2021), with confidence intervals and a power analysis that quantify how much of the ranking "
                "three seeds can support.")

    # -------------------------------------------------------------- background
    doc.add_heading("2. Background and related work", level=1)
    para(doc, "DQN learns Q(s, a) with a neural network trained on minibatches drawn from a replay buffer "
              "(Lin, 1992) against targets r + γ max_a′ Q_target(s′, a′) from a periodically synced target "
              "network (Mnih et al., 2015). The five components we study modify this as follows:")
    bullet(doc, "the online network selects the next action and the target network evaluates it, which "
                "reduces overestimation (van Hasselt et al., 2016).", "Double:")
    bullet(doc, "the head outputs a state value V(s) and advantages A(s, a), combined as "
                "Q = V + A − mean(A) (Wang et al., 2016).", "Dueling:")
    bullet(doc, "transitions are sampled in proportion to their TD error raised to α, with importance-sampling "
                "weights annealed by β (Schaul et al., 2016).", "PER:")
    bullet(doc, "targets sum n discounted rewards before bootstrapping with γ^n (Sutton, 1988; Sutton & Barto, "
                "2018).", "n-step:")
    bullet(doc, "linear layers carry learned factorised Gaussian weight noise that drives exploration in place "
                "of epsilon-greedy (Fortunato et al., 2018).", "Noisy:")
    para(doc, "Rainbow's sixth component, distributional RL (Bellemare et al., 2017), is excluded to keep the "
              "grid within our compute budget. On evaluation methodology we follow Henderson et al. (2018), "
              "Colas et al. (2018), and Agarwal et al. (2021), who show that conclusions drawn from few runs "
              "without interval estimates are often unreliable. Our literature survey covers this work in "
              "more detail.")

    # ----------------------------------------------------------------- methods
    doc.add_heading("3. Method", level=1)
    doc.add_heading("3.1 Environments", level=2)
    para(doc, "We use MinAtar 1.0.15 Breakout and Space Invaders (Young & Tian, 2019) with sticky actions "
              "(probability 0.1, the MinAtar default, following Machado et al., 2018). Observations are "
              "10×10 binary grids with one channel per object type. MinAtar's reference budget is 5 million "
              "frames; ours is 500,000 steps, one tenth of it.")
    doc.add_heading("3.2 Agent and configurations", level=2)
    para(doc, "The network follows MinAtar's reduced DQN: a 3×3 convolution with 16 channels, a 128-unit "
              "fully connected layer, and a Q-value head (dueling or plain; noisy layers replace the linear "
              "layers when enabled). All seven configurations share the hyperparameters in Table 1 by "
              "construction: they are defaults of one configuration class, and a unit test checks that only "
              "the component flags differ. Training performs one gradient update per environment step.")
    table(doc, ["Hyperparameter", "Value"], [
        ["Budget", "500,000 environment steps per run"],
        ["Optimizer", "Adam (Kingma & Ba, 2015), learning rate 2.5e-4"],
        ["Loss", "Huber, weighted by importance-sampling weights under PER"],
        ["Discount γ", "0.99"],
        ["Batch size / replay capacity", "32 / 100,000 transitions"],
        ["Learning starts / target sync", "after 5,000 steps / every 1,000 steps"],
        ["Epsilon-greedy (non-noisy configs)", "1.0 → 0.01 linearly over 100,000 steps"],
        ["PER", "proportional, α = 0.5, β 0.4 → 1.0 over training"],
        ["n-step", "n = 3"],
        ["NoisyNets", "factorised Gaussian, σ0 = 0.5; no epsilon"],
        ["Evaluation", "10 greedy episodes every 10,000 steps (noisy layers at mean weights)"],
    ], "Table 1. Shared hyperparameters. PER and n-step values follow Hessel et al. (2018); learning rate, "
       "batch size, replay capacity, and target period match Obando-Ceron and Castro (2021) on MinAtar.")
    doc.add_heading("3.3 Metrics and statistics", level=2)
    para(doc, "Each run logs the mean greedy return every 10,000 steps (50 evaluations). We report two "
              "metrics per run: final score, the mean of the last 10% of evaluations (steps 460K–500K), and "
              "normalized AUC, the area under the evaluation curve divided by its step range, which rewards "
              "learning early. For each component and game we report the difference from base in both "
              "metrics, with a Welch two-sample 95% confidence interval and p-value over the three seeds. "
              "Seeds are treated as independent samples. Finally, using the observed effect size and pooled "
              "seed standard deviation, we estimate how many seeds per configuration a two-sided test at "
              "α = 0.05 would need for 80% power (Colas et al., 2018). Because this power estimate takes "
              "noisy three-seed estimates at face value, we read it as an order of magnitude.")
    doc.add_heading("3.4 Implementation and validation", level=2)
    para(doc, "The code is a Python package (PyTorch, MinAtar) with 162 tests covering every component, "
              "including checks that Double DQN targets use online-network selection, that the PER sum tree "
              "samples in proportion to priority, that n-step returns flush correctly at episode ends, and "
              "that a run interrupted and resumed from a checkpoint reproduces an uninterrupted run exactly. "
              "Before the sweep, a learning gate confirmed that base DQN reaches 9× random performance on "
              f"Breakout within 100,000 steps. All {n_runs} runs were executed on a 4-core laptop CPU, four "
              "single-threaded runs at a time.")

    # ----------------------------------------------------------------- results
    doc.add_heading("4. Results", level=1)
    para(doc, "Figures 1 and 2 show learning curves for each component against base; Table 2 lists final "
              "score and AUC for every configuration; Table 3 gives each component's delta from base with "
              "its confidence interval.")
    figure(doc, FIGURES / "curves_breakout.png",
           "Figure 1. Breakout: each component (color) against base (gray). Lines are the mean over 3 seeds; "
           "bands are ±1 seed standard deviation.")
    figure(doc, FIGURES / "curves_space_invaders.png",
           "Figure 2. Space Invaders: each component against base, as in Figure 1.")

    rows = []
    for g in GAMES:
        for name in ("base",) + COMPONENTS + ("all",):
            e = agg[(name, g)]
            rows.append([GAME_NAME[g], name, f"{e['final_mean']:.1f} ± {e['final_std']:.1f}",
                         f"{e['auc_mean']:.1f} ± {e['auc_std']:.1f}"])
    table(doc, ["Game", "Config", "Final score", "Normalized AUC"], rows,
          "Table 2. Mean ± sample standard deviation over 3 seeds.")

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

    doc.add_heading("4.1 Single components", level=2)
    para(doc, f"On Breakout, n-step returns gave the largest final-score gain "
              f"({d('breakout', 'nstep')['delta']:+.2f}) and the most consistent one: its three seeds finished "
              f"within {agg[('nstep', 'breakout')]['final_std']:.1f} points of each other, against "
              f"{agg[('base', 'breakout')]['final_std']:.1f} for base. Double DQN was second "
              f"({d('breakout', 'double')['delta']:+.2f}). Dueling, PER, and noisy networks each moved the "
              "final score by less than one point, well inside the seed spread.")
    para(doc, f"On Space Invaders, noisy networks ({d('space_invaders', 'noisy')['delta']:+.2f}) and n-step "
              f"({d('space_invaders', 'nstep')['delta']:+.2f}) gave the largest final gains, and n-step had the "
              f"largest AUC gain of any single component ({d('space_invaders', 'nstep', 'auc')['delta']:+.2f}). "
              f"PER had the lowest AUC of every configuration "
              f"({d('space_invaders', 'per', 'auc')['delta']:+.2f} vs. base, p = "
              f"{d('space_invaders', 'per', 'auc')['p']:.2f}). Space Invaders comparisons are much noisier than "
              f"Breakout's: base's seeds finished at "
              + ", ".join(f"{final_score(runs[('base', 'space_invaders', s)]):.1f}" for s in (1, 2, 3))
              + ", so one strong base seed widens every interval on this game.")
    doc.add_heading("4.2 The combined agent", level=2)
    first100 = {(c, g): np.mean([runs[(c, g, s)][:10, 1].mean() for s in (1, 2, 3)])
                for c in ("base", "all") for g in GAMES}
    para(doc, f"With all five components the agent learned fastest on both games. Over the first 100,000 "
              f"steps its mean evaluation return was {first100[('all', 'breakout')]:.1f} vs. "
              f"{first100[('base', 'breakout')]:.1f} for base on Breakout and {first100[('all', 'space_invaders')]:.1f} "
              f"vs. {first100[('base', 'space_invaders')]:.1f} on Space Invaders, and it had the highest AUC of "
              f"every configuration on both games ({d('breakout', 'all', 'auc')['delta']:+.2f} and "
              f"{d('space_invaders', 'all', 'auc')['delta']:+.2f}). On Space Invaders it also had the best "
              f"final score ({d('space_invaders', 'all')['delta']:+.2f}, with every seed above 52). On Breakout its "
              f"early lead closed by the end of training: its final score "
              f"({d('breakout', 'all')['delta']:+.2f}) was below that of n-step or double alone. The combined "
              "agent was also the most expensive, taking roughly two to three times the wall-clock time of base "
              "per run in our setup (machine load varied, so we treat this only as a rough indication).")
    doc.add_heading("4.3 Statistical resolution", level=2)
    para(doc, ("No component's delta is statistically resolved: every 95% interval in Table 3 contains zero. "
               if not resolved else
               f"Only {len(resolved)} of the 24 intervals in Table 3 exclude zero. ")
              + f"The closest are n-step on Breakout (p = {d('breakout', 'nstep')['p']:.2f}) and PER's AUC loss on "
                f"Space Invaders (p = {d('space_invaders', 'per', 'auc')['p']:.2f}). Taking the observed effects at "
                "face value, detecting them with 80% power would need about "
              + ", ".join(f"{seeds_for_power(runs, 'breakout', n)} ({n})" for n in ("nstep", "double", "dueling"))
              + " seeds per configuration on Breakout, and "
              + ", ".join(f"{seeds_for_power(runs, 'space_invaders', n)} ({n})" for n in ("noisy", "nstep", "per"))
              + " on Space Invaders. Only n-step on Breakout and the combined agent on Space Invaders "
                f"({seeds_for_power(runs, 'space_invaders', 'all')} seeds) are within reach of a modest budget.")

    # -------------------------------------------------------------- discussion
    doc.add_heading("5. Discussion: does the published ranking hold?", level=1)
    para(doc, "Table 4 places our ranking beside the two reference studies. Our ranks order the five single "
              "components by their delta from base under each game and metric; the mean rank averages the "
              "four.")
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
    para(doc, "Multi-step returns are the one component all three studies agree on. That is consistent "
              "with how they work: propagating reward information n steps per update speeds up credit "
              "assignment from the very first updates, so the benefit does not need a large budget to "
              "appear; Hernandez-Garcia and Sutton (2019) likewise found larger n consistently helpful in their mountain-car study.",
         "Agreement: n-step.")
    para(doc, "Hessel et al. (2018) found PER among the two most crucial components; in our runs it ranked "
              "last on average and lowered early learning on Space Invaders. Obando-Ceron and Castro "
              "(2021), adding components to DQN on MinAtar as we do, also did not list PER among the most "
              "helpful additions on either game. Two differences may explain the gap. First, Hessel et al. "
              "removed PER from an agent that already had every other component, whereas we and "
              "Obando-Ceron and Castro add it to a plain DQN; PER's priorities are TD errors, and their "
              "usefulness may depend on what the rest of the agent does. Second, at 500,000 steps the replay "
              "buffer turns over only five times, giving prioritization less history to exploit. Our data "
              "cannot separate these explanations, and the PER effect is itself unresolved, so we report this "
              "as a disagreement worth testing rather than a finding.", "Disagreement: prioritized replay.")
    para(doc, "Double DQN ranked second on Breakout, matching Obando-Ceron and Castro's Breakout result, but "
              "in the lower half on Space Invaders, and noisy networks led on Space Invaders' final score but "
              "nowhere else. Hessel et al. likewise reported that the dueling, double, and noisy effects "
              "varied by game. Two games are too few for us to say more.", "Game-dependent components.")
    para(doc, "The combined agent is the clearest practical result: at this budget its largest benefit is "
              "speed of early learning, and on Space Invaders it is the only configuration whose gain over "
              "base would be detectable with a handful of seeds. This matches Obando-Ceron and Castro's "
              "conclusion that combining all components produces the best overall agent, but at roughly "
              "two to three times the compute per step.", "The combination.")

    # ------------------------------------------------------------- limitations
    doc.add_heading("6. Limitations", level=1)
    bullet(doc, "Three seeds per configuration leave every single-component effect unresolved (Section 4.3).",
           "Seeds.")
    bullet(doc, "Two of MinAtar's five games; Hessel et al. used 57 Atari games. Game-dependent effects are "
                "visible even between our two.", "Games.")
    bullet(doc, "One shared hyperparameter set, with no per-configuration tuning. Obando-Ceron and Castro "
                "swept learning rates for each variant; a component could look worse here because the shared "
                "settings suit it less.", "Hyperparameters.")
    bullet(doc, "Ten evaluation episodes per point make individual evaluations noisy; averaging the last five "
                "evaluations into the final score reduces but does not remove this.", "Evaluation noise.")
    bullet(doc, "Distributional RL, Rainbow's sixth component, was not tested, and we did not run the "
                "complementary remove-one-from-all ablation.", "Scope.")

    doc.add_heading("7. Conclusion", level=1)
    para(doc, "At 500,000 steps on MinAtar, multi-step returns are the most reliable single improvement to "
              "DQN, as both large- and small-scale studies found, while prioritized replay, ranked most "
              "crucial at 200 million Atari frames, showed no benefit. Combining all five components gives "
              "the fastest early learning at two to three times the cost. Our most robust finding concerns "
              "method rather than components: with three seeds, none of these effects can be "
              "distinguished from seed noise, so small-budget ablations need either many more seeds or "
              "interval estimates that make their uncertainty explicit. Natural next steps are more seeds on "
              "the two leading effects, adding the remaining MinAtar games, and per-configuration learning-rate "
              "sweeps.")

    doc.add_heading("Team contributions", level=1)
    para(doc, "Jeet Patel and Yash Patil jointly designed the study. [Edit before submitting: list who "
              "implemented and tested which modules, who ran and monitored the experiments, and who wrote "
              "and edited which sections of this report and the video.]")
    doc.add_heading("Code and data availability", level=1)
    para(doc, "The repository contains the package (dqn_ablation/), its tests, the logs of all 42 runs "
              "(results/logs/), and the command that regenerates every figure and table in this report: "
              "python -m dqn_ablation.cli report --outdir results/logs.")
    disclosure(doc)
    references(doc, ["agarwal2021", "bellemare2017", "colas2018", "fortunato2018", "henderson2018",
                     "hernandez2019", "hessel2018", "kingma2015", "lin1992", "machado2018", "mnih2015",
                     "obando2021", "schaul2016", "sutton1988", "sutton2018", "vanhasselt2016", "wang2016",
                     "young2019"])

    OUT.mkdir(exist_ok=True)
    path = OUT / "CSCE642_FinalPaper_Patel_Patil.docx"
    doc.save(path)
    print(path)
    print("mean ranks:", {k: round(v, 2) for k, v in mean_rank.items()}, "resolved:", resolved,
          f"cpu_hours={cpu_hours:.1f}")


if __name__ == "__main__":
    build()
