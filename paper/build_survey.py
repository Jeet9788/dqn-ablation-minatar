"""Build the literature survey: deliverables/CSCE642_LiteratureSurvey_Patel_Patil.docx

The assignment asks for (1) a summary of current plans, with any change since
the proposal in bold or a clearly marked section, and (2) at least 10
references, each discussed technically and compared with our project.
"""
from __future__ import annotations

from common import OUT, REFERENCES, disclosure, new_document, para, references, table, title_block


def entry(doc, lead: str, how: str, relation: str) -> None:
    """One reference: what it does and how, then how our project compares."""
    p = doc.add_paragraph()
    p.add_run(lead + " ").bold = True
    p.add_run(how + " ")
    p.add_run("Relation to our project: ").italic = True
    p.add_run(relation)


def change(doc, lead: str, text: str) -> None:
    """A change since the proposal, set in bold as the assignment asks."""
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(lead + " " + text).bold = True


def build() -> None:
    doc = new_document()
    title_block(doc, "Literature Survey")

    doc.add_heading("1. Current project plan", level=1)
    para(doc, "Rainbow (Hessel et al., 2018) combined six extensions to the Deep Q-Network (DQN) and ranked "
              "them by ablation, and that ranking is the field's standard guidance on which improvements are "
              "worth implementing. Obando-Ceron and Castro (2021) repeated the study on small environments, "
              "including MinAtar. Both used budgets far beyond what a student or a quick prototype can afford. "
              "Our question is: at 500,000 environment steps, does each DQN improvement's contribution match "
              "the ranking established at large budgets? We expect it may not. n-step returns and Double "
              "Q-learning should help from the first update, since one shortens credit assignment and the "
              "other corrects a bias present at initialization, while prioritized replay needs a populated "
              "buffer with real spread in TD error, and NoisyNets must learn its exploration scale by gradient "
              "descent before it can beat a tuned epsilon-greedy schedule.")
    para(doc, "We wrote the agent from scratch in PyTorch so that an ablation of implementation components does "
              "not inherit another library's choices. Each component is a boolean flag on one agent class, and "
              "every configuration shares identical hyperparameters (γ = 0.99, Adam at 2.5 × 10⁻⁴, batch 32, "
              "replay capacity 100,000, learning starts at 5,000 steps, target sync every 1,000 steps, ε "
              "annealed 1.0 → 0.01 over 100,000 steps, Huber loss). We train seven configurations (Table 1) on "
              "MinAtar Breakout and Space Invaders with three seeds each: 42 runs of 500,000 steps. We "
              "evaluate 10 greedy episodes every 10,000 steps and report final score (mean of the last 10% of "
              "evaluations), normalized area under the learning curve, seed spread, and wall-clock cost. The "
              "primary result is each component's change relative to base, set beside the published ranking. "
              "Before the sweep, a test checks that base DQN clearly beats a random policy on Breakout.")
    table(doc, ["Config", "Adds to vanilla DQN", "Source"], [
        ["base", "nothing (uniform replay, 1-step targets, ε-greedy)", "Mnih et al. (2015)"],
        ["double", "Double Q-learning targets", "van Hasselt et al. (2016)"],
        ["dueling", "value/advantage head", "Wang et al. (2016)"],
        ["per", "proportional prioritized replay (α = 0.5, β 0.4 → 1)", "Schaul et al. (2016)"],
        ["nstep", "3-step returns", "Sutton (1988); Hessel et al. (2018)"],
        ["noisy", "factorised NoisyNets (σ₀ = 0.5) instead of ε-greedy", "Fortunato et al. (2018)"],
        ["all", "all five together", "Hessel et al. (2018)"],
    ], "Table 1. The seven configurations, each trained on Breakout and Space Invaders with three seeds.")

    doc.add_heading("1.1 Changes since the proposal", level=2)
    para(doc, "The research question, configurations, games, hyperparameters, and metrics are unchanged. The "
              "changes are:")
    change(doc, "Compute.", "We ran the full grid on our own 4-core laptop CPU (about 94 CPU-hours) instead of "
                            "free-tier cloud GPUs. The project still costs nothing.")
    change(doc, "Statistics.", "The proposal said we would treat three-seed results as directional only. We now "
                               "also report, for every component, a Welch's t-test 95% confidence interval and "
                               "p-value against base, and a power estimate of how many seeds each observed "
                               "effect would need (following Colas et al., 2018).")
    change(doc, "Correction.", "The proposal said Rainbow ablated five improvements at 10 million frames. Rainbow "
                               "has six components, ablated over 200 million frames; we test five of them "
                               "(distributional RL is excluded, Section 3).")
    change(doc, "Status.", "All 42 runs have finished. Results will appear in the final report.")

    doc.add_heading("2. Foundations: temporal-difference learning and DQN", level=1)
    entry(doc, "Sutton (1988).",
          "Introduced temporal-difference (TD) methods, which update a prediction toward the next prediction "
          "rather than toward the final outcome, and the TD(λ) family that interpolates between one-step "
          "bootstrapping and Monte Carlo returns. On a random-walk prediction task TD learned more efficiently "
          "than the supervised (Widrow-Hoff) rule.",
          "Every agent we train is a TD learner. Our nstep switch moves the bootstrap point from one step to "
          "three along exactly the bias-variance axis this paper introduced.")
    entry(doc, "Sutton and Barto (2018).",
          "The standard textbook treatment of Q-learning (Ch. 6), n-step bootstrapping and its off-policy "
          "issues (Ch. 7), and the instability of combining function approximation, bootstrapping, and "
          "off-policy learning (Ch. 11).",
          "We use it as the reference for the update rules we implement. Our 3-step targets are uncorrected "
          "n-step Q-learning, which the book shows is off-policy-biased; like Rainbow, we accept that bias for "
          "a short horizon.")
    entry(doc, "Lin (1992).",
          "Proposed experience replay: the agent stores past experiences and repeatedly presents them to the "
          "learner, so that rare or costly experiences are reused, and combined it with neural-network "
          "reinforcement learners.",
          "Replay is the part of DQN our per configuration modifies. Base samples a 100,000-transition buffer "
          "uniformly, which is Lin's idea at DQN scale; per changes only the sampling distribution.")
    entry(doc, "Bellemare et al. (2013).",
          "Built the Arcade Learning Environment (ALE), an interface to Atari 2600 games, and reported "
          "benchmark results on over 55 games, including SARSA(λ) agents with hand-designed feature sets.",
          "ALE is where all the rankings we test were measured. We do not use it, because a single ALE run at "
          "a meaningful budget would exceed our whole compute budget; MinAtar keeps its game logic at a "
          "fraction of the cost.")
    entry(doc, "Mnih et al. (2013).",
          "First learned Q-values directly from pixels with a convolutional network: inputs are 84 × 84 × 4 "
          "stacks of preprocessed frames, the network outputs one value per action, and it is trained by "
          "Q-learning on minibatches of 32 sampled from replay, with RMSProp. It outperformed prior methods on "
          "six of seven games and beat a human expert on three.",
          "Our base agent keeps this recipe (one network outputs all action values, minibatch 32 from replay) "
          "but replaces the pixel pipeline with MinAtar's 10 × 10 object channels.")
    entry(doc, "Mnih et al. (2015).",
          "Scaled the approach into DQN by adding a separate target network, copied from the online network "
          "periodically and used to compute bootstrap targets, and by clipping the TD error; trained for 50 "
          "million frames per game, it reached human-level control across 49 games.",
          "This is our base configuration: a target network synced every 1,000 steps, and a Huber loss, which "
          "has the same effect as clipping the error's gradient. We differ in network size, optimizer (Adam), "
          "and budget (500,000 steps).")
    entry(doc, "Kingma and Ba (2015).",
          "Adam adapts a per-parameter step size from running estimates of the gradient's first and second "
          "moments, with a correction for their bias toward zero early in training.",
          "We train every configuration with Adam at one shared learning rate. Rainbow also used Adam, but "
          "with learning rate 6.25 × 10⁻⁵ and ε = 1.5 × 10⁻⁴; we do not retune per configuration, which keeps "
          "the comparison clean but may favor some components.")
    entry(doc, "Machado et al. (2018).",
          "Revisited ALE evaluation practice and showed that a deterministic emulator lets agents memorize "
          "action sequences. They introduced sticky actions, where with probability ς the environment repeats "
          "the previous action instead of the chosen one (their experiments use ς = 0.25), recommended them as "
          "a standard protocol, and recommended reporting performance at fixed points during training.",
          "MinAtar, and therefore our environments, uses sticky actions at probability 0.1. We report "
          "evaluation scores every 10,000 steps across the whole run, in line with their reporting advice.")

    doc.add_heading("3. The improvements we ablate", level=1)
    entry(doc, "van Hasselt et al. (2016): Double DQN.",
          "Showed that DQN substantially overestimates action values on some Atari games, because the max in "
          "the target both selects and evaluates an action with the same noisy estimates. Double DQN decouples "
          "the two: the online network selects a′ = argmaxₐ Q(s′, a; θ), and the target network evaluates it, "
          "Q(s′, a′; θ⁻). It reduced overestimates and improved scores across the 49 games DQN was tested on.",
          "Our double flag changes exactly this one line of the target computation and nothing else. We "
          "expected it to help early, since overestimation from a random initialization is present from the "
          "first update.")
    entry(doc, "Wang et al. (2016): dueling networks.",
          "Split the network after the convolutional layers into a state-value stream V(s) and an advantage "
          "stream A(s, a), combined as Q = V + (A − meanₐ A); subtracting the mean makes the split "
          "identifiable. They also rescaled the gradient entering the last convolutional layer and clipped "
          "gradient norms to 10, and evaluated on 57 Atari games.",
          "Our dueling head uses the same mean-subtracted combination, with two 128-unit streams on top of "
          "MinAtar's single convolutional layer. We apply neither the gradient rescaling nor gradient "
          "clipping, so that dueling differs from base only in the head.")
    entry(doc, "Schaul et al. (2016): prioritized experience replay.",
          "Sample transition i with probability P(i) = pᵢ^α / Σₖ pₖ^α, where pᵢ = |δᵢ| + ε (proportional) or "
          "1/rank(i) (rank-based). New transitions get the maximum priority so each is replayed at least once, "
          "and the bias is corrected by importance-sampling weights (N·P(i))^(−β), normalized by their "
          "maximum, with β annealed to 1. Proportional sampling uses a sum-tree. The best proportional "
          "settings were α = 0.6, β₀ = 0.4, with the step size reduced by a factor of four, and the method "
          "beat uniform replay on 41 of 49 games.",
          "We implement the proportional variant with a sum-tree, max-priority insertion, and annealed IS "
          "weights, using Rainbow's α = 0.5 and β 0.4 → 1. Unlike Schaul et al. we do not lower the learning "
          "rate for PER, because our design holds every hyperparameter fixed; this is one reason PER could "
          "look weaker in our setting.")
    entry(doc, "Hernandez-Garcia and Sutton (2019): multi-step DQN targets.",
          "Combined n-step Q-learning, Sarsa, Tree Backup, Q(σ), and Retrace with a DQN-like architecture on "
          "mountain car, with enough independent runs for statistical tests. Increasing the backup length n "
          "consistently improved performance across all algorithms, and off-policy correction could hurt "
          "Sarsa and Q(σ).",
          "This is the closest prior evidence for our hypothesis that n-step returns pay off at a small "
          "budget. We use uncorrected n-step Q-learning with n = 3, as Rainbow did, and test it on two "
          "MinAtar games instead of one classic-control task.")
    entry(doc, "Fortunato et al. (2018): NoisyNets.",
          "Replace linear layers with y = (μ_w + σ_w ⊙ ε_w)x + μ_b + σ_b ⊙ ε_b, where μ and σ are learned and "
          "ε is resampled noise, so exploration comes from the perturbed policy rather than ε-greedy. For DQN "
          "they use factorised Gaussian noise (one noise variable per input and per output) and initialize μ "
          "uniformly in ±1/√p and σ to σ₀/√p with σ₀ = 0.5.",
          "Our noisy layers follow this factorised scheme and initialization exactly, resample noise every "
          "training step, and evaluate with the mean weights. Because σ must be learned before exploration "
          "is well scaled, NoisyNets is the component we most expected to need a longer budget.")
    entry(doc, "Bellemare et al. (2017): distributional RL.",
          "Learn a categorical distribution over returns on a fixed support of N atoms between V_MIN and "
          "V_MAX, apply the Bellman update to the distribution, project it back onto the support, and "
          "minimize the cross-entropy term of the KL divergence; the 51-atom agent (C51) performed best.",
          "We exclude it. It replaces the network output and the loss rather than adding a module, so it "
          "does not fit a one-factor-at-a-time design built on a scalar-Q base, and it would add 12 more runs "
          "to a grid already at our compute limit.")

    doc.add_heading("4. Studies that combine and rank the improvements", level=1)
    entry(doc, "Hessel et al. (2018): Rainbow.",
          "Integrated all six extensions into one agent: multi-step distributional targets, Double-style "
          "action selection, prioritization by the KL loss, a dueling distributional head, and noisy layers. "
          "It was trained with Adam (learning rate 6.25 × 10⁻⁵), n = 3, priority exponent 0.5, and β annealed "
          "0.4 → 1, on 57 Atari games for 200 million frames. To rank the components, they removed one at a "
          "time from the full agent. Prioritized replay and multi-step learning were the two most crucial; "
          "distributional RL ranked next, removing NoisyNets also hurt, and removing dueling or Double "
          "Q-learning made no significant aggregate difference.",
          "This is the ranking we test. We differ in three ways: our ablation adds one component at a time to "
          "vanilla DQN instead of removing one from the full agent, our budget is 500,000 steps on MinAtar "
          "instead of 200 million Atari frames, and we exclude distributional RL. We copy Rainbow's n, α, and "
          "β so the components themselves match.")
    entry(doc, "Obando-Ceron and Castro (2021): Revisiting Rainbow.",
          "Argued that small environments still yield scientific insight. Building on the Dopamine framework, "
          "they repeated the Rainbow study on four classic-control tasks (CartPole, Acrobot, LunarLander, "
          "MountainCar) and on MinAtar, both adding each component to DQN and removing each from Rainbow. "
          "Component effects varied by environment, and combining all of them gave the best overall agent. "
          "Added to DQN on MinAtar, the most helpful were multi-step and Double on Breakout and distributional "
          "and multi-step on Space Invaders. They also found that training DQN with a mean-squared-error loss "
          "beat the usual Huber loss in every environment they tried. Each MinAtar agent took about 12 to 14 "
          "hours on a P100 GPU.",
          "This is the study closest to ours, and our add-one design mirrors their DQN-plus-one-component "
          "experiments. We differ in budget (500,000 steps on a laptop CPU), in reporting confidence "
          "intervals and a power analysis for every comparison, and in using our own implementation. We keep "
          "the Huber loss for comparability with DQN and Rainbow, while noting their finding.")

    table(doc, ["", "Hessel et al. (2018)", "Obando-Ceron & Castro (2021)", "This project"], [
        ["Environments", "57 Atari games", "4 classic control + MinAtar", "MinAtar Breakout, Space Invaders"],
        ["Budget", "200M frames", "~12–14 GPU-hours per MinAtar agent", "500K steps, ~1–6 CPU-hours per run"],
        ["Ablation", "remove one from Rainbow", "add one to DQN; remove one from Rainbow", "add one to DQN"],
        ["Components", "6", "6", "5 (no distributional)"],
        ["Statistics", "median scores", "per-component comparisons", "Welch 95% CIs, p-values, power estimate"],
    ], "Table 2. How our project differs from the two ranking studies.")

    doc.add_heading("5. MinAtar as a low-cost testbed", level=1)
    entry(doc, "Young and Tian (2019).",
          "Introduced MinAtar: miniature versions of five Atari games (Asterix, Breakout, Freeway, Seaquest, "
          "Space Invaders) on a 10 × 10 grid with one binary channel per object type. Removing the "
          "representation problem keeps the games' behavioral challenges while making thorough experiments "
          "affordable. MinAtar adopts sticky actions at probability 0.1. Its reference DQN has one "
          "convolutional layer (16 filters, 3 × 3, stride 1) and one 128-unit hidden layer, and the baselines "
          "(DQN and online actor-critic with eligibility traces) were trained for 5 million frames.",
          "We use MinAtar's Breakout and Space Invaders and exactly its reference network. Our 500,000-step "
          "budget is a tenth of its standard budget, which is the point of the project: to test the ranking "
          "at a budget a student actually uses.")

    doc.add_heading("6. Evaluating deep RL with few runs", level=1)
    entry(doc, "Henderson et al. (2018).",
          "Showed that hyperparameters, network architecture, reward scale, codebase, environment, and even "
          "the random seed change deep RL results. In one experiment they split ten runs of the same "
          "algorithm into two sets of five and obtained statistically different learning curves from the "
          "seeds alone. They argued for significance testing and complete reporting.",
          "This is why our design holds every hyperparameter fixed across configurations, enforced by a unit "
          "test, and why we report seed spread with every mean. Our 3-seed design is smaller than their "
          "5-seed groups, so we read our rankings as hypotheses.")
    entry(doc, "Colas et al. (2018).",
          "Framed the comparison of two algorithms as a statistical test with Type I and Type II error rates, "
          "recommended Welch's t-test (which does not assume equal variances, with degrees of freedom from "
          "the Welch-Satterthwaite equation) or bootstrap confidence intervals, and showed how a power "
          "analysis chooses the number of seeds needed to detect an effect of a given size.",
          "We follow this procedure directly: each component is compared with base by Welch's t-test, and we "
          "estimate from the observed effect sizes how many seeds each comparison would need for 80% power.")
    entry(doc, "Agarwal et al. (2021).",
          "Showed, in a case study on the Atari 100k benchmark, that point estimates from a handful of runs "
          "can reverse conclusions. They advocated interval estimates from stratified bootstrap confidence "
          "intervals, performance profiles, and robust aggregates such as the interquartile mean.",
          "Our setting has the same small-run problem. With two games and three seeds, aggregates across "
          "games such as the interquartile mean are not meaningful, so we use per-game interval estimates "
          "instead and state plainly when an interval includes zero.")

    doc.add_heading("7. The gap our project addresses", level=1)
    para(doc, "Both ranking studies used budgets far larger than a course project or a quick prototype can afford, "
              "and both found that component effects depend on the environment. No study we found measures "
              "the components at a few hundred thousand steps, where many practitioners stop, or reports "
              "whether three seeds are enough to rank them at all. Our project fills that gap with one "
              "controlled implementation, the same component settings as Rainbow, and the statistical "
              "reporting that Henderson et al. (2018), Colas et al. (2018), and Agarwal et al. (2021) "
              "recommend. We will reuse Sections 2 to 6 as the related-work section of our final report.")

    disclosure(doc)
    references(doc, list(REFERENCES))

    OUT.mkdir(exist_ok=True)
    path = OUT / "CSCE642_LiteratureSurvey_Patel_Patil.docx"
    doc.save(path)
    print(path)


if __name__ == "__main__":
    build()
