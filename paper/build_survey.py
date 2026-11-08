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
    p.add_run(how + " " + relation)


def change(doc, lead: str, text: str) -> None:
    """A change since the proposal, set in bold as the assignment asks."""
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(lead + " " + text).bold = True


def build() -> None:
    doc = new_document()
    title_block(doc, "Literature Survey")

    doc.add_heading("1. Current project plan", level=1)
    para(doc, "If you want to know which DQN improvements are worth your time, the usual answer comes from "
              "Rainbow (Hessel et al., 2018). It combined six extensions to the Deep Q-Network and ranked them "
              "by ablation. Obando-Ceron and Castro (2021) later redid the study on small environments, "
              "MinAtar among them. Both papers, though, trained on budgets that a student, or anyone "
              "prototyping on a laptop, simply does not have.")
    para(doc, "So our question is narrow: at 500,000 environment steps, does each improvement still contribute "
              "what the large-budget ranking says it should? We suspect not. n-step returns and Double "
              "Q-learning ought to help from the first update. One shortens credit assignment; the other "
              "corrects a bias that exists at initialization. Prioritized replay is a different story. It "
              "ranks transitions by TD error, which means little until the buffer is full and the errors "
              "actually differ. NoisyNets has its own delay, since it has to learn its exploration scale by "
              "gradient descent before it can beat a tuned ε-greedy schedule.")
    para(doc, "We wrote the agent ourselves in PyTorch. An ablation of implementation details should not "
              "quietly inherit some library's choices. Each component is a boolean flag on a single agent "
              "class, and all configurations share the same hyperparameters (γ = 0.99, Adam at 2.5 × 10⁻⁴, "
              "batch 32, replay capacity 100,000, learning starts at 5,000 steps, target sync every 1,000 "
              "steps, ε annealed 1.0 → 0.01 over 100,000 steps, Huber loss). Seven configurations (Table 1), "
              "two MinAtar games (Breakout and Space Invaders), three seeds: 42 runs of 500,000 steps. Every "
              "10,000 steps we play 10 greedy evaluation episodes. From those curves we report the final score "
              "(the mean of the last 10% of evaluations), the normalized area under the learning curve, the "
              "spread across seeds, and wall-clock cost. The headline number is each component's change "
              "relative to base, placed next to the published ranking. One more safeguard: before the sweep, "
              "a test has to show that base DQN clearly beats a random policy on Breakout. Unit tests can all "
              "pass while an agent learns nothing.")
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
    para(doc, "The question, the configurations, the games, the hyperparameters, and the metrics have not "
              "changed. Four things have:")
    change(doc, "Compute.", "We ran the whole grid on our own 4-core laptop CPU, about 94 CPU-hours, rather "
                            "than on free-tier cloud GPUs. It still cost nothing.")
    change(doc, "Statistics.", "The proposal promised to treat three-seed results as directional only. We now go "
                               "further: every component gets a Welch's t-test 95% confidence interval and "
                               "p-value against base, plus a power estimate of how many seeds its observed "
                               "effect would need (following Colas et al., 2018).")
    change(doc, "Correction.", "We got Rainbow's setup wrong in the proposal. It has six components, not five, "
                               "and its ablation ran over 200 million frames, not 10 million. We test five of "
                               "the six; Section 3 explains why distributional RL is left out.")
    change(doc, "Status.", "All 42 runs are finished. The results will go in the final report.")

    doc.add_heading("2. Foundations: temporal-difference learning and DQN", level=1)
    entry(doc, "Sutton (1988).",
          "This is where temporal-difference (TD) methods come from. Instead of waiting for the final "
          "outcome, a TD learner moves each prediction toward the next one, and TD(λ) slides between "
          "one-step bootstrapping and full Monte Carlo returns. On a random-walk prediction task, TD learned "
          "more efficiently than the supervised Widrow-Hoff rule.",
          "Every agent we train is a TD learner. Our nstep switch pushes the bootstrap point from one step "
          "out to three, which is a move along the same bias-variance axis this paper laid out.")
    entry(doc, "Sutton and Barto (2018).",
          "The textbook covers Q-learning (Ch. 6), n-step bootstrapping and its off-policy complications "
          "(Ch. 7), and why function approximation, bootstrapping, and off-policy learning become unstable "
          "together (Ch. 11).",
          "We used it as our reference for the update rules. Our 3-step targets are uncorrected n-step "
          "Q-learning, which the book shows is biased off-policy. Rainbow accepts that bias for a short "
          "horizon, and so do we.")
    entry(doc, "Lin (1992).",
          "Lin proposed experience replay. The agent keeps its past experiences and feeds them to the "
          "learner again and again, so rare or expensive experiences are not used once and thrown away. He "
          "paired it with neural-network reinforcement learners.",
          "Replay is exactly what our per configuration changes. Base samples uniformly from a "
          "100,000-transition buffer, Lin's idea at DQN scale, and per alters only how samples are drawn.")
    entry(doc, "Bellemare et al. (2013).",
          "The Arcade Learning Environment (ALE) wraps Atari 2600 games behind a common interface. The "
          "paper reports benchmark results on over 55 games, including SARSA(λ) agents built on "
          "hand-designed feature sets.",
          "Every ranking we test was measured on ALE. We don't use it: one ALE run at a meaningful budget "
          "would eat our entire compute budget. MinAtar keeps the game logic for a fraction of the cost.")
    entry(doc, "Mnih et al. (2013).",
          "The first agent to learn Q-values straight from pixels. A convolutional network takes 84 × 84 × 4 "
          "stacks of preprocessed frames and outputs one value per action, trained by Q-learning on "
          "minibatches of 32 drawn from replay, with RMSProp. It beat earlier methods on six of seven games "
          "and a human expert on three.",
          "Our base agent keeps the recipe (one network for all action values, minibatches of 32 from "
          "replay). What changes is the input: MinAtar's 10 × 10 object channels instead of a pixel "
          "pipeline.")
    entry(doc, "Mnih et al. (2015).",
          "DQN proper. Two additions made it work at scale: a separate target network, copied from the "
          "online network every so often and used for the bootstrap targets, and a clipped TD error. "
          "Trained for 50 million frames per game, it reached human-level control across 49 games.",
          "This is our base configuration. The target network syncs every 1,000 steps, and our Huber loss "
          "does what error clipping did to the gradient. We differ in network size, in the optimizer (Adam), "
          "and above all in budget: 500,000 steps.")
    entry(doc, "Kingma and Ba (2015).",
          "Adam gives each parameter its own step size, based on running estimates of the gradient's first "
          "and second moments, corrected for their bias toward zero early in training.",
          "All our configurations use Adam at one shared learning rate. Rainbow used Adam too, at 6.25 × "
          "10⁻⁵ with ε = 1.5 × 10⁻⁴. We don't retune per configuration. That keeps the comparison clean, "
          "but it could favor some components over others, and we should be upfront about that.")
    entry(doc, "Machado et al. (2018).",
          "A deterministic emulator lets an agent memorize action sequences, and this paper showed it. "
          "Their fix was sticky actions: with probability ς the environment repeats the previous action "
          "instead of the chosen one (ς = 0.25 in their experiments). They recommended sticky actions as a "
          "standard protocol, along with reporting performance at fixed points during training.",
          "We inherit sticky actions through MinAtar, which uses probability 0.1. And we report evaluation "
          "scores every 10,000 steps across the full run, which follows their reporting advice.")

    doc.add_heading("3. The improvements we ablate", level=1)
    entry(doc, "van Hasselt et al. (2016): Double DQN.",
          "DQN overestimates action values, sometimes badly, because the max in its target both picks an "
          "action and scores it with the same noisy estimates. Double DQN splits the two jobs. The online "
          "network picks a′ = argmaxₐ Q(s′, a; θ); the target network scores it, Q(s′, a′; θ⁻). "
          "Overestimates dropped, and scores improved across the 49 games DQN had been tested on.",
          "Our double flag changes that one line of the target computation and nothing else. We expected it "
          "to help early, since a random initialization produces overestimates from the very first update.")
    entry(doc, "Wang et al. (2016): dueling networks.",
          "After the convolutional layers, the network splits into two streams: a state value V(s) and an "
          "advantage A(s, a). They recombine as Q = V + (A − meanₐ A). Subtracting the mean is what makes "
          "the split identifiable. The authors also rescaled the gradient entering the last convolutional "
          "layer, clipped gradient norms at 10, and tested on 57 Atari games.",
          "We use the same mean-subtracted combination, with two 128-unit streams on top of MinAtar's single "
          "convolutional layer. We skip both the rescaling and the clipping, on purpose, so that dueling "
          "differs from base in the head and nowhere else.")
    entry(doc, "Schaul et al. (2016): prioritized experience replay.",
          "Transition i is sampled with probability P(i) = pᵢ^α / Σₖ pₖ^α, where pᵢ = |δᵢ| + ε in the "
          "proportional variant or 1/rank(i) in the rank-based one. A new transition enters with the maximum "
          "priority, so it gets replayed at least once. The sampling bias is undone with importance-sampling "
          "weights (N·P(i))^(−β), normalized by their maximum, with β annealed to 1. A sum-tree makes "
          "proportional sampling fast. Their best proportional settings were α = 0.6 and β₀ = 0.4, with the "
          "step size cut by a factor of four, and the method beat uniform replay on 41 of 49 games.",
          "Our implementation is the proportional variant: sum-tree, max-priority insertion, annealed IS "
          "weights, with Rainbow's α = 0.5 and β 0.4 → 1. One difference matters. Schaul et al. lowered the "
          "learning rate for PER; we don't, because our design fixes every hyperparameter. If PER looks weak "
          "in our results, this is one of the first places we would look.")
    entry(doc, "Hernandez-Garcia and Sutton (2019): multi-step DQN targets.",
          "They plugged n-step Q-learning, Sarsa, Tree Backup, Q(σ), and Retrace into a DQN-like "
          "architecture on mountain car and ran enough independent runs to support statistical tests. "
          "Longer backups (larger n) improved performance consistently, across every algorithm. Off-policy "
          "correction, on the other hand, could hurt Sarsa and Q(σ).",
          "No other paper we found gives as direct support for our guess that n-step returns pay off at a "
          "small budget. We use uncorrected n-step Q-learning with n = 3, as Rainbow did, and test it on two "
          "MinAtar games rather than one classic-control task.")
    entry(doc, "Fortunato et al. (2018): NoisyNets.",
          "Each linear layer becomes y = (μ_w + σ_w ⊙ ε_w)x + μ_b + σ_b ⊙ ε_b. The μ and σ are learned, ε is "
          "freshly sampled noise, and exploration comes from the perturbed policy instead of ε-greedy. For "
          "DQN the authors used factorised Gaussian noise (one noise variable per input and one per output), "
          "with μ initialized uniformly in ±1/√p and σ set to σ₀/√p, σ₀ = 0.5.",
          "Our noisy layers copy this factorised scheme and initialization, resample noise every training "
          "step, and evaluate with the mean weights. Since σ has to be learned before exploration is scaled "
          "sensibly, NoisyNets is the component we most expected to need a longer run.")
    entry(doc, "Bellemare et al. (2017): distributional RL.",
          "Rather than a single expected return, the agent learns a categorical distribution over returns "
          "on a fixed support of N atoms between V_MIN and V_MAX. The Bellman update is applied to the whole "
          "distribution, projected back onto the support, and trained by minimizing the cross-entropy term "
          "of the KL divergence. The 51-atom agent, C51, did best.",
          "We leave it out, for two reasons. It swaps out the network's output and the loss instead of "
          "adding a module, so it doesn't fit a one-factor-at-a-time design built on a scalar-Q base. And it "
          "would add 12 runs to a grid already at the edge of our compute.")

    doc.add_heading("4. Studies that combine and rank the improvements", level=1)
    entry(doc, "Hessel et al. (2018): Rainbow.",
          "Rainbow puts all six extensions into one agent: multi-step distributional targets, Double-style "
          "action selection, prioritization by the KL loss, a dueling distributional head, and noisy layers. "
          "Training used Adam (learning rate 6.25 × 10⁻⁵), n = 3, priority exponent 0.5, and β annealed "
          "0.4 → 1, on 57 Atari games for 200 million frames. To rank the parts, the authors took the full "
          "agent and removed one component at a time. Prioritized replay and multi-step learning came out "
          "as the two most crucial, in their word. Distributional RL came next. Dropping NoisyNets also "
          "hurt. Dropping dueling or Double Q-learning made no significant difference in aggregate.",
          "That ranking is what we put to the test, with three differences. We add one component at a time "
          "to vanilla DQN rather than removing one from the full agent. Our budget is 500,000 steps on "
          "MinAtar, not 200 million Atari frames. And distributional RL is out. We do copy Rainbow's n, α, "
          "and β, so at least the components themselves match.")
    entry(doc, "Obando-Ceron and Castro (2021): Revisiting Rainbow.",
          "Their argument is that small environments can still teach us something. Working from the "
          "Dopamine framework, they repeated the Rainbow study on four classic-control tasks (CartPole, "
          "Acrobot, LunarLander, MountainCar) and on MinAtar, both adding each component to DQN and removing "
          "each from Rainbow. Component effects shifted from one environment to the next, but the full "
          "combination gave the best agent overall. Added to DQN on MinAtar, the biggest helpers were "
          "multi-step and Double on Breakout, and distributional and multi-step on Space Invaders. A side "
          "result surprised them: training DQN with mean-squared error instead of the usual Huber loss was "
          "better in every environment they tried. Each MinAtar agent took about 12 to 14 hours on a P100 "
          "GPU.",
          "Of everything we read, this is closest to our project, and our add-one design mirrors their "
          "DQN-plus-one-component experiments. Where we part ways: our budget (500,000 steps on a laptop "
          "CPU), confidence intervals and a power analysis for every comparison, and our own implementation. "
          "We stayed with the Huber loss to remain comparable with DQN and Rainbow, though their MSE result "
          "makes us wonder how much that choice costs.")

    table(doc, ["", "Hessel et al. (2018)", "Obando-Ceron & Castro (2021)", "This project"], [
        ["Environments", "57 Atari games", "4 classic control + MinAtar", "MinAtar Breakout, Space Invaders"],
        ["Budget", "200M frames", "~12–14 GPU-hours per MinAtar agent", "500K steps, ~1–6 CPU-hours per run"],
        ["Ablation", "remove one from Rainbow", "add one to DQN; remove one from Rainbow", "add one to DQN"],
        ["Components", "6", "6", "5 (no distributional)"],
        ["Statistics", "median scores", "per-component comparisons", "Welch 95% CIs, p-values, power estimate"],
    ], "Table 2. How our project differs from the two ranking studies.")

    doc.add_heading("5. MinAtar as a low-cost testbed", level=1)
    entry(doc, "Young and Tian (2019).",
          "MinAtar shrinks five Atari games (Asterix, Breakout, Freeway, Seaquest, Space Invaders) down to a "
          "10 × 10 grid, with one binary channel per object type. With the representation problem gone, the "
          "behavioral challenges of the games remain, and thorough experiments become affordable. MinAtar "
          "uses sticky actions at probability 0.1. Its reference DQN is small: one convolutional layer "
          "(16 filters, 3 × 3, stride 1) and one 128-unit hidden layer. The baselines, DQN and online "
          "actor-critic with eligibility traces, trained for 5 million frames.",
          "We use its Breakout and Space Invaders and its reference network, unchanged. Our 500,000 steps "
          "are a tenth of the standard budget. That is the whole point: to test the ranking at a budget "
          "students actually use.")

    doc.add_heading("6. Evaluating deep RL with few runs", level=1)
    entry(doc, "Henderson et al. (2018).",
          "Hyperparameters, network architecture, reward scale, codebase, environment, even the random seed: "
          "all of them move deep RL results. The experiment that stuck with us split ten runs of one "
          "algorithm into two groups of five and got statistically different learning curves from the "
          "seeds alone. The authors called for significance testing and complete reporting.",
          "This paper is why our hyperparameters are identical across configurations (a unit test enforces "
          "it) and why every mean we report comes with its seed spread. Three seeds is fewer than their "
          "groups of five. We treat our rankings as hypotheses for exactly that reason.")
    entry(doc, "Colas et al. (2018).",
          "Comparing two algorithms is a statistical test, they argue, with Type I and Type II error rates "
          "like any other. They recommend Welch's t-test, which drops the equal-variance assumption and takes "
          "its degrees of freedom from the Welch-Satterthwaite equation, or bootstrap confidence intervals. "
          "They also show how a power analysis tells you how many seeds you need to detect an effect of a "
          "given size.",
          "We follow their procedure directly. Each component is compared with base by Welch's t-test, and "
          "from the observed effect sizes we estimate how many seeds each comparison would need for 80% "
          "power.")
    entry(doc, "Agarwal et al. (2021).",
          "Using the Atari 100k benchmark as a case study, they showed that point estimates from a handful "
          "of runs can flip a conclusion. Their remedy is interval estimates from stratified bootstrap "
          "confidence intervals, performance profiles, and robust aggregates like the interquartile mean.",
          "We have the same small-run problem, only more so. With two games and three seeds, an "
          "interquartile mean across games tells you nothing, so we stick to per-game interval estimates "
          "and say so plainly whenever an interval includes zero.")

    doc.add_heading("7. The gap our project addresses", level=1)
    para(doc, "Both ranking studies spent far more compute than a course project or a quick prototype can, and "
              "both found that component effects depend on the environment.")
    para(doc, "What we could not find was a study that measures the components at a few hundred thousand "
              "steps, where many practitioners actually stop, or one that asks whether three seeds can rank "
              "them at all. That is the gap we aim at, with one controlled implementation, Rainbow's own "
              "component settings, and the statistical reporting that Henderson et al. (2018), Colas et al. "
              "(2018), and Agarwal et al. (2021) recommend. Sections 2 to 6 will become the related-work "
              "section of our final report.")

    disclosure(doc)
    references(doc, list(REFERENCES))

    OUT.mkdir(exist_ok=True)
    path = OUT / "CSCE642_LiteratureSurvey_Patel_Patil.docx"
    doc.save(path)
    print(path)


if __name__ == "__main__":
    build()
