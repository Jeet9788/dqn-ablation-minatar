"""Build the literature survey: deliverables/CSCE642_LiteratureSurvey_Patel_Patil.docx"""
from __future__ import annotations

from common import OUT, REFERENCES, bullet, disclosure, new_document, para, references, table, title_block


def build() -> None:
    doc = new_document()
    title_block(doc, "Literature Survey")

    doc.add_heading("1. Scope", level=1)
    para(doc, "Our project measures how much each of five standard improvements to the Deep Q-Network (DQN) "
              "contributes when an agent is trained for only 500,000 environment steps, and whether the "
              "ranking of those improvements matches the one reported at much larger budgets. This survey "
              "covers the work the project builds on in four groups: (1) the DQN algorithm and the Atari "
              "benchmark it was developed on, (2) the five improvements we ablate, (3) the studies that "
              "combined and ranked them, and (4) the methodological literature on how to compare deep RL "
              "agents reliably with few training runs. We close with the gap our project addresses.")

    doc.add_heading("2. Deep Q-Networks and the Atari benchmark", level=1)
    para(doc, "The Arcade Learning Environment (ALE) made Atari 2600 games a common evaluation platform for "
              "general agents (Bellemare et al., 2013). Mnih et al. (2013) first trained a convolutional "
              "network with Q-learning directly from ALE pixels, and Mnih et al. (2015) scaled the approach "
              "into DQN, reaching human-level control across a large set of Atari games. DQN rests on two "
              "stabilizing devices: experience replay, which stores past transitions and trains on random "
              "samples of them, an idea that goes back to Lin (1992); and a periodically updated target "
              "network used to compute bootstrap targets. Machado et al. (2018) later revisited ALE "
              "evaluation practice and recommended sticky actions, where the environment repeats the "
              "previous action with some probability, so that agents cannot exploit determinism. Sutton and "
              "Barto (2018) give the textbook treatment of the Q-learning and bootstrapping ideas involved.")

    doc.add_heading("3. The five improvements we ablate", level=1)
    para(doc, "van Hasselt et al. (2016) showed that DQN substantially overestimates action values on some "
              "Atari games, and adapted Double Q-learning to deep networks by letting the online network "
              "select the next action while the target network evaluates it. The change reduced the "
              "overestimates and improved scores on several games.", "Double DQN.")
    para(doc, "Wang et al. (2016) split the network head into two streams, one estimating the state value "
              "and one estimating the advantage of each action, recombined into Q-values. They report better "
              "policy evaluation when many actions have similar values, without changing the underlying RL "
              "algorithm.", "Dueling networks.")
    para(doc, "Schaul et al. (2016) replaced uniform replay sampling with sampling in proportion to each "
              "transition's temporal-difference error, correcting the resulting bias with importance-sampling "
              "weights. DQN with prioritized replay outperformed DQN with uniform replay on 41 of 49 Atari "
              "games.", "Prioritized experience replay (PER).")
    para(doc, "Multi-step targets bootstrap after n rewards instead of one, trading bias for variance; the "
              "idea originates in temporal-difference learning (Sutton, 1988; Sutton & Barto, 2018, ch. 7). "
              "Hernandez-Garcia and Sutton (2019) studied n-step variants inside a DQN-like architecture with "
              "enough runs for statistical tests, and found that increasing the backup length n consistently "
              "improved performance across algorithms in their task.", "Multi-step (n-step) returns.")
    para(doc, "Fortunato et al. (2018) added learned, parametric noise to the network weights so that "
              "exploration comes from the perturbed policy itself; replacing epsilon-greedy with NoisyNets "
              "gave substantially higher scores on a wide range of Atari games.", "Noisy networks.")
    para(doc, "Rainbow also includes distributional RL (Bellemare et al., 2017), which learns the full "
              "return distribution rather than its mean. We leave it out to keep the grid within our compute "
              "budget, and because it replaces the network's output and loss rather than adding to them, "
              "which makes it the hardest of the six to compare one-for-one; Obando-Ceron and Castro (2021) "
              "also found that adding it on its own to DQN can hurt performance.", "Excluded: distributional RL.")

    doc.add_heading("4. Combining and ranking the improvements", level=1)
    para(doc, "Hessel et al. (2018) combined all six extensions into Rainbow, which set the state of the art "
              "on Atari, and ran an ablation that removed one component at a time from the full agent over "
              "200 million frames. Prioritized replay and multi-step learning were the two most crucial "
              "components: removing either caused a large drop in median performance. Distributional RL "
              "ranked next, and removing NoisyNets also lowered median performance. Removing the dueling "
              "network or double Q-learning made no significant aggregate difference, though the effect "
              "varied by game. This ranking is the reference point most practitioners use when choosing "
              "which components to implement.")
    para(doc, "Obando-Ceron and Castro (2021) argued that small-scale environments can still give valuable "
              "scientific insight, and repeated the Rainbow study on classic-control tasks and on MinAtar, "
              "both adding each component to DQN and removing each from Rainbow. They found that component "
              "effects are not uniform across environments, but that combining all components produces the "
              "best overall agent. In their per-game summary for components added to DQN on MinAtar, the two "
              "most helpful were multi-step and double Q-learning on Breakout, and distributional RL and "
              "multi-step on Space Invaders; across MinAtar, multi-step was the single most important "
              "addition. Each of their MinAtar agents took roughly 12 to 14 hours on a P100 GPU.")

    doc.add_heading("5. MinAtar as a low-cost testbed", level=1)
    para(doc, "Young and Tian (2019) introduced MinAtar, miniature versions of five Atari games (Asterix, "
              "Breakout, Freeway, Seaquest, Space Invaders) played on a 10×10 grid whose binary channels "
              "encode game objects. Removing the pixel representation problem leaves the behavioral "
              "challenges of the original games while cutting compute enough to sweep step sizes and run "
              "more seeds than is typical on the ALE. MinAtar uses sticky actions with probability 0.1, and "
              "its reference agents, including a reduced DQN with one convolutional and one fully connected "
              "layer, were trained for 5 million frames. Our network follows that reduced architecture.")

    doc.add_heading("6. Evaluating deep RL with few runs", level=1)
    para(doc, "Henderson et al. (2018) showed that non-determinism and intrinsic variance make deep RL "
              "results hard to reproduce and interpret, and argued for significance testing and standardized "
              "reporting. Colas et al. (2018) explained how the number of random seeds governs the "
              "probability of statistical errors, and gave guidelines, for the t-test and bootstrap tests, "
              "on choosing that number. Agarwal et al. (2021) showed that point estimates from a handful of "
              "runs can lead to conclusions that a fuller statistical analysis contradicts, and advocated "
              "interval estimates, performance profiles, and robust aggregates such as the interquartile "
              "mean. Our project follows these recommendations: we report seed spread, Welch confidence "
              "intervals and p-values for every comparison, and a power estimate of how many seeds each "
              "observed effect would need.")

    doc.add_heading("7. The gap our project addresses", level=1)
    para(doc, "Both ranking studies used budgets far larger than a course project or a quick prototype can "
              "afford: 200 million Atari frames in Hessel et al. (2018), and half a day of GPU time per agent "
              "in Obando-Ceron and Castro (2021). Practitioners who train for a few hundred thousand steps on "
              "a laptop still pick components from those rankings, yet the literature above suggests "
              "component effects are environment- and budget-dependent. We test whether the ranking holds at "
              "500,000 steps, a tenth of MinAtar's standard budget, on two MinAtar games, using one "
              "implementation in which every configuration shares identical hyperparameters:")
    table(doc, ["Config", "Adds to vanilla DQN", "Source"], [
        ["base", "nothing (uniform replay, 1-step targets, epsilon-greedy)", "Mnih et al. (2015)"],
        ["double", "Double Q-learning targets", "van Hasselt et al. (2016)"],
        ["dueling", "value/advantage head", "Wang et al. (2016)"],
        ["per", "prioritized replay", "Schaul et al. (2016)"],
        ["nstep", "3-step returns", "Sutton (1988); Hessel et al. (2018)"],
        ["noisy", "NoisyNets instead of epsilon-greedy", "Fortunato et al. (2018)"],
        ["all", "all five together", "Hessel et al. (2018)"],
    ], "Table 1. The seven configurations, each trained on Breakout and Space Invaders with three seeds (42 runs).")
    para(doc, "The questions we ask are: does each component's effect at this budget have the same sign and "
              "rank as at large budgets, and is three seeds enough to tell?")

    disclosure(doc)
    references(doc, list(REFERENCES))

    OUT.mkdir(exist_ok=True)
    path = OUT / "CSCE642_LiteratureSurvey_Patel_Patil.docx"
    doc.save(path)
    print(path)


if __name__ == "__main__":
    build()
