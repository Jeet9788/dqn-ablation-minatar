"""Build the 5-minute presentation: deliverables/CSCE642_Presentation_Patel_Patil.pptx

Each slide carries its spoken script in the speaker notes, with a target
time; the times add up to about 5 minutes. Numbers come from results/logs.
"""
from __future__ import annotations

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

from common import AUTHORS, COURSE, FIGURES, OUT, ROOT, TITLE
from dqn_ablation.analyze import aggregate, component_stats, load_runs

INK = RGBColor(0x2B, 0x2B, 0x2B)
MUTED = RGBColor(0x6B, 0x6B, 0x6B)
ACCENT = RGBColor(0x2A, 0x78, 0xD6)


def add_text(slide, text, left, top, width, height, size=20, bold=False, color=INK):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.space_after = Pt(8)
    return box


def slide(prs, title, notes, bullets=None, image=None):
    """Text-only slides get large type; a slide with both stacks the bullets
    above a full-width figure so the chart stays readable on video."""
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_text(s, title, 0.5, 0.3, 12.3, 0.9, size=30, bold=True)
    if bullets:
        add_text(s, bullets, 0.6, 1.3, 12.1, 5.8, size=18 if image else 24)
    if image:
        top = 3.5 if bullets else 1.3
        s.shapes.add_picture(str(image), Inches(0.5), Inches(top), width=Inches(12.3))
    s.notes_slide.notes_text_frame.text = notes
    return s


def build() -> None:
    runs = load_runs(ROOT / "results" / "logs")
    agg = aggregate(runs)
    st = {g: component_stats(runs, g) for g in ("breakout", "space_invaders")}

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)

    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_text(s, TITLE, 0.8, 2.3, 11.7, 1.2, size=40, bold=True)
    add_text(s, "Do Rainbow's rankings hold at a laptop-sized budget?", 0.8, 3.4, 11.7, 0.8, size=24, color=ACCENT)
    add_text(s, [AUTHORS, COURSE], 0.8, 4.6, 11.7, 1.2, size=16, color=MUTED)
    s.notes_slide.notes_text_frame.text = (
        "[0:00–0:20, Speaker A] Hi, we're Jeet Patel and Yash Patil. Our project asks a practical question: "
        "the well-known rankings of DQN improvements were measured with huge compute budgets. Do they still hold "
        "when you can only afford a short run on a laptop?")

    slide(prs, "The question", (
        "[0:20–1:00, Speaker A] DQN has five popular add-ons: double Q-learning, a dueling head, prioritized "
        "replay, multi-step returns, and noisy networks. Rainbow, by Hessel and colleagues, combined them and "
        "ranked them using 200 million Atari frames, and found prioritized replay and multi-step returns mattered "
        "most. Obando-Ceron and Castro later repeated this on MinAtar, but still with about half a day of GPU per "
        "agent. Most students and practitioners train for a few hundred thousand steps. So we asked: at 500 "
        "thousand steps, does each component's contribution match the published ranking?"), bullets=[
        "5 DQN add-ons: double, dueling, prioritized replay (PER), n-step returns, noisy nets",
        "Rainbow (Hessel et al., 2018): ranked them at 200M Atari frames → PER and n-step most crucial",
        "Revisiting Rainbow (Obando-Ceron & Castro, 2021): MinAtar, ~12–14 GPU-hours per agent",
        "Our question: does the ranking hold at 500K steps on a laptop CPU?",
    ])

    slide(prs, "What we did", (
        "[1:00–1:45, Speaker B] We wrote one DQN implementation where each component is a switch, and every "
        "configuration shares identical hyperparameters; a unit test enforces that. We trained seven "
        "configurations: plain DQN, each component alone, and all five together, on two MinAtar games, Breakout "
        "and Space Invaders, with three seeds each. That's 42 runs, about 94 CPU-hours, all on our laptop. "
        "We measured the final score, the area under the learning curve, which rewards learning early, and "
        "for every comparison a 95% confidence interval."), bullets=[
        "One DQN codebase, components as switches, identical hyperparameters (test-enforced)",
        "7 configs: base, +double, +dueling, +PER, +n-step (n=3), +noisy, all",
        "MinAtar Breakout & Space Invaders × 3 seeds = 42 runs, 500K steps each",
        "~94 CPU-hours on a 4-core laptop; 162 tests; crash-safe resume",
        "Metrics: final score, normalized AUC, Welch 95% CI vs. base",
    ])

    slide(prs, "Learning curves: Breakout", (
        "[1:45–2:25, Speaker B] Here each panel is one component in color against plain DQN in gray, averaged "
        "over three seeds with a one-standard-deviation band. On Breakout, n-step returns, bottom left, end "
        f"highest, about {st['breakout']['nstep']['delta']:+.1f} points over base, with very consistent seeds. "
        f"Double DQN is second. The combined agent, bottom right, pulls ahead early but the others catch up by "
        "the end. Notice how wide the gray band is: seed noise is large."), image=FIGURES / "curves_breakout.png")

    slide(prs, "Learning curves: Space Invaders", (
        "[2:25–3:00, Speaker A] On Space Invaders the combined agent is clearly best: "
        f"{st['space_invaders']['all']['delta']:+.1f} points over base, and every seed beat 52. Noisy nets and "
        "n-step come next. Prioritized replay is actually below base for most of training. And one base seed "
        "scored 56 while the other two scored 28, which makes this game's comparisons very noisy."),
        image=FIGURES / "curves_space_invaders.png")

    slide(prs, "Does the ranking hold?", (
        "[3:00–3:50, Speaker A] Comparing to the published results: multi-step returns are the one thing all "
        "three studies agree on. They were the strongest single component for us, ranking first or second on "
        "both games, and both papers found them important. That makes sense: n-step targets speed up credit "
        "assignment from the very first updates, so they don't need a big budget. The disagreement is "
        "prioritized replay. Rainbow called it most crucial; for us it ranked last on average. Interestingly, "
        "Obando-Ceron and Castro, who added components to plain DQN on MinAtar like we did, also didn't find it "
        "among the most helpful. So PER's value may depend on the rest of the agent or on a longer budget."),
        bullets=[
            "Agree: n-step is the strongest single component (ranks 1, 1, 2, 1) — matches both papers",
            "Disagree: PER ranked last on average; Rainbow called it most crucial",
            "…but Revisiting Rainbow (DQN + one component, MinAtar) didn't rank PER top-2 either",
            "Combining all five: fastest early learning, ~2–3× compute per run",
        ], image=FIGURES / "deltas.png")

    slide(prs, "The caveat: three seeds aren't enough", (
        "[3:50–4:35, Speaker B] The most important finding is about method. With three seeds, none of these "
        "differences is statistically significant: every 95% confidence interval includes zero, as the error "
        "bars show. Using our observed effect sizes, detecting most of them reliably would take tens of seeds per "
        "configuration; only n-step on Breakout and the combined agent on Space Invaders could be confirmed with "
        "a handful. So at small budgets, a ranking from three seeds is a hypothesis, not a conclusion, which is "
        "exactly what Henderson et al. and Agarwal et al. warn about."), bullets=[
        "Every 95% CI for a single component includes zero",
        "Power estimate from observed effects: ~4 seeds (n-step, Breakout), ~6 (all, Space Invaders), "
        "tens to hundreds for the rest",
        "Small-budget component rankings from point estimates = hypotheses",
        "Limitations: 2 games, 3 seeds, one shared hyperparameter set, no distributional RL",
    ])

    slide(prs, "Takeaways", (
        "[4:35–5:00, Speaker A] To sum up: if you have a small budget, add multi-step returns first. Don't expect "
        "prioritized replay to pay off in a short run. And report confidence intervals, because with a few seeds "
        "the noise is as large as the effects. Our code, all 42 run logs, and the script that regenerates every "
        "figure are in our repository. Thank you."), bullets=[
        "Small budget? Add n-step returns first",
        "Don't count on PER paying off in a short run",
        "All five together learn fastest, at 2–3× the compute",
        "Report intervals: with 3 seeds, noise ≈ effect size",
        "Code, tests, 42 run logs, and one command to rebuild every figure: in our repo",
    ])

    OUT.mkdir(exist_ok=True)
    path = OUT / "CSCE642_Presentation_Patel_Patil.pptx"
    prs.save(path)
    print(path)

    script = ["# Video script (5 minutes)", "",
              "Speaker A and Speaker B: decide who is who. Each block is one slide; the time range is the "
              "target. The same text is in the slides' speaker notes.", ""]
    for i, sl in enumerate(prs.slides, start=1):
        title = sl.shapes[0].text_frame.text
        script += [f"## Slide {i}: {title}", "", sl.notes_slide.notes_text_frame.text, ""]
    script_path = OUT / "video_script.md"
    script_path.write_text("\n".join(script), encoding="utf-8")
    print(script_path)


if __name__ == "__main__":
    build()
