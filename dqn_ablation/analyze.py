"""Turn run CSVs into the figures and tables the paper reports.

Only runs with a DONE marker are loaded. A partially finished run has a
truncated learning curve, and including it would understate that config.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no display on Kaggle or in CI
import matplotlib.pyplot as plt
import numpy as np

from .config import CONFIGS

RunKey = tuple[str, str, int]

# Fixed categorical order, validated for colorblind separation against a
# white page. base is the reference every panel compares against, so it is a
# neutral gray rather than a categorical hue. Colors follow the config, never
# its rank, so a partial grid never repaints the survivors.
BASE_COLOR = "#6b6b6b"
CONFIG_COLORS = {
    "double": "#2a78d6",
    "dueling": "#eb6834",
    "per": "#1baf7a",
    "nstep": "#eda100",
    "noisy": "#e87ba4",
    "all": "#008300",
}
INK = "#2b2b2b"
MUTED = "#8a8a8a"
GRID = "#e6e6e6"


def load_runs(outdir: Path) -> dict[RunKey, np.ndarray]:
    runs: dict[RunKey, np.ndarray] = {}
    for run_dir in sorted(Path(outdir).iterdir()):
        if not run_dir.is_dir() or not (run_dir / "DONE").exists():
            continue
        parts = run_dir.name.split("__")
        csv_path = run_dir / "log.csv"
        if len(parts) != 3 or not parts[2].startswith("seed") or not csv_path.exists():
            continue
        config_name, game, seed_part = parts
        with open(csv_path, newline="") as f:
            rows = [(float(r["step"]), float(r["eval_return"]))
                    for r in csv.DictReader(f)]
        if not rows:
            continue
        steps = [r[0] for r in rows]
        if any(b <= a for a, b in zip(steps, steps[1:])):
            raise ValueError(f"{run_dir.name}: log.csv steps are not strictly increasing; "
                             "the log is corrupted and would distort every figure")
        runs[(config_name, game, int(seed_part.removeprefix("seed")))] = np.array(rows)
    return runs


def normalized_auc(curve: np.ndarray) -> float:
    """Trapezoidal area under the learning curve divided by its step range,
    so the result is on the same scale as the return itself."""
    steps, returns = curve[:, 0], curve[:, 1]
    if len(steps) == 1:
        return float(returns[0])
    span = steps[-1] - steps[0]
    if span <= 0:
        return float(returns.mean())
    return float(np.trapezoid(returns, steps) / span)


def final_score(curve: np.ndarray, tail_fraction: float = 0.1) -> float:
    k = max(1, int(round(len(curve) * tail_fraction)))
    return float(curve[-k:, 1].mean())


def _seed_std(values) -> float:
    """Sample std across seeds (ddof=1); with only 3 seeds the population
    std would understate the spread. A single seed has no spread: 0, not NaN."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def aggregate(runs: dict[RunKey, np.ndarray]) -> dict[tuple[str, str], dict]:
    grouped: dict[tuple[str, str], list[np.ndarray]] = {}
    for (config_name, game, _seed), curve in runs.items():
        grouped.setdefault((config_name, game), []).append(curve)

    out: dict[tuple[str, str], dict] = {}
    for key, curves in grouped.items():
        aucs = [normalized_auc(c) for c in curves]
        finals = [final_score(c) for c in curves]
        out[key] = {
            "auc_mean": float(np.mean(aucs)),
            "auc_std": _seed_std(aucs),
            "final_mean": float(np.mean(finals)),
            "final_std": _seed_std(finals),
            "n_seeds": len(curves),
        }
    return out


def component_deltas(agg: dict[tuple[str, str], dict], game: str) -> dict[str, float]:
    baseline = agg[("base", game)]["final_mean"]
    return {
        name: agg[(name, game)]["final_mean"] - baseline
        for name in CONFIGS
        if name != "base" and (name, game) in agg
    }


def delta_spread(agg: dict[tuple[str, str], dict], name: str, game: str) -> float:
    """Seed spread of (component - base): the two spreads add in quadrature."""
    return float(np.hypot(agg[(name, game)]["final_std"], agg[("base", game)]["final_std"]))


def component_stats(runs: dict[RunKey, np.ndarray], game: str,
                    metric: str = "final") -> dict[str, dict]:
    """Each component's change vs. base, with a Welch 95% CI and p-value.

    Seeds are independent samples, not pairs: a shared seed number gives the
    same environment stream, but the agents diverge after the first update.
    With three seeds a test has little power, so an unresolved delta means
    "not distinguishable at this budget", not "no effect"."""
    from scipy import stats

    score = final_score if metric == "final" else normalized_auc

    def scores(name):
        return [score(c) for (cfg, g, _s), c in sorted(runs.items())
                if cfg == name and g == game]

    base = scores("base")
    out: dict[str, dict] = {}
    for name in CONFIGS:
        comp = scores(name)
        if name == "base" or not comp:
            continue
        test = stats.ttest_ind(comp, base, equal_var=False)
        ci = test.confidence_interval(0.95)
        out[name] = {
            "delta": float(np.mean(comp) - np.mean(base)),
            "ci_low": float(ci.low),
            "ci_high": float(ci.high),
            "p": float(test.pvalue),
        }
    return out


def write_stats_table(runs: dict[RunKey, np.ndarray], out_path: Path) -> None:
    games = sorted({g for (c, g, _s) in runs if c == "base"})
    lines = ["| config | game | Δ final | 95% CI (final) | p (final) "
             "| Δ AUC | 95% CI (AUC) | p (AUC) |",
             "|---|---|---|---|---|---|---|---|"]
    for game in games:
        final = component_stats(runs, game, "final")
        auc = component_stats(runs, game, "auc")
        for name in final:
            f, a = final[name], auc[name]
            lines.append(
                f"| {name} | {game} | {f['delta']:+.2f} | "
                f"[{f['ci_low']:+.2f}, {f['ci_high']:+.2f}] | {f['p']:.3f} | "
                f"{a['delta']:+.2f} | [{a['ci_low']:+.2f}, {a['ci_high']:+.2f}] | "
                f"{a['p']:.3f} |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def _mean_band(curves: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Average at matching steps, over the steps every seed reached. Aligning
    # by row index instead would shift a seed missing one evaluation onto the
    # wrong steps for the rest of the curve.
    common = sorted(set.intersection(*(set(c[:, 0]) for c in curves)))
    steps = np.array(common)
    stacked = np.stack([c[np.isin(c[:, 0], steps), 1] for c in curves])
    std = stacked.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(len(steps))
    return steps, stacked.mean(axis=0), std


def _draw_curve(ax, curves, color, label) -> None:
    steps, mean, std = _mean_band(curves)
    x = steps / 1000
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.16, linewidth=0)
    ax.plot(x, mean, color=color, linewidth=1.6, label=label)


def plot_learning_curves(runs: dict[RunKey, np.ndarray], game: str, out_path: Path) -> None:
    """Small multiples: one panel per component, each drawn against the
    base curve. Seven overlapping lines in one panel hide exactly the
    pairwise comparison the ablation is about."""
    def curves_for(name):
        return [c for (cfg, g, _s), c in runs.items() if cfg == name and g == game]

    base_curves = curves_for("base")
    panels = [n for n in CONFIGS if n != "base" and curves_for(n)]
    if not panels:
        panels = ["base"] if base_curves else []
    if not panels:
        raise ValueError(f"no finished runs for {game}")

    cols = min(3, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.6 * rows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, name in zip(axes.flat, panels):
        _style(ax)
        if base_curves:
            _draw_curve(ax, base_curves, BASE_COLOR, f"base (n={len(base_curves)})")
        if name != "base":
            comp = curves_for(name)
            _draw_curve(ax, comp, CONFIG_COLORS[name], f"{name} (n={len(comp)})")
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper left", labelcolor=INK)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("environment steps (thousands)", fontsize=8, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("mean eval return", fontsize=8, color=INK)
    fig.suptitle(f"MinAtar {game.replace('_', ' ').title()}: each component vs. base "
                 "(mean Â± 1 std across seeds)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_component_deltas(agg: dict[tuple[str, str], dict], out_path: Path) -> None:
    """Signed change in final score vs. base, one panel per game. Bars keep
    their config's color; the sign is read from the side of zero."""
    games = sorted({game for name, game in agg if ("base", game) in agg})
    if not games:
        raise ValueError("no game has a finished base run")
    fig, axes = plt.subplots(1, len(games), figsize=(4.6 * len(games), 3.0), squeeze=False)
    for ax, game in zip(axes[0], games):
        _style(ax)
        ax.grid(False, axis="y")
        deltas = component_deltas(agg, game)
        names = list(deltas)[::-1]                       # first config on top
        values = [deltas[n] for n in names]
        errors = [delta_spread(agg, n, game) for n in names]
        y = np.arange(len(names))
        ax.barh(y, values, height=0.6, color=[CONFIG_COLORS[n] for n in names],
                edgecolor="white", linewidth=1)
        ax.errorbar(values, y, xerr=errors, fmt="none", ecolor=MUTED,
                    elinewidth=1, capsize=2)
        ax.axvline(0, color=INK, linewidth=0.9)
        ax.set_yticks(y, names)
        ax.set_xlabel("final score minus base", fontsize=8, color=INK)
        ax.set_title(game.replace("_", " ").title(), fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def write_results_table(agg: dict[tuple[str, str], dict], out_path: Path) -> None:
    games = sorted({game for _name, game in agg})
    lines = ["| config | game | final score | seed std | normalized AUC | seeds |",
             "|---|---|---|---|---|---|"]
    for game in games:
        for name in CONFIGS:
            entry = agg.get((name, game))
            if entry is None:
                continue
            lines.append(
                f"| {name} | {game} | {entry['final_mean']:.3f} | "
                f"{entry['final_std']:.3f} | {entry['auc_mean']:.3f} | "
                f"{entry['n_seeds']} |"
            )
    out_path.write_text("\n".join(lines) + "\n")
