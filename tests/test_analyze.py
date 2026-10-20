import csv

import numpy as np
import pytest
from dqn_ablation.analyze import (aggregate, component_deltas, final_score,
                                  load_runs, normalized_auc, plot_component_deltas,
                                  plot_learning_curves, write_results_table)
from dqn_ablation.train import CSV_COLUMNS, run_id


def write_run(outdir, config, game, seed, returns, step=100, done=True):
    d = outdir / run_id(config, game, seed)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for i, r in enumerate(returns, start=1):
            w.writerow({"step": i * step, "eval_return": r, "loss": 0.1,
                        "epsilon": 0.5, "elapsed_seconds": i})
    if done:
        (d / "DONE").write_text("ok\n")


def test_load_runs_keys_and_shape(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0, 2.0, 3.0])
    runs = load_runs(tmp_path)
    assert list(runs) == [("base", "breakout", 1)]
    assert runs[("base", "breakout", 1)].shape == (3, 2)


def test_load_runs_handles_the_space_invaders_underscore(tmp_path):
    """The game name contains an underscore; parsing must split on the
    double-underscore separator only."""
    write_run(tmp_path, "nstep", "space_invaders", 3, [1.0])
    assert ("nstep", "space_invaders", 3) in load_runs(tmp_path)


def test_load_runs_skips_unfinished_runs(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0, 2.0])
    write_run(tmp_path, "base", "breakout", 2, [1.0], done=False)
    runs = load_runs(tmp_path)
    assert ("base", "breakout", 2) not in runs


def test_load_runs_ignores_stray_files_and_foreign_dirs(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0])
    (tmp_path / "notes.txt").write_text("hi")
    (tmp_path / "scratch").mkdir()
    assert list(load_runs(tmp_path)) == [("base", "breakout", 1)]


def test_normalized_auc_of_constant_curve_equals_the_constant():
    curve = np.array([[100, 5.0], [200, 5.0], [300, 5.0]], dtype=float)
    assert np.isclose(normalized_auc(curve), 5.0)


def test_normalized_auc_of_linear_ramp_equals_the_mean():
    curve = np.array([[0, 0.0], [100, 10.0]], dtype=float)
    assert np.isclose(normalized_auc(curve), 5.0)


def test_normalized_auc_rewards_earlier_learning():
    """Two curves with the same endpoint; the faster learner must score
    higher. This is the sample-efficiency metric doing its job."""
    fast = np.array([[0, 0.0], [50, 9.0], [100, 10.0]], dtype=float)
    slow = np.array([[0, 0.0], [50, 1.0], [100, 10.0]], dtype=float)
    assert normalized_auc(fast) > normalized_auc(slow)


def test_final_score_averages_the_tail():
    curve = np.column_stack([np.arange(1, 11) * 100, np.arange(1, 11, dtype=float)])
    assert np.isclose(final_score(curve, tail_fraction=0.2), 9.5)


def test_final_score_uses_at_least_one_point():
    curve = np.array([[100, 4.0]], dtype=float)
    assert np.isclose(final_score(curve, tail_fraction=0.1), 4.0)


def test_aggregate_reports_mean_std_and_seed_count(tmp_path):
    for seed, value in zip((1, 2, 3), (2.0, 4.0, 6.0)):
        write_run(tmp_path, "base", "breakout", seed, [value, value])
    agg = aggregate(load_runs(tmp_path))
    entry = agg[("base", "breakout")]
    assert entry["n_seeds"] == 3
    assert np.isclose(entry["final_mean"], 4.0)
    # Sample std (ddof=1): with 3 seeds the population std understates the
    # spread by about 18%.
    assert np.isclose(entry["final_std"], np.std([2.0, 4.0, 6.0], ddof=1))


def test_single_seed_reports_zero_spread_not_nan(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [5.0])
    entry = aggregate(load_runs(tmp_path))[("base", "breakout")]
    assert entry["final_std"] == 0.0 and entry["auc_std"] == 0.0


def test_aggregate_separates_games(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0])
    write_run(tmp_path, "base", "space_invaders", 1, [9.0])
    agg = aggregate(load_runs(tmp_path))
    assert np.isclose(agg[("base", "breakout")]["final_mean"], 1.0)
    assert np.isclose(agg[("base", "space_invaders")]["final_mean"], 9.0)


def test_component_deltas_are_relative_to_base(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [10.0])
    write_run(tmp_path, "double", "breakout", 1, [13.0])
    write_run(tmp_path, "per", "breakout", 1, [7.0])
    deltas = component_deltas(aggregate(load_runs(tmp_path)), "breakout")
    assert np.isclose(deltas["double"], 3.0)
    assert np.isclose(deltas["per"], -3.0)
    assert "base" not in deltas


def test_component_deltas_requires_a_base_run(tmp_path):
    write_run(tmp_path, "double", "breakout", 1, [13.0])
    with pytest.raises(KeyError):
        component_deltas(aggregate(load_runs(tmp_path)), "breakout")


def test_plots_are_written(tmp_path):
    for name in ("base", "double"):
        for seed in (1, 2):
            write_run(tmp_path, name, "breakout", seed, [1.0, 2.0, 3.0])
    runs = load_runs(tmp_path)
    curves = tmp_path / "curves.png"
    deltas = tmp_path / "deltas.png"
    plot_learning_curves(runs, "breakout", curves)
    plot_component_deltas(aggregate(runs), deltas)
    assert curves.stat().st_size > 0
    assert deltas.stat().st_size > 0


def test_delta_plot_skips_a_game_without_a_base_run(tmp_path):
    """A partial grid may have a game with no base run yet; plotting the
    other game must still work rather than crash the whole report."""
    write_run(tmp_path, "base", "breakout", 1, [1.0])
    write_run(tmp_path, "double", "breakout", 1, [2.0])
    write_run(tmp_path, "double", "space_invaders", 1, [2.0])
    out = tmp_path / "deltas.png"
    plot_component_deltas(aggregate(load_runs(tmp_path)), out)
    assert out.stat().st_size > 0


def test_results_table_contains_every_config_present(tmp_path):
    write_run(tmp_path, "base", "breakout", 1, [1.0])
    write_run(tmp_path, "noisy", "breakout", 1, [2.0])
    out = tmp_path / "results.md"
    write_results_table(aggregate(load_runs(tmp_path)), out)
    text = out.read_text()
    assert "base" in text and "noisy" in text
    assert "|" in text


def test_analysis_handles_runs_with_differing_lengths(tmp_path):
    """Seeds can stop at different eval counts if a budget was revised. The
    aggregate must not crash or silently truncate to the shortest."""
    write_run(tmp_path, "base", "breakout", 1, [1.0, 2.0, 3.0])
    write_run(tmp_path, "base", "breakout", 2, [1.0, 2.0])
    agg = aggregate(load_runs(tmp_path))
    assert agg[("base", "breakout")]["n_seeds"] == 2
    assert np.isclose(agg[("base", "breakout")]["final_mean"], (3.0 + 2.0) / 2)


def test_delta_spread_combines_component_and_base_variance(tmp_path):
    """A difference of two noisy means inherits both spreads; showing only
    the component's would overstate how clean the delta is."""
    from dqn_ablation.analyze import delta_spread
    write_run(tmp_path, "base", "breakout", 1, [0.0])
    write_run(tmp_path, "base", "breakout", 2, [6.0])     # base std 3*sqrt2
    write_run(tmp_path, "double", "breakout", 1, [4.0])
    write_run(tmp_path, "double", "breakout", 2, [12.0])  # double std 4*sqrt2
    agg = aggregate(load_runs(tmp_path))
    assert np.isclose(delta_spread(agg, "double", "breakout"), 5.0 * np.sqrt(2))


def test_load_runs_rejects_a_log_with_non_increasing_steps(tmp_path):
    """A corrupted log must fail loudly rather than be averaged into a
    figure."""
    d = tmp_path / run_id("base", "breakout", 1)
    d.mkdir(parents=True)
    (d / "log.csv").write_text("step,eval_return,loss,epsilon,elapsed_seconds\n"
                               "100,1,0,0,1\n200,2,0,0,2\n100,1,0,0,3\n")
    (d / "DONE").write_text("ok\n")
    with pytest.raises(ValueError, match="base__breakout__seed1"):
        load_runs(tmp_path)


def test_mean_band_averages_by_step_not_by_row(tmp_path):
    """Seeds are averaged at matching steps. A seed missing an evaluation
    must not shift every later point onto the wrong step."""
    from dqn_ablation.analyze import _mean_band
    a = np.array([[100, 1.0], [200, 2.0], [300, 3.0]])
    b = np.array([[100, 3.0], [300, 5.0]])          # missing step 200
    steps, mean, _std = _mean_band([a, b])
    assert list(steps) == [100, 300]
    assert np.allclose(mean, [2.0, 4.0])


def test_mean_band_uses_sample_std():
    from dqn_ablation.analyze import _mean_band
    a = np.array([[100, 1.0]])
    b = np.array([[100, 3.0]])
    _steps, _mean, std = _mean_band([a, b])
    assert np.allclose(std, [np.sqrt(2)])


# --- significance of each component's delta ----------------------------------

def _runs_with_finals(tmp_path, values_by_config, game="breakout"):
    for name, values in values_by_config.items():
        for seed, v in enumerate(values, start=1):
            write_run(tmp_path, name, game, seed, [v])
    return load_runs(tmp_path)


def test_component_stats_reports_delta_with_a_confidence_interval(tmp_path):
    from dqn_ablation.analyze import component_stats
    runs = _runs_with_finals(tmp_path, {"base": [10.0, 11.0, 12.0],
                                        "double": [20.0, 21.0, 22.0]})
    s = component_stats(runs, "breakout")["double"]
    assert np.isclose(s["delta"], 10.0)
    assert s["ci_low"] < 10.0 < s["ci_high"]
    assert s["ci_low"] > 0                  # a clean 10-point gap is resolved
    assert s["p"] < 0.01


def test_component_stats_does_not_resolve_overlapping_seeds(tmp_path):
    """With three seeds, a gap smaller than the seed spread must not be
    reported as significant: that is the whole caution of the paper."""
    from dqn_ablation.analyze import component_stats
    runs = _runs_with_finals(tmp_path, {"base": [5.0, 15.0, 25.0],
                                        "nstep": [8.0, 18.0, 28.0]})
    s = component_stats(runs, "breakout")["nstep"]
    assert np.isclose(s["delta"], 3.0)
    assert s["ci_low"] < 0 < s["ci_high"]
    assert s["p"] > 0.05


def test_component_stats_can_use_auc(tmp_path):
    from dqn_ablation.analyze import component_stats
    runs = _runs_with_finals(tmp_path, {"base": [1.0, 2.0, 3.0],
                                        "per": [2.0, 3.0, 4.0]})
    s = component_stats(runs, "breakout", metric="auc")["per"]
    assert np.isclose(s["delta"], 1.0)


def test_stats_table_lists_every_component_and_game(tmp_path):
    from dqn_ablation.analyze import write_stats_table
    for game in ("breakout", "space_invaders"):
        for name in ("base", "double", "noisy"):
            for seed in (1, 2, 3):
                write_run(tmp_path, name, game, seed, [float(seed), float(seed + 1)])
    out = tmp_path / "stats.md"
    write_stats_table(load_runs(tmp_path), out)
    text = out.read_text()
    for token in ("double", "noisy", "breakout", "space_invaders", "95% CI", "p"):
        assert token in text
