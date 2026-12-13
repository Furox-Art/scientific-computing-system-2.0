"""Final-hunt regressions: shadowing, verdict integrity, extreme-scale numerics."""

from __future__ import annotations

import json

import numpy as np
import pytest


def test_integer_array_rejects_out_of_range():
    from cds2._validation import integer_array

    with pytest.raises(ValueError, match="int64 range"):
        integer_array([1e20, -1e20], "x")
    with pytest.raises(ValueError, match="int64 range"):
        integer_array(np.array([2**64 - 1], dtype=np.uint64), "x")
    ok = integer_array([1, 2, 3], "x")
    assert ok.tolist() == [1, 2, 3]


def test_streaming_stats_constant_huge_variance_zero():
    from cds2.stats import StreamingStats

    s = StreamingStats()
    s.push([1e308, 1e308])
    assert s.variance == 0.0
    assert s.standard_deviation == 0.0


def test_percentile_and_zscores_extreme():
    from cds2.stats import percentile, z_scores

    assert percentile([-1e308, 1e308], 50) == 0.0
    zs = z_scores([-1e308, 1e308])
    assert zs == pytest.approx([-0.7071067811865475, 0.7071067811865475])


def test_pearson_extreme_identical():
    from cds2.stats import pearson_correlation

    x = [1e200, 2e200, 3e200]
    assert pearson_correlation(x, x).r == pytest.approx(1.0)


def test_pagerank_huge_weights():
    from cds2.graph import pagerank

    result = pagerank([[0, 1e308, 1e308], [0, 0, 0], [0, 0, 0]])
    assert result == pytest.approx([0.25974026, 0.37012987, 0.37012987], abs=1e-6)


def test_hessian_large_x():
    from cds2.calculus import hessian

    result = hessian(lambda v: v[0] ** 2 + v[1] ** 2, [1e12, 1.0])
    # The 1e12 coordinate's curvature is recovered by the scaled step; the
    # other diagonal sits under f0 ~ 1e24 where float64 cancellation makes
    # the difference invisible (spacing ~1e8), so only [0][0] is pinned.
    assert result[0][0] == pytest.approx(2.0, rel=1e-6)


def test_scaler_and_pca_and_r2_extreme():
    from cds2.ml import PCA, StandardScaler, r2_score

    scaler = StandardScaler().fit([[-1e308], [1e308]])
    out = scaler.transform([[-1e308], [1e308]])
    np.testing.assert_allclose(out, [[-1.0], [1.0]])
    pca = PCA(2).fit([[1e308, 0.0], [-1e308, 0.0], [0.0, 1e308], [0.0, -1e308]])
    assert pca.explained_variance_ratio_ == pytest.approx([0.5, 0.5])
    assert r2_score([1e308, -1e308], [5e307, -5e307]) == pytest.approx(0.75)


def test_bayes_normal_update_extreme_sigmas():
    from cds2.bayes import normal_normal_update

    post = normal_normal_update([2.0, 4.0], 1e200, prior_sigma=1e200)
    assert post.mean == pytest.approx(2.0)
    post2 = normal_normal_update([2.0, 4.0], 1e-200, prior_sigma=1e-200)
    assert post2.mean == pytest.approx(2.0)


def test_finance_extreme():
    from cds2.finance import log_returns, sharpe_ratio

    with pytest.raises(ValueError):
        log_returns([10**400, 2])  # type: ignore[list-item]
    with pytest.raises((TypeError, ValueError)):
        log_returns(["100", "101"])  # type: ignore[list-item]
    assert sharpe_ratio([8e307, 1.6e308]) == pytest.approx(33.6749, rel=1e-3)


def test_geometry_extreme():
    from cds2.geometry import centroid, point_cloud_distances

    d = point_cloud_distances([[0.0, 0.0]], [[1e308, 1e308]])
    assert float(d[0][0]) == pytest.approx(1.4142135623730951e308, rel=1e-12)
    assert centroid([[1e308, 1e308], [1e308, 1e308]]) == pytest.approx((1e308, 1e308))


def test_quality_rejects_nonfinite():
    from cds2.quality import cusum_chart, xbar_chart

    with pytest.raises(ValueError):
        xbar_chart([[1.0, float("nan")], [1.0, 2.0]])
    with pytest.raises(ValueError):
        cusum_chart([1.0, 2.0], sigma=float("nan"))


def test_chaos_parameter_validation():
    from cds2.chaos import false_nearest_fraction, sample_entropy

    data = np.tile(np.arange(10.0), 5)
    with pytest.raises(ValueError):
        false_nearest_fraction(data, dimension=2, rtol=float("nan"))
    with pytest.raises(ValueError):
        sample_entropy(data, tolerance=float("nan"))


def test_wavelet_and_acf_extreme():
    from cds2.timeseries import acf
    from cds2.wavelets import haar_dwt

    approx, detail = haar_dwt([1e308, 1e308])
    assert approx == pytest.approx([1.4142135623730951e308], rel=1e-12)
    result = acf([1e308, -1e308, 1e308, -1e308], 2)
    assert result == pytest.approx([1.0, -0.75, 0.5])


def test_coherence_length_mismatch():
    from cds2.signals import coherence

    with pytest.raises(ValueError):
        coherence([1.0, 2.0, 3.0], [1.0, 2.0], fs=1.0)


def test_linalg_tol_rcond_and_norm():
    from cds2.linalg import norm, pinv, rank

    assert rank(np.zeros((2, 2)), tol=1e-10) == 0
    with pytest.raises(ValueError):
        rank(np.zeros((2, 2)), tol=-1)
    with pytest.raises(ValueError):
        pinv(np.eye(2), rcond=float("nan"))
    assert norm([1e308, 1e308]) == pytest.approx(1.4142135623730951e308, rel=1e-12)


def test_bathtub_extreme():
    from cds2.reliability import bathtub_curve

    result = bathtub_curve([1e308], 1, 2, 0, 1, 1)
    assert result == pytest.approx([2.0])


def test_bench_history_corrupt_line_fails_closed(tmp_path):
    from cds2.prof.history import BenchHistory

    good = {
        "timestamp": "2026-01-01T00:00:00+00:00",
        "commit": "abc",
        "env": {},
        "entries": [
            {
                "name": "x",
                "baseline_library": "numpy",
                "baseline_seconds": 1.0,
                "cds2_seconds": 1.0,
                "ratio": 1.0,
            }
        ],
    }
    (tmp_path / "a.jsonl").write_text(json.dumps(good) + "\n", encoding="utf-8")
    (tmp_path / "b.jsonl").write_text('{"timestamp": "2026-01-02', encoding="utf-8")
    history = BenchHistory(history_dir=tmp_path)
    with pytest.raises(ValueError, match="corrupt"):
        history.load_range()


def test_bench_history_append_serializes_before_open(tmp_path):
    from cds2.prof.history import BenchHistory

    history = BenchHistory(history_dir=tmp_path)
    with pytest.raises(TypeError):
        history.append([{"bad": object()}], run_id="run1")  # type: ignore[dict-item]
    assert list(tmp_path.glob("*.jsonl")) == []


def test_deep_json_loaders_value_error(tmp_path):
    from cds2.guided_fit import rerun_manifest
    from cds2.prof.history import BenchHistory

    (tmp_path / "deep.jsonl").write_text("[" * 5000 + "]" * 5000 + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        BenchHistory(history_dir=tmp_path).load_range()
    deep_manifest = tmp_path / "manifest.json"
    deep_manifest.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
    with pytest.raises(ValueError):
        rerun_manifest(deep_manifest)


def test_hypothesis_from_pair_respects_minimum():
    from cds2.hypothesis import HypothesisEngine

    engine = HypothesisEngine(minimum_confidence=0.99)
    result = engine.from_pair("a", [1.0, 2.0, 3.0, 4.0], "b", [1.0, 2.0, 3.0, 4.0])
    assert result == []
    assert engine.generated == []


def test_coverage_misc_branches(tmp_path, monkeypatch):
    from cds2._validation import integer_array, reject_link_components
    from cds2.bayes import NaiveBayes
    from cds2.chaos import false_nearest_fraction
    from cds2.cli import main
    from cds2.design import central_composite
    from cds2.game_theory import play_iterated_pd
    from cds2.geometry import convex_hull, line_intersection
    from cds2.linalg import inv, norm, pinv
    from cds2.ml import LogisticRegression, r2_score
    from cds2.modeling import Constant, Power, evaluate
    from cds2.nlp.autograd import Value
    from cds2.stats import t_test as one_sample_ttest
    from cds2.viz import plot_series, save_figure

    monkeypatch.chdir(tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "f.txt").write_text("x", encoding="utf-8")
    try:
        (tmp_path / "linkdir").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="symbolic link"):
        reject_link_components(tmp_path / "linkdir" / "out.txt")
    assert integer_array(np.array([3], dtype=np.uint64), "x").tolist() == [3]

    with pytest.raises(ValueError):
        NaiveBayes().fit(np.empty((0, 2)), [])
    with pytest.raises(ValueError, match="non-negative"):
        false_nearest_fraction(np.arange(20.0), dimension=2, rtol=-1.0)
    assert main(["plot", "1,2,3", "--file", str(tmp_path)]) == 1
    with pytest.raises(ValueError, match="alpha must be positive"):
        central_composite(2, alpha=-1.0)
    with pytest.raises(ValueError, match="rounds"):
        play_iterated_pd("tit_for_tat", "tit_for_tat", rounds=-5)
    hull = convex_hull([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    assert hull.vertices.shape[0] == 3
    with pytest.raises(ValueError, match="points must be"):
        convex_hull([["a", "b"]])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="parallel"):
        line_intersection(((0.0, 0.0), (0.0, 0.0)), ((0.0, 0.0), (1.0, 1.0)))
    assert line_intersection(((0.0, 0.0), (1.0, 0.0)), ((0.0, 0.0), (0.0, 1.0))) == (0.0, 0.0)
    with pytest.raises(OverflowError):
        inv([[5e-324, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="rcond"):
        pinv(np.eye(2), rcond=-1.0)
    assert np.allclose(pinv(np.eye(2), rcond=0.1), np.eye(2))
    assert norm([0.0, 0.0]) == 0.0
    with pytest.raises(ValueError, match="learning_rate"):
        LogisticRegression(learning_rate="fast").fit([[1.0], [2.0]], [0, 1])  # type: ignore[arg-type]
    assert r2_score([1.0, 1.0], [1.0, 1.0]) == 0.0
    with pytest.raises(ValueError, match="power result"):
        evaluate(Power(Constant(10.0), Constant(400.0)), {})
    with pytest.raises(ValueError, match="power result"):
        Value(1e200) ** 2
    with pytest.raises(ValueError, match="exp result"):
        Value(1000.0).exp()
    with pytest.raises((TypeError, ValueError)):
        one_sample_ttest([10**400, 1.0])  # type: ignore[list-item]
    fig = plot_series([1.0, 2.0, 3.0])
    with pytest.raises(OSError):
        save_figure(fig, tmp_path / "extensionless", close=False)


def test_coverage_guided_fit_manifest_mutations(tmp_path):
    import pandas as pd

    import cds2.guided_fit as gf

    csv_path = tmp_path / "weighted.csv"
    x = np.linspace(1.0, 8.0, 40)
    pd.DataFrame({"x": x, "y": 4.0 * x + 2.0, "sigma": np.full_like(x, 0.3)}).to_csv(
        csv_path, index=False
    )
    dataset = gf.load_csv_dataset(csv_path, "x", "y", "sigma")
    result = gf.run_guided_fit((dataset,), "linear")
    manifest = gf.save_manifest(
        result,
        (dataset,),
        tmp_path / "manifest.json",
        x_column="x",
        y_column="y",
        sigma_column="sigma",
    )
    base = json.loads(manifest.read_text(encoding="utf-8"))

    def fresh():
        return json.loads(json.dumps(base, allow_nan=True))

    payload = fresh()
    payload["result"]["package_versions"] = []
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="package_versions"):
        gf.rerun_manifest(manifest)

    payload = fresh()
    payload["result"]["rerun_data_hashes"] = "abc"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="data hashes"):
        gf.rerun_manifest(manifest)

    payload = fresh()
    payload["inputs"] = [42]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="inputs entries"):
        gf.rerun_manifest(manifest)

    payload = fresh()
    payload["result"]["datasets"] = [42]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="datasets entries"):
        gf.rerun_manifest(manifest)

    payload = fresh()
    del payload["result"]["datasets"][0]["rmse"]
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    rerun = gf.rerun_manifest(manifest)
    assert rerun.stability_warning is True
    assert any("saved rmse missing or invalid" in d for d in rerun.stability_details)

    payload = fresh()
    payload["result"]["datasets"][0]["rmse"] = float("nan")
    manifest.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    rerun = gf.rerun_manifest(manifest)
    assert rerun.stability_warning is True
    assert any("saved rmse is not finite" in d for d in rerun.stability_details)

    payload = fresh()
    payload["result"]["datasets"][0]["confidence_95"] = [[float("nan"), float("nan")]]
    manifest.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    rerun = gf.rerun_manifest(manifest)
    assert any("confidence intervals are not finite" in d for d in rerun.stability_details)

    payload = fresh()
    payload["result"]["datasets"][0]["params"] = [None, None]
    manifest.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
    rerun = gf.rerun_manifest(manifest)
    assert rerun.stability_warning is True
    assert any("saved parameters are not finite" in d for d in rerun.stability_details)


def test_coverage_guided_fit_oversize_and_deep(tmp_path):
    import cds2.guided_fit as gf

    big = tmp_path / "big.json"
    big.write_bytes(b"x" * (32 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="too large"):
        gf.rerun_manifest(big)
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    with pytest.raises(ValueError, match="too deeply"):
        gf.rerun_manifest(deep)


def test_coverage_history_git_and_ratio_branches(tmp_path, monkeypatch):
    from cds2.prof import history as history_mod
    from cds2.prof.history import BenchHistory

    monkeypatch.setenv("PATH", "")
    assert history_mod._git_commit() == "unknown"
    # A git executable planted in the cwd must not be selected.
    fake_git = tmp_path / "git"
    fake_git.write_text("#!/bin/sh\necho planted\n", encoding="utf-8")
    fake_git.chmod(0o755)
    # shutil.which only matches PATHEXT extensions on Windows.
    (tmp_path / "git.exe").write_text("#!/bin/sh\necho planted\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert history_mod._git_commit() == "unknown"
    (tmp_path / "run.jsonl").write_text(
        "\n"
        + json.dumps(
            {
                "timestamp": "2026-01-01T00:00:00+00:00",
                "commit": "x",
                "env": {},
                "entries": [
                    {
                        "name": "a",
                        "baseline_library": "n",
                        "baseline_seconds": 2.0,
                        "cds2_seconds": 6.0,
                    }
                ],
            }
        )
        + "\n\n",
        encoding="utf-8",
    )
    df = BenchHistory(history_dir=tmp_path).load_range()
    assert df.iloc[0]["ratio"] == pytest.approx(3.0)
    # An entry carrying only a stored ratio (no timings) keeps it.
    (tmp_path / "run.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-01-03T00:00:00+00:00",
                "commit": "x",
                "env": {},
                "entries": [{"name": "b", "ratio": 5.0}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    df2 = BenchHistory(history_dir=tmp_path).load_range()
    assert df2.iloc[-1]["ratio"] == pytest.approx(5.0)
    (tmp_path / "deep.jsonl").write_text("[" * 100000 + "]" * 100000 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupt"):
        BenchHistory(history_dir=tmp_path).load_range()


def test_coverage_io_write_failure_cleanup(tmp_path, monkeypatch):
    import pandas as pd

    import cds2.io as io_module

    dest = tmp_path / "good.csv"
    dest.write_text("old\n", encoding="utf-8")

    def boom(*a, **k):
        raise OSError("replace failed")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError):
        io_module.write_csv(pd.DataFrame({"a": [1]}), str(dest))
    assert dest.read_text(encoding="utf-8") == "old\n"
    assert [p.name for p in tmp_path.iterdir()] == ["good.csv"]


def test_coverage_viz_and_cli_plot_nan(capsys):
    from cds2.cli import main

    with pytest.raises(SystemExit):
        main(["plot", "nan,1"])


def test_coverage_autocorrelation_constant():
    from cds2.timeseries import acf

    result = acf([3.0, 3.0, 3.0], 1)
    assert result[1] == 0.0


def test_coverage_eta_and_bonferroni_type_validation():
    from cds2.stats import eta_squared_from_f

    with pytest.raises(ValueError, match="f_statistic"):
        eta_squared_from_f("x", 1, 1)  # type: ignore[arg-type]
    assert eta_squared_from_f(0.0, 1, 1) == 0.0


def test_coverage_validation_outside_cwd_symlink(tmp_path):
    from cds2._validation import reject_link_components

    (tmp_path / "real").mkdir()
    try:
        (tmp_path / "linkdir").symlink_to(tmp_path / "real", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="symbolic link"):
        reject_link_components(tmp_path / "linkdir" / "out.txt")


def test_coverage_save_manifest_replace_failure_cleanup(tmp_path, monkeypatch):
    import cds2.guided_fit as gf

    monkeypatch.setattr(gf, "manifest_dict", lambda *a, **k: {})
    dest = tmp_path / "manifest.json"
    dest.write_text("previous\n", encoding="utf-8")

    def boom(*a, **k):
        raise OSError("replace failed")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError):
        gf.save_manifest(object(), (), dest)  # type: ignore[arg-type]
    assert dest.read_text(encoding="utf-8") == "previous\n"
    assert [p.name for p in tmp_path.iterdir()] == ["manifest.json"]


def test_roc_and_kmeans_extreme():
    from cds2.ml import KMeans

    km = KMeans(n_clusters=2, seed=0).fit([[1e308], [1.1e308], [-1e308], [-1.1e308]])
    labels = km.labels_
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
