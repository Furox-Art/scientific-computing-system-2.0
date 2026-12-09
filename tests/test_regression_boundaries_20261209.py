"""Regression tests for boundary-validation hardening (2026-12-09)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cds2._validation import finite_array, finite_number, integer_array, integer_at_least


class TestValidationHelpers:
    def test_finite_number(self) -> None:
        assert finite_number(3, "x") == 3.0
        with pytest.raises(TypeError):
            finite_number(True, "x")
        with pytest.raises(TypeError):
            finite_number("2", "x")
        with pytest.raises(ValueError):
            finite_number(float("nan"), "x")
        with pytest.raises(ValueError):
            finite_number(10**400, "x")

    def test_integer_at_least(self) -> None:
        assert integer_at_least(np.int64(3), "n", 1) == 3
        with pytest.raises(TypeError):
            integer_at_least(2.5, "n", 1)
        with pytest.raises(ValueError):
            integer_at_least(0, "n", 1)

    def test_finite_array(self) -> None:
        assert finite_array([1, 2.5], "a").tolist() == [1.0, 2.5]
        with pytest.raises(TypeError):
            finite_array(["1", "2"], "a")
        with pytest.raises(TypeError):
            finite_array([True], "a")
        with pytest.raises(ValueError):
            finite_array([float("inf")], "a")

    def test_integer_array(self) -> None:
        assert integer_array([1, 2], "y").tolist() == [1, 2]
        assert integer_array([1.0, 2.0], "y").tolist() == [1, 2]
        assert integer_array([True, False], "y").tolist() == [1, 0]
        with pytest.raises(ValueError):
            integer_array([0.9, 1.9], "y")
        with pytest.raises(ValueError):
            integer_array([float("nan")], "y")
        with pytest.raises(TypeError):
            integer_array(["a"], "y")


class TestSparseSpectralK:
    def test_largest_eigenpairs_rejects_float_k(self) -> None:
        from cds2.sparse import largest_eigenpairs

        matrix = np.diag([1.0, 2.0, 3.0, 4.0])
        with pytest.raises(TypeError):
            largest_eigenpairs(matrix, k=1.0)
        with pytest.raises(ValueError):
            largest_eigenpairs(matrix, k=4)
        with pytest.raises(ValueError):
            largest_eigenpairs(matrix, k=0)

    def test_spectral_cluster_rejects_float_clusters_and_negative_weights(self) -> None:
        from cds2.spectral import spectral_cluster

        adjacency = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        with pytest.raises(TypeError):
            spectral_cluster(adjacency, 2.0)
        negative = np.array([[0.0, -1.0], [-1.0, 0.0]])
        with pytest.raises(ValueError):
            spectral_cluster(negative, 2)


class TestLinalgFinite:
    def test_solve_det_rank_reject_nonfinite_and_strings(self) -> None:
        from cds2.linalg import det, rank, solve

        with pytest.raises(TypeError):
            solve([["3", "1"], ["1", "2"]], [9.0, 8.0])
        with pytest.raises(ValueError):
            solve([[float("nan"), 0.0], [0.0, 1.0]], [1.0, 1.0])
        with pytest.raises(ValueError):
            det([[float("nan"), 0.0], [0.0, 1.0]])
        with pytest.raises(ValueError):
            rank([[1.0, 0.0], [0.0, 1.0]], tol=float("nan"))

    def test_solve_overflow_raises(self) -> None:
        from cds2.linalg import solve

        with pytest.raises(OverflowError):
            solve([[5e-324, 0.0], [0.0, 5e-324]], [1.0, 1.0])


class TestCliCleanErrors:
    def test_stats_nan_is_clean_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        from cds2.cli import main

        with pytest.raises(SystemExit, match="finite"):
            main(["stats", "nan,1,2"])
        assert "Traceback" not in capsys.readouterr().err

    def test_integrate_nan_and_overflow_are_clean_errors(self) -> None:
        from cds2.cli import main

        assert main(["integrate", "sin", "--a", "nan", "--b", "1"]) == 1
        assert main(["integrate", "exp", "--a", "0", "--b", "1e308"]) == 1

    def test_plot_solve_entropy_bad_inputs_are_clean(self) -> None:
        from cds2.cli import main

        with pytest.raises(SystemExit):
            main(["plot", "nan,1,2"])
        with pytest.raises(SystemExit):
            main(["solve", "--coeffs", "nan,1"])
        assert main(["entropy", "0.5,0.5", "--base", "nan"]) == 1
        assert main(["entropy", "0.5,0.5", "--base", "0.5"]) == 1

    def test_linsolve_nan_is_clean_error(self) -> None:
        from cds2.cli import main

        with pytest.raises(SystemExit, match="finite"):
            main(["linsolve", "--a", "nan,0;0,1", "--b", "1,1"])


class TestGuidedFit:
    def test_perfect_fit_manifest_is_strict_json(self, tmp_path: Path) -> None:
        import numpy as np

        from cds2.guided_fit import FitDataset, manifest_dict, run_guided_fit

        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        dataset = FitDataset("linear", x, 2.0 * x + 1.0, None, str(tmp_path / "d.csv"))
        result = run_guided_fit((dataset,), "linear")
        payload = manifest_dict(result, (dataset,))
        text = json.dumps(payload, allow_nan=False)
        assert "Infinity" not in text
        assert "NaN" not in text

    def test_rerun_rejects_duplicate_keys_and_bad_payloads(self, tmp_path: Path) -> None:
        from cds2.guided_fit import rerun_manifest

        dup = tmp_path / "dup.json"
        dup.write_text('{"result": {}, "result": {}}', encoding="utf-8")
        with pytest.raises(ValueError):
            rerun_manifest(dup)
        bad = tmp_path / "bad.json"
        bad.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ValueError):
            rerun_manifest(bad)
        empty = tmp_path / "empty.json"
        empty.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError):
            rerun_manifest(empty)

    def test_guided_fit_seed_and_pilot_must_be_ints(self, tmp_path: Path) -> None:
        import numpy as np

        from cds2.guided_fit import FitDataset, recommend_model, run_guided_fit

        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        dataset = FitDataset("d", x, x, None, str(tmp_path / "d.csv"))
        with pytest.raises(TypeError):
            run_guided_fit((dataset,), "linear", seed=1.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            recommend_model((dataset,), max_pilot_points=2000.0)  # type: ignore[arg-type]


class TestKnowledgeGraphFixes:
    def test_has_cycle_ignores_duplicate_edges(self) -> None:
        from cds2.knowledge import Concept, KnowledgeGraph, Relation

        graph = KnowledgeGraph()
        graph.add_concept(Concept("a"))
        graph.add_concept(Concept("b"))
        graph.add_relation(Relation("a", "b", "feeds"))
        graph.add_relation(Relation("a", "b", "feeds"))
        assert graph.has_cycle() is False

    def test_notebook_add_rejects_string_tags(self) -> None:
        from cds2.knowledge import Notebook

        notebook = Notebook()
        with pytest.raises(TypeError):
            notebook.add("t", "b", tags="abc")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            notebook.add("t", "b", linked_concepts="ECG")  # type: ignore[arg-type]


class TestDataSetSchema:
    def test_later_row_columns_are_not_lost(self) -> None:
        from cds2.data_analysis import DataSet

        ds = DataSet([{"a": 1}, {"a": 2, "b": 99}])
        assert "b" in ds.columns
        assert ds.column("b") == [None, 99]

    def test_filter_all_out_keeps_schema(self) -> None:
        from cds2.data_analysis import DataSet

        ds = DataSet([{"a": 1, "b": 2}])
        kept = ds.filter(lambda row: False)
        assert kept.columns == ["a", "b"]
        assert kept.shape[0] == 0

    def test_duplicate_columns_rejected(self) -> None:
        import pandas as pd

        from cds2.data_analysis import DataSet
        from cds2.io import summarize

        dup = pd.DataFrame([[1, 2]], columns=["a", "a"])
        with pytest.raises(ValueError):
            DataSet(dup)
        with pytest.raises(ValueError):
            summarize(dup)


class TestBayesValidation:
    def test_beta_binomial_rejects_bad_priors(self) -> None:
        from cds2.bayes import beta_binomial_update

        with pytest.raises(ValueError):
            beta_binomial_update(-1, 0)
        with pytest.raises(ValueError):
            beta_binomial_update(1, 2, prior_alpha=float("nan"))
        posterior = beta_binomial_update(1, 2, prior_alpha=2.9, prior_beta=1.9)
        assert posterior.alpha == pytest.approx(3.9)
        assert posterior.beta == pytest.approx(3.9)

    def test_gamma_poisson_rejects_negative_shape(self) -> None:
        from cds2.bayes import gamma_poisson_update

        with pytest.raises(ValueError):
            gamma_poisson_update(-5)
        with pytest.raises(ValueError):
            gamma_poisson_update(3, prior_shape=-1.0)

    def test_normal_normal_rejects_empty_and_nan(self) -> None:
        from cds2.bayes import normal_normal_update

        with pytest.raises(ValueError):
            normal_normal_update([], 1.0)
        with pytest.raises(ValueError):
            normal_normal_update([1.0, float("nan")], 1.0)


class TestFinanceStatsReliability:
    def test_annualized_volatility_requires_two_finite_returns(self) -> None:
        from cds2.finance import annualized_volatility

        with pytest.raises(ValueError):
            annualized_volatility([])
        with pytest.raises(ValueError):
            annualized_volatility([0.01])
        with pytest.raises((TypeError, ValueError)):
            annualized_volatility([0.01, 0.02], periods_per_year=float("nan"))  # type: ignore[arg-type]

    def test_black_scholes_rejects_nan_spot(self) -> None:
        from cds2.finance import black_scholes

        with pytest.raises(ValueError):
            black_scholes(float("nan"), 100.0, 1.0, 0.05, 0.2)

    def test_monte_carlo_var_simulations_must_be_int(self) -> None:
        from cds2.finance import monte_carlo_var

        with pytest.raises(TypeError):
            monte_carlo_var([0.01, -0.02, 0.03], simulations=100.5)  # type: ignore[arg-type]

    def test_describe_huge_values_stay_finite(self) -> None:
        from cds2.stats import describe

        result = describe([0.0, 1e200])
        assert math.isfinite(result.std)
        assert math.isfinite(result.skewness)
        assert math.isfinite(result.kurtosis)
        with pytest.raises(TypeError):
            describe(["1", "2", "3"])  # type: ignore[arg-type]

    def test_eta_squared_from_f_overflow_safe(self) -> None:
        from cds2.stats import eta_squared_from_f

        assert eta_squared_from_f(1e308, 10, 1) == pytest.approx(1.0)

    def test_paired_and_kruskal_constant_samples(self) -> None:
        from cds2.stats import kruskal_wallis, paired_t_test

        with pytest.raises(ValueError):
            paired_t_test([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        with pytest.raises(ValueError):
            kruskal_wallis([1.0, 1.0], [1.0, 1.0])

    def test_streaming_stats_merge_type_and_overflow(self) -> None:
        from cds2.stats import StreamingStats

        stats = StreamingStats()
        with pytest.raises(TypeError):
            stats.merge(None)  # type: ignore[arg-type]
        stats.push(1e308)
        stats.push(1e308)
        assert math.isfinite(stats.mean)
        assert stats.mean == pytest.approx(1e308)
        other = StreamingStats().push([1.0])
        merged = stats.merge(other)
        assert merged.mean == pytest.approx(1e308 * (2.0 / 3.0), rel=1e-12)

    def test_availability_overflow_safe(self) -> None:
        from cds2.reliability import availability

        assert availability(1e308, 1e308) == pytest.approx(0.5)

    def test_weibull_fit_rejects_string_mask(self) -> None:
        from cds2.reliability import weibull_fit

        with pytest.raises(ValueError):
            weibull_fit([1.0, 2.0, 3.0], failures_mask=["False", "False", "True"])


class TestCoercions:
    def test_modeling_constant_rejects_coercion(self) -> None:
        from cds2.modeling import Constant

        with pytest.raises(TypeError):
            Constant("1.5")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Constant(True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Constant(float("nan"))

    def test_autograd_value_rejects_coercion_and_accepts_numpy_int(self) -> None:
        from cds2.nlp.autograd import Value

        with pytest.raises(TypeError):
            Value("1.5")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Value(True)  # type: ignore[arg-type]
        result = Value(1.0) + np.int64(2)
        assert result.data == pytest.approx(3.0)

    def test_full_factorial_rejects_strings_and_floats(self) -> None:
        from cds2.design import full_factorial

        with pytest.raises(TypeError):
            full_factorial("23")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            full_factorial([2.9, 3.9])  # type: ignore[arg-type]

    def test_accuracy_score_rejects_fractional_labels(self) -> None:
        from cds2.ml import accuracy_score

        with pytest.raises(ValueError):
            accuracy_score([0.9, 1.9], [0, 1])
        assert accuracy_score([0, 1], [0, 1]) == 1.0

    def test_derivative_and_logistic_reject_strings(self) -> None:
        from cds2.calculus import derivative
        from cds2.chaos import logistic_map

        with pytest.raises(TypeError):
            derivative(lambda x: x * x, "2")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            logistic_map(3.9, x0="0.4")  # type: ignore[arg-type]


class TestIntParameterValidation:
    def test_tsp_start_and_tour_validation(self) -> None:
        from cds2.combinatorial import nearest_neighbor_tsp, two_opt

        matrix = [[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]]
        with pytest.raises(TypeError):
            nearest_neighbor_tsp(matrix, start=0.5)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            two_opt([0, 1], matrix)
        with pytest.raises(ValueError):
            two_opt([0, 1, 1, 0], matrix)

    def test_knapsack_rejects_negative_and_infinite(self) -> None:
        from cds2.combinatorial import knapsack_01

        with pytest.raises(ValueError):
            knapsack_01([-1, 2], [3, 4], 5)
        with pytest.raises(ValueError):
            knapsack_01([1, 2], [float("inf"), 4], 5)
        with pytest.raises(ValueError):
            knapsack_01([1, 2], [float("nan"), 4], 5)

    def test_quantum_circuit_int_validation(self) -> None:
        from cds2.quantum import QuantumCircuit

        with pytest.raises(TypeError):
            QuantumCircuit(2.0)  # type: ignore[arg-type]
        circuit = QuantumCircuit(2)
        with pytest.raises(ValueError):
            circuit.rx(0, float("nan"))

    def test_wavelet_levels_must_be_int(self) -> None:
        from cds2.wavelets import dwt_levels

        with pytest.raises(TypeError):
            dwt_levels([1.0, 2.0, 3.0, 4.0], levels=2.0)  # type: ignore[arg-type]

    def test_ml_int_params(self) -> None:
        from cds2.ml import PCA, KMeans, LogisticRegression

        with pytest.raises(TypeError):
            LogisticRegression(max_iter=10.5)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            KMeans(n_clusters=2.0)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            PCA(n_components=1.5)  # type: ignore[arg-type]

    def test_attention_heads_validation(self) -> None:
        from cds2.nlp.attention import multi_head_attention

        with pytest.raises(ValueError):
            multi_head_attention(np.zeros((2, 4)), np.zeros((2, 4)), np.zeros((2, 4)), heads=0)
        with pytest.raises(TypeError):
            multi_head_attention(np.zeros((2, 4)), np.zeros((2, 4)), np.zeros((2, 4)), heads=2.0)  # type: ignore[arg-type]

    def test_acf_and_chaos_int_params(self) -> None:
        from cds2.timeseries import acf

        with pytest.raises(TypeError):
            acf([1.0, 2.0, 3.0, 4.0], nlags=2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            acf([1.0, float("nan"), 3.0], nlags=2)


class TestModelingDeep:
    def test_deep_negate_evaluates_and_diffs(self) -> None:
        from cds2.modeling import Negate, Variable, diff, evaluate, iter_postorder

        expr = Variable("x")
        for _ in range(3000):
            expr = Negate(expr)
        assert evaluate(expr, {"x": 1.0}) == pytest.approx(1.0)
        assert expr.variables() == {"x"}
        assert len(list(iter_postorder(expr))) == 3001
        derivative = diff(expr, "x")
        assert evaluate(derivative, {"x": 1.0}) == pytest.approx(1.0)

    def test_simplify_leaves_undefined_constant_folds(self) -> None:
        from cds2.modeling import Constant, Divide, Power, evaluate, simplify

        folded = simplify(Divide(Constant(1.0), Constant(0.0)))
        assert isinstance(folded, Divide)
        with pytest.raises(ZeroDivisionError):
            evaluate(folded, {})
        folded_power = simplify(Power(Constant(-1.0), Constant(0.5)))
        assert isinstance(folded_power, Power)

    def test_deep_autograd_backward(self) -> None:
        from cds2.nlp.autograd import Value

        value = Value(1.0)
        for _ in range(2000):
            value = value + Value(0.0)
        value.backward()
        assert value.grad == pytest.approx(1.0)


class TestGraphSpatialFinite:
    def test_tsp_distance_matrix_rejects_nan(self) -> None:
        from cds2.combinatorial import nearest_neighbor_tsp

        with pytest.raises(ValueError):
            nearest_neighbor_tsp([[0.0, float("nan")], [float("nan"), 0.0]])


class TestMlShapeValidation:
    def test_scaler_rejects_empty_fit_and_wrong_width(self) -> None:
        from cds2.ml import StandardScaler

        with pytest.raises(ValueError):
            StandardScaler().fit(np.empty((0, 2)))
        scaler = StandardScaler().fit(np.array([[1.0, 2.0], [3.0, 4.0]]))
        with pytest.raises(ValueError):
            scaler.transform(np.array([[10.0]]))

    def test_pca_component_range(self) -> None:
        from cds2.ml import PCA

        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        with pytest.raises(ValueError):
            PCA(n_components=99).fit(data)
        with pytest.raises(ValueError):
            PCA(n_components=0).fit(data)

    def test_pcaskl_component_range_and_width(self) -> None:
        from cds2.estimator.decomposition import PCASKL

        data = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        with pytest.raises(ValueError):
            PCASKL(n_components=0).fit(data)
        with pytest.raises(ValueError):
            PCASKL(n_components=99).fit(data)
        fitted = PCASKL(n_components=1).fit(data)
        with pytest.raises(ValueError):
            fitted.transform(np.array([[1.0]]))
        single = PCASKL().fit(np.array([[1.0, 2.0]]))
        assert single.explained_variance_.tolist() == [0.0]

    def test_estimator_score_rejects_nan_y(self) -> None:
        from cds2.estimator.linear import RidgeSGD

        model = RidgeSGD(max_iter=5).fit(np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 3.0]))
        with pytest.raises(ValueError):
            model.score(np.array([[1.0], [2.0]]), np.array([float("nan"), 1.0]))

    def test_linear_regression_shape_mismatch_is_value_error(self) -> None:
        from cds2.ml import LinearRegression

        with pytest.raises(ValueError):
            LinearRegression().fit([[1.0], [2.0]], [1.0])

    def test_accuracy_score_rejects_string_labels(self) -> None:
        from cds2.ml import accuracy_score

        with pytest.raises(ValueError):
            accuracy_score(["a"], [0])  # type: ignore[arg-type]


class TestBayesoptMeta:
    def test_gp_rejects_nan_length_scale_and_nan_y(self) -> None:
        from cds2.bayesopt import GaussianProcess

        with pytest.raises(ValueError):
            GaussianProcess(length_scale=float("nan"))
        gp = GaussianProcess()
        with pytest.raises(ValueError):
            gp.fit([[0.0], [1.0]], [0.0, float("nan")])

    def test_expected_improvement_rejects_infinite_sigma(self) -> None:
        from cds2.bayesopt import expected_improvement

        with pytest.raises(ValueError):
            expected_improvement(0.0, float("inf"), 0.0)
        with pytest.raises(ValueError):
            expected_improvement(0.0, -1.0, 0.0)

    def test_bayes_opt_rejects_multivalue_and_nan_objectives(self) -> None:
        from cds2.bayesopt import bayes_opt

        with pytest.raises(ValueError):
            bayes_opt(lambda x: [3.0, 99.0], [(0.0, 1.0)], n_init=2, n_iter=0)  # type: ignore[return-value]
        with pytest.raises(ValueError):
            bayes_opt(lambda x: float("nan"), [(0.0, 1.0)], n_init=2, n_iter=0)

    def test_metaheuristics_reject_nan_params_and_objectives(self) -> None:
        from cds2.metaheuristics import genetic_minimize, simulated_annealing

        bounds = [(0.0, 1.0)]
        with pytest.raises(ValueError):
            simulated_annealing(
                lambda x: float(x[0]), [0.5], bounds=bounds, initial_temperature=float("nan")
            )
        with pytest.raises(ValueError):
            simulated_annealing(
                lambda x: float(x[0]), [0.5], bounds=bounds, step_scale=float("nan")
            )
        with pytest.raises(TypeError):
            simulated_annealing(lambda x: float(x[0]), [0.5], bounds=bounds, steps=10.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            simulated_annealing(lambda x: float("nan"), [0.5], bounds=bounds, steps=3)
        with pytest.raises(ValueError):
            genetic_minimize(lambda x: float("nan"), bounds)


class TestPdeInfotheoryCalculusScientific:
    def test_pde_rejects_nonfinite_length(self) -> None:
        from cds2.pde import heat_equation_1d

        with pytest.raises(ValueError):
            heat_equation_1d([0.0, 0.0, 0.0], 1.0, float("inf"), 0.1, 3)

    def test_infotheory_base_must_exceed_one(self) -> None:
        from cds2.infotheory import entropy

        with pytest.raises(ValueError):
            entropy([0.5, 0.5], base=0.5)
        with pytest.raises(ValueError):
            entropy([0.5, 0.5], base=float("nan"))

    def test_derivative_step_validation(self) -> None:
        from cds2.calculus import derivative

        with pytest.raises(ValueError):
            derivative(lambda x: x * x, 1.0, step=0.0)
        with pytest.raises(ValueError):
            derivative(lambda x: x * x, 1.0, step=float("nan"))

    def test_scientific_degenerate_inputs(self) -> None:
        from cds2.scientific import de_broglie_wavelength, lorentz_factor

        with pytest.raises(ValueError):
            de_broglie_wavelength(1e-27, 0.0)
        with pytest.raises(ValueError):
            lorentz_factor(float("nan"))
        with pytest.raises(ValueError):
            lorentz_factor(4e8)


class TestLocalCluster:
    def test_image_kernel_and_binarize_validation(self) -> None:
        import numpy as np

        from cds2.image import binarize, downsample, gaussian_kernel

        with pytest.raises(ValueError):
            gaussian_kernel(sigma=float("nan"))
        with pytest.raises(ValueError):
            binarize(np.ones((2, 2)), threshold=float("nan"))
        with pytest.raises(ValueError):
            downsample(np.ones((2, 2)), factor=4)
        with pytest.raises(TypeError):
            downsample(np.ones((4, 4)), factor=2.0)  # type: ignore[arg-type]

    def test_text_cosine_overflow_and_tfidf_string_guard(self) -> None:
        from cds2.text import cosine_similarity, tfidf_matrix

        assert cosine_similarity([1e200, 1e200], [1e200, 0.0]) == pytest.approx(1 / math.sqrt(2))
        with pytest.raises(TypeError):
            tfidf_matrix("hello world")  # type: ignore[arg-type]

    def test_genetics_align_rejects_nan_scores(self) -> None:
        from cds2.genetics import global_align

        with pytest.raises(ValueError):
            global_align("ACGT", "ACGT", match_score=float("nan"))

    def test_quality_validation(self) -> None:
        from cds2.quality import ewma_chart, p_chart, process_capability

        with pytest.raises(ValueError):
            ewma_chart([1.0, 2.0, 3.0], width=-1.0)
        with pytest.raises(ValueError):
            ewma_chart([1.0, 2.0, 3.0], width=float("nan"))
        with pytest.raises(ValueError):
            p_chart([-1, 2], [10, 10])
        with pytest.raises(ValueError):
            process_capability([1.0, 2.0, 3.0], lsl=5.0, usl=1.0)

    def test_game_theory_and_rl_validation(self) -> None:
        from cds2.game_theory import expected_payoff, iterated_elimination
        from cds2.rl import Bandit, GridWorld, QTable

        with pytest.raises(ValueError):
            expected_payoff([[1.0, 0.0], [0.0, 1.0]], [-0.5, 1.5], [1.0, 0.0])
        with pytest.raises(TypeError):
            iterated_elimination([[1]], [[1]], max_rounds=float("nan"))  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Bandit([float("nan"), 0.5])
        world = GridWorld(2, 2)
        with pytest.raises(ValueError):
            world.step(999, 0)
        table = QTable(3, 2)
        with pytest.raises(ValueError):
            table.act_greedy(-1, np.random.default_rng(0))

    def test_sde_signals_interp_validation(self) -> None:
        from cds2.interpolate import linear_interp
        from cds2.sde import sde_euler_maruyama
        from cds2.signals import fftfreq, moving_average

        with pytest.raises(ValueError):
            fftfreq(4, dt=0.0)
        with pytest.raises(ValueError):
            fftfreq(4, dt=float("nan"))
        with pytest.raises(TypeError):
            moving_average([1.0, 2.0], window=2.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            linear_interp(1.5, [2.0, 1.0, 0.0], [10.0, 20.0, 30.0])
        with pytest.raises(ValueError):
            sde_euler_maruyama(
                lambda y, t: y, lambda y, t: y, [1.0], (-1e308, 1e308), dt=0.1, n_paths=2
            )
        with pytest.raises(ValueError):
            sde_euler_maruyama(
                lambda y, t: y,
                lambda y, t: y,
                [1.0],
                (0.0, 1.0),
                dt=0.1,
                n_paths=True,  # type: ignore[arg-type]
            )


class TestCoverageFillers:
    def test_finite_numbers_helper(self) -> None:
        from cds2._validation import finite_numbers

        assert finite_numbers([1, 2.5], "xs") == [1.0, 2.5]
        with pytest.raises(TypeError):
            finite_numbers([1, "2"], "xs")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            finite_numbers([1, float("inf")], "xs")

    def test_naive_bayes_rejects_nan_labels(self) -> None:
        from cds2.bayes import NaiveBayes

        with pytest.raises(ValueError):
            NaiveBayes().fit([[0.0], [1.0], [2.0]], [0.0, float("nan"), 1.0])

    def test_ucb_rejects_negative_sigma(self) -> None:
        from cds2.bayesopt import upper_confidence_bound

        with pytest.raises(ValueError):
            upper_confidence_bound(0.0, -1.0)

    def test_correlation_dimension_sample_limit_validation(self) -> None:
        from cds2.chaos import correlation_dimension

        signal = [0.0, 1.0, 0.5, 1.5, 0.25, 1.25, 0.75, 1.75] * 4
        with pytest.raises(ValueError):
            correlation_dimension(signal, sample_limit=0)
        with pytest.raises(TypeError):
            correlation_dimension(signal, sample_limit=2.5)  # type: ignore[arg-type]

    def test_two_opt_empty_tour(self) -> None:
        from cds2.combinatorial import two_opt

        with pytest.raises(ValueError):
            two_opt([], [[0.0, 1.0], [1.0, 0.0]])  # type: ignore[arg-type]

    def test_gd_score_rejects_nan_y(self) -> None:
        from cds2.estimator.linear import LinearRegressionGD

        model = LinearRegressionGD(max_iter=5).fit(
            np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 2.0, 3.0])
        )
        with pytest.raises(ValueError):
            model.score(np.array([[1.0]]), np.array([float("nan")]))

    def test_sharpe_requires_two_returns(self) -> None:
        from cds2.finance import sharpe_ratio

        with pytest.raises(ValueError):
            sharpe_ratio([0.01])

    def test_rerun_rejects_corrupt_json_and_missing_cfg_keys(self, tmp_path: Path) -> None:
        from cds2.guided_fit import rerun_manifest

        corrupt = tmp_path / "corrupt.json"
        corrupt.write_text("{nope", encoding="utf-8")
        with pytest.raises(ValueError):
            rerun_manifest(corrupt)
        missing = tmp_path / "missing.json"
        missing.write_text('{"result": {}, "inputs": []}', encoding="utf-8")
        with pytest.raises(ValueError):
            rerun_manifest(missing)

    def test_linear_interp_rejects_empty_knowns(self) -> None:
        from cds2.interpolate import linear_interp

        with pytest.raises(ValueError):
            linear_interp(1.5, [], [])
        with pytest.raises(ValueError):
            linear_interp(1.5, [1.0, 2.0], [1.0])

    def test_concept_rejects_none_summary(self) -> None:
        from cds2.knowledge import Concept

        with pytest.raises(TypeError):
            Concept("a", summary=None)  # type: ignore[arg-type]

    def test_sa_rejects_nonpositive_step_scale(self) -> None:
        from cds2.metaheuristics import simulated_annealing

        with pytest.raises(ValueError):
            simulated_annealing(lambda x: float(x[0]), [0.5], step_scale=0.0, steps=2)

    def test_timed_preserves_existing_tracemalloc(self) -> None:
        import tracemalloc

        from cds2.prof.profiler import timed

        @timed
        def work(x: float) -> float:
            return x + 1.0

        tracemalloc.start()
        try:
            assert work(1.0) == 2.0
            assert tracemalloc.is_tracing()
        finally:
            tracemalloc.stop()

    def test_qlearn_rejects_bad_max_steps(self) -> None:
        from cds2.rl import GridWorld, q_learn

        with pytest.raises(ValueError):
            q_learn(GridWorld(2, 2), episodes=1, max_steps=-5)
        with pytest.raises(TypeError):
            q_learn(GridWorld(2, 2), episodes=1, max_steps=2.5)  # type: ignore[arg-type]
        values, _returns = q_learn(GridWorld(2, 2), episodes=1, max_steps=5, seed=0)
        assert values.shape == (4, 4)

    def test_convert_units_below_absolute_zero(self) -> None:
        from cds2.scientific import convert_units

        with pytest.raises(ValueError):
            convert_units(-1000.0, "C", "K")

    def test_smallest_eigenpairs_and_truncated_svd_k_bounds(self) -> None:
        from cds2.sparse import smallest_eigenpairs, truncated_svd

        matrix = np.diag([1.0, 2.0, 3.0, 4.0])
        with pytest.raises(ValueError):
            smallest_eigenpairs(matrix, k=4)
        with pytest.raises(ValueError):
            truncated_svd(matrix, k=4)

    def test_laplacian_rejects_nan_weights(self) -> None:
        from cds2.spectral import laplacian

        with pytest.raises(ValueError):
            laplacian([[0.0, float("nan")], [float("nan"), 0.0]])

    def test_eta_squared_zero_f(self) -> None:
        from cds2.stats import eta_squared_from_f

        assert eta_squared_from_f(0.0, 10, 1) == 0.0

    def test_jacobian_hessian_step_validation(self) -> None:
        import numpy as np

        from cds2.calculus import hessian, jacobian

        f = lambda v: np.array([v[0] ** 2, v[0] * v[1]])  # noqa: E731
        with pytest.raises(ValueError):
            jacobian(f, [1.0, 2.0], step=0.0)
        with pytest.raises(ValueError):
            jacobian(f, [1.0, 2.0], step=float("nan"))
        assert jacobian(f, [1.0, 2.0], step=0.01).shape == (2, 2)
        scalar_f = lambda v: float(v[0] ** 2 + v[1] ** 2)  # noqa: E731
        with pytest.raises(ValueError):
            hessian(scalar_f, [1.0, 2.0], step=0.0)
        assert hessian(scalar_f, [1.0, 2.0]).shape == (2, 2)

    def test_history_more_malformed_records(self, tmp_path: Path) -> None:
        from cds2.prof.history import BenchHistory

        history = BenchHistory(repo_root=tmp_path, history_dir=tmp_path)
        cases = [
            '{"timestamp": 123, "entries": []}\n',
            '{"timestamp": "2026-01-01T00:00:00+00:00", "env": "x", "entries": []}\n',
            '{"timestamp": "2026-01-01T00:00:00+00:00", "entries": ["x"]}\n',
        ]
        for index, content in enumerate(cases):
            target = tmp_path / f"bad{index}.jsonl"
            target.write_text(content, encoding="utf-8")
            with pytest.raises(ValueError):
                history.load_range()
            target.unlink()
        future = tmp_path / "future.jsonl"
        future.write_text(
            '{"timestamp": "2026-06-01T00:00:00+00:00", "entries": [{"name": "r", "baseline_seconds": 1.0, "cds2_seconds": 2.0}]}\n',
            encoding="utf-8",
        )
        assert len(history.load_range(end="2026-01-01T00:00:00+00:00")) == 0
        assert len(history.load_range(end="2026-07-01T00:00:00+00:00")) == 1

    def test_paired_normal_path_and_json_safe_helper(self) -> None:
        from cds2.guided_fit import _json_safe
        from cds2.stats import paired_t_test

        result = paired_t_test([1.0, 2.0, 3.0, 5.0], [1.0, 1.0, 2.0, 3.0])
        assert math.isfinite(result.statistic)
        assert _json_safe({"a": [float("inf"), 1.0]}) == {"a": [None, 1.0]}

    def test_fit_parameters_validation(self) -> None:
        from cds2.modeling import Constant, MathModel, Variable

        model = MathModel.from_formula(Constant(1.0) * Variable("a"), Constant(0.0))
        with pytest.raises(ValueError):
            model.fit_parameters({"a": 1.0}, [])
        with pytest.raises(ValueError):
            model.fit_parameters({"a": 1.0}, [({}, 1.0)], learning_rate=float("nan"))
        with pytest.raises(ValueError):
            model.fit_parameters({"a": 1.0}, [({}, 1.0)], learning_rate=0.0)
        with pytest.raises(ValueError):
            model.fit_parameters({"a": 1.0}, [({}, 1.0)], epochs=0)

    def test_diff_general_power_not_implemented(self) -> None:
        from cds2.modeling import Power, Variable, diff

        with pytest.raises(NotImplementedError):
            diff(Power(Variable("x"), Variable("y")), "x")


class TestProfIntegrity:
    def test_history_entry_cannot_spoof_record_fields(self, tmp_path: Path) -> None:
        from cds2.prof.history import BenchHistory

        history = BenchHistory(repo_root=tmp_path, history_dir=tmp_path)
        record = {
            "timestamp": "2026-01-01T10:00:00+00:00",
            "commit": "realcommit",
            "env": {"cpu": "CPU-A"},
            "entries": [
                {
                    "name": "run",
                    "baseline_library": "numpy",
                    "baseline_seconds": 1.0,
                    "cds2_seconds": 2.0,
                    "timestamp": "1999-01-01T00:00:00+00:00",
                    "commit": "spoofed",
                    "cpu": "CPU-B",
                    "value": 2.0,
                }
            ],
        }
        (tmp_path / "run.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
        frame = history.load_range(end="2026-01-01")
        assert len(frame) == 1
        row = frame.iloc[0]
        assert row["timestamp"] == "2026-01-01T10:00:00+00:00"
        assert row["commit"] == "realcommit"
        assert row["cpu"] == "CPU-A"

    def test_history_load_range_rejects_malformed_records(self, tmp_path: Path) -> None:
        from cds2.prof.history import BenchHistory

        history = BenchHistory(repo_root=tmp_path, history_dir=tmp_path)
        (tmp_path / "bad.jsonl").write_text("[1, 2, 3]\n", encoding="utf-8")
        with pytest.raises(ValueError):
            history.load_range()
        dup = tmp_path / "dup.jsonl"
        dup.write_text('{"timestamp": "a", "timestamp": "b", "entries": []}\n', encoding="utf-8")
        (tmp_path / "bad.jsonl").unlink()
        with pytest.raises(ValueError):
            history.load_range()
        bad_entries = tmp_path / "badentries.jsonl"
        bad_entries.write_text(
            '{"timestamp": "2026-01-01T00:00:00+00:00", "entries": "nope"}\n', encoding="utf-8"
        )
        dup.unlink()
        with pytest.raises(ValueError):
            history.load_range()


class TestSpatialAndProfExtras:
    def test_spatial_rejects_nan_inputs(self) -> None:
        from cds2.spatial import build_weight_matrix, morans_i, nearest_neighbor_index

        points = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
        with pytest.raises(ValueError):
            build_weight_matrix(points, cutoff=float("nan"))
        weights = build_weight_matrix(points)
        with pytest.raises(ValueError):
            morans_i([1.0, float("nan"), 2.0, 3.0], weights)
        with pytest.raises(ValueError):
            nearest_neighbor_index(points, area=float("nan"))

    def test_wavelet_denoise_rejects_nan_threshold(self) -> None:
        from cds2.wavelets import wavelet_denoise

        with pytest.raises(ValueError):
            wavelet_denoise([1.0, 2.0, 3.0, 4.0], threshold_factor=float("nan"))

    def test_gate_rejects_nan_tolerance_and_float_lookback(self) -> None:
        from cds2.prof.gates import RegressionGate

        with pytest.raises(ValueError):
            RegressionGate(tolerance=float("nan"))
        with pytest.raises(TypeError):
            RegressionGate(lookback=1.5)  # type: ignore[arg-type]

    def test_profiler_preserves_existing_tracemalloc(self) -> None:
        import tracemalloc

        from cds2.prof.profiler import profile

        tracemalloc.start()
        try:
            profile(lambda: 1.0, repeats=2)
            assert tracemalloc.is_tracing()
        finally:
            tracemalloc.stop()
        with pytest.raises(TypeError):
            profile(lambda: 1.0, repeats=2.0)  # type: ignore[arg-type]
