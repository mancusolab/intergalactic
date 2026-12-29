# pattern: Functional Core

import io
import json
import logging
import re

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from scipy.sparse.linalg import aslinearoperator, LinearOperator

from intergalactic import cli
from intergalactic.likelihood import VarianceComponents


class _DenseLinearArg(LinearOperator):
    def __init__(self, haplotypes: np.ndarray, iids: list[str]) -> None:
        super().__init__(np.dtype(np.float64), haplotypes.shape)
        self.haplotypes = haplotypes
        self.iids = iids

    def _matvec(self, x):
        return self.haplotypes @ np.asarray(x)

    def _rmatvec(self, x):
        return self.haplotypes.T @ np.asarray(x)

    def _matmat(self, X):
        return self.haplotypes @ np.asarray(X)

    def _rmatmat(self, X):
        return self.haplotypes.T @ np.asarray(X)


@dataclass(frozen=True)
class _FakeFit:
    variance_components: VarianceComponents
    fixed_effects: np.ndarray
    log_likelihood: float
    negative_log_likelihood: float
    success: bool
    message: str
    n_iterations: int
    accepted_steps: int
    rejected_steps: int
    trust_radius: float
    logdet_method: str
    projected_score_norm: float


class _FakeLinearARG:
    shape = (4, 3)
    iids = ["sample_a", "sample_a", "sample_b", "sample_b"]
    variants: pl.DataFrame | pl.LazyFrame = pl.DataFrame({"CHROM": ["1"]}).lazy()

    def __init__(self) -> None:
        self.filtered_bed: pl.DataFrame | None = None

    def filter_variants_by_bed(self, bed):
        self.filtered_bed = bed


@pytest.mark.parametrize("subset", [False, True])
def test_cli_loads_phenotype_and_covariates_by_linear_arg_iids(tmp_path: Path, monkeypatch, subset):
    phenotype_path = tmp_path / "phenotypes.tsv"
    phenotype_path.write_text("iid\ty\nsample_b\t2.5\nsample_a\t1.5\n")
    covariate_path = tmp_path / "covariates.tsv"
    covariate_path.write_text("iid\tage\tpc1\nsample_a\t40\t0.1\nsample_b\t50\t-0.2\n")
    bundle_path = tmp_path / "bundle.h5"
    output_path = tmp_path / "fit.json"
    captured = {}

    def fake_load_linear_arg(path, *, region):
        captured["bundle_path"] = path
        captured["region"] = region
        return cli.LinearArgSelection(
            linear_arg=_DenseLinearArg(
                np.array(
                    [
                        [0.0, 1.0, 0.0],
                        [1.0, 0.0, 1.0],
                        [1.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
                ["sample_a", "sample_a", "sample_b", "sample_b"],
            )
            if not subset
            else _DenseLinearArg(
                np.array(
                    [
                        [0.0, 1.0, 0.0],
                        [1.0, 0.0, 1.0],
                        [1.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 1.0],
                    ]
                ),
                ["sample_a", "sample_a", "sample_b", "sample_b", "absent", "absent"],
            ),
            block_name="chr1:1-10",
            region="chr1:1-10",
        )

    def fake_optimize(y, additive, interaction, **kwargs):
        captured["y"] = y
        captured["covariates"] = kwargs["covariates"]
        captured["additive_shape"] = additive.shape
        captured["interaction_shape"] = interaction.shape
        return _FakeFit(
            variance_components=VarianceComponents(1e-10, 0.5, 0.25),
            fixed_effects=np.array([0.1, 0.2]),
            log_likelihood=-3.0,
            negative_log_likelihood=3.0,
            success=True,
            message="ok",
            n_iterations=2,
            accepted_steps=1,
            rejected_steps=0,
            trust_radius=1.0,
            logdet_method="cholesky",
            projected_score_norm=0.0,
        )

    monkeypatch.setattr(cli, "load_linear_arg_selection", fake_load_linear_arg)
    monkeypatch.setattr(cli, "optimize_variance_components", fake_optimize)

    exit_code = cli.main(
        [
            "fit",
            str(bundle_path),
            "--region",
            "chr1:1-10",
            "--phenotype",
            str(phenotype_path),
            "--phenotype-id-column",
            "iid",
            "--phenotype-column",
            "y",
            "--covariates",
            str(covariate_path),
            "--covariate-id-column",
            "iid",
            "--covariate-columns",
            "age",
            "pc1",
            "--output",
            str(output_path),
            *(["--allow-sample-subset"] if subset else []),
        ]
    )

    assert exit_code == 0
    assert captured["bundle_path"] == bundle_path
    assert captured["region"] == "chr1:1-10"
    np.testing.assert_allclose(captured["y"], np.array([1.5, 2.5]))
    np.testing.assert_allclose(captured["covariates"], np.array([[40.0, 0.1], [50.0, -0.2]]))
    assert captured["additive_shape"] == (2, 2)
    assert captured["interaction_shape"] == (2, 2)
    assert output_path.exists()
    log_text = Path(f"{output_path}.log").read_text()
    assert re.search(r"\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} - INFO\] Starting intergalactic fit", log_text)
    for stage in (
        "Loading LinearARG",
        "Sample alignment retained",
        "Constructing additive GRM",
        "Optimizing variance components",
        "Fit converged",
        "Wrote results",
    ):
        assert stage in log_text
    assert " - DEBUG]" not in log_text
    assert "Variance components at the lower bound: additive" in log_text


def test_cli_rejects_missing_phenotype_rows(tmp_path: Path):
    phenotype_path = tmp_path / "phenotypes.tsv"
    phenotype_path.write_text("iid\ty\nsample_a\t1.5\n")

    sample_ids = ["sample_a", "sample_b"]

    try:
        cli.load_model_inputs(
            phenotype_path=phenotype_path,
            phenotype_id_column="iid",
            phenotype_column="y",
            sample_ids=sample_ids,
        )
    except ValueError as error:
        assert "missing phenotype values" in str(error)
    else:
        raise AssertionError("expected missing phenotype rows to fail")


def test_select_block_name_uses_region_overlap():
    blocks = pl.DataFrame(
        {
            "block_name": ["chr1:1-100", "chr1:100-200"],
            "chrom": ["1", "1"],
            "start": [1, 100],
            "end": [100, 200],
        }
    )

    assert cli.select_block_name(blocks, region="chr1:120-130") == "chr1:100-200"


def test_linear_arg_loader_filters_root_bundle_by_region(tmp_path: Path, monkeypatch):
    fake_linear_arg = _FakeLinearARG()
    captured = {}

    class FakeLinearARGReader:
        @staticmethod
        def read(path, *, block, load_metadata):
            captured["path"] = path
            captured["block"] = block
            captured["load_metadata"] = load_metadata
            return fake_linear_arg

    monkeypatch.setattr(cli, "_import_linear_dag", lambda: (FakeLinearARGReader, lambda _path: None, None))

    selection = cli.load_linear_arg_selection(tmp_path / "root.h5", region="chr1:10-20")

    assert selection.block_name is None
    assert selection.region == "chr1:10-20"
    assert captured["block"] is None
    assert captured["load_metadata"]
    assert fake_linear_arg.filtered_bed is not None
    assert fake_linear_arg.filtered_bed.to_dict(as_series=False) == {
        "chrom": ["1"],
        "chromStart": [10],
        "chromEnd": [20],
    }


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("chromosome", ["1", "chr1"])
def test_loader_matches_uppercase_chromosome_metadata(tmp_path, monkeypatch, lazy, chromosome):
    operator = _FakeLinearARG()
    operator.variants = pl.DataFrame({"CHROM": [chromosome]})
    if lazy:
        operator.variants = operator.variants.lazy()

    class Reader:
        @staticmethod
        def read(*args, **kwargs):
            return operator

    monkeypatch.setattr(cli, "_import_linear_dag", lambda: (Reader, lambda _: None, None))
    cli.load_linear_arg_selection(tmp_path / "test.h5", region="chr1:10-20")
    assert operator.filtered_bed is not None
    assert operator.filtered_bed["chrom"].to_list() == [chromosome]


def test_sample_subset_aligns_inputs_and_both_operator_directions(tmp_path):
    phenotype = tmp_path / "phenotype.tsv"
    phenotype.write_text("IID\ty\nc\t3\na\t1\nb\t2\n")
    covariates = tmp_path / "covariates.tsv"
    covariates.write_text("IID\tage\na\t20\nc\t40\n")
    inputs = cli.load_model_inputs(
        phenotype_path=phenotype,
        phenotype_id_column="IID",
        phenotype_column="y",
        sample_ids=["a", "b", "c", "d"],
        covariate_path=covariates,
        allow_missing_samples=True,
    )
    assert inputs.sample_ids == ["a", "c"]
    np.testing.assert_array_equal(inputs.phenotype, [1, 3])
    np.testing.assert_array_equal(inputs.covariates, [[20], [40]])
    h = np.arange(40.0).reshape(8, 5)
    operator = cli._linear_arg_for_samples(aslinearoperator(h), ["a", "b", "c", "d"], inputs.sample_ids)
    expected = h[[0, 1, 4, 5]]
    np.testing.assert_allclose(operator @ np.ones(5), expected @ np.ones(5))
    np.testing.assert_allclose(operator @ np.eye(5), expected)
    np.testing.assert_allclose(operator.T @ np.ones(4), expected.T @ np.ones(4))
    np.testing.assert_allclose(operator.T @ np.eye(4), expected.T)


def test_sample_subset_rejects_empty_overlap(tmp_path):
    phenotype = tmp_path / "phenotype.tsv"
    phenotype.write_text("IID\ty\nother\t1\n")
    with pytest.raises(ValueError, match="no LinearARG samples"):
        cli.load_model_inputs(
            phenotype_path=phenotype,
            phenotype_id_column="IID",
            phenotype_column="y",
            sample_ids=["a"],
            allow_missing_samples=True,
        )


@pytest.mark.parametrize("family_id", ["0", "family_a"])
def test_automatic_covariates_exclude_family_ids_after_sample_subset(tmp_path, family_id):
    phenotype = tmp_path / "phenotype.tsv"
    phenotype.write_text("IID\ty\na\t1\nb\t2\n")
    covariates = tmp_path / "covariates.tsv"
    covariates.write_text(f"FID\tIID\tPC1\tsex\n{family_id}\tb\t0.2\t0\n{family_id}\ta\t0.1\t1\n")
    inputs = cli.load_model_inputs(
        phenotype_path=phenotype,
        phenotype_id_column="IID",
        phenotype_column="y",
        sample_ids=["a", "b", "absent"],
        covariate_path=covariates,
        allow_missing_samples=True,
    )
    assert inputs.sample_ids == ["a", "b"]
    assert inputs.covariate_names == ["PC1", "sex"]
    assert inputs.covariates is not None
    np.testing.assert_allclose(inputs.covariates, [[0.1, 1.0], [0.2, 0.0]])
    assert np.linalg.matrix_rank(inputs.covariates) == 2


def test_covariate_identifier_defaults_and_explicit_selection():
    raw = pl.DataFrame({"sample": ["a"], "FID": [0], "IID": ["a"], "age": [20]}).lazy()
    assert cli._covariate_columns(raw, id_column="sample", requested_columns=None) == ["age"]
    assert cli._covariate_columns(raw, id_column="sample", requested_columns=["FID", "age"]) == ["FID", "age"]


@pytest.mark.parametrize("verbose", [False, True])
def test_cli_log_destinations_and_repeated_invocations(tmp_path, monkeypatch, verbose):
    root_handlers = list(logging.getLogger().handlers)
    seen_loggers = []

    def fake_run(args, logger):
        seen_loggers.append(logger)
        logger.debug("Debug progress")
        logger.info("Fit progress")
        cli._write_payload({"success": True}, args.output)
        return 0

    monkeypatch.setattr(cli, "_run_fit", fake_run)
    for invocation in range(2):
        path = tmp_path / f"run{invocation}.log"
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = cli.main(
                [
                    "fit",
                    "bundle.h5",
                    "--phenotype",
                    "y.tsv",
                    "--phenotype-column",
                    "y",
                    "--log-file",
                    str(path),
                    *(["--verbose"] if verbose else []),
                ]
            )
        assert result == 0
        assert json.loads(stdout.getvalue()) == {"success": True}
        assert stderr.getvalue().count("Starting intergalactic fit") == 1
        assert path.read_text() == stderr.getvalue()
        assert ("Debug progress" in path.read_text()) == verbose
        assert not seen_loggers[-1].handlers
    assert logging.getLogger().handlers == root_handlers


@pytest.mark.parametrize("verbose", [False, True])
def test_cli_logs_failures_and_returns_nonzero_without_result(tmp_path, monkeypatch, verbose):
    def fail(*args, **kwargs):
        raise ValueError("bad covariate design")

    monkeypatch.setattr(cli, "load_linear_arg_selection", fail)
    output = tmp_path / "fit.json"
    stdout, stderr = io.StringIO(), io.StringIO()
    with redirect_stdout(stdout), redirect_stderr(stderr):
        status = cli.main(
            [
                "fit",
                "bundle.h5",
                "--phenotype",
                "y.tsv",
                "--phenotype-column",
                "y",
                "--output",
                str(output),
                *(["--verbose"] if verbose else []),
            ]
        )
    assert status == 1
    assert stdout.getvalue() == ""
    assert not output.exists()
    log = Path(f"{output}.log").read_text()
    assert " - ERROR] Fit failed" in log
    assert "bad covariate design" in log
    assert ("Traceback" in log) == verbose
    assert "Finished in" not in log


def test_cli_rejects_result_log_path_collision(tmp_path):
    path = tmp_path / "fit.json"
    path.write_text("existing result")
    with pytest.raises(ValueError, match="different paths"):
        cli.main(
            [
                "fit",
                "bundle.h5",
                "--phenotype",
                "y.tsv",
                "--phenotype-column",
                "y",
                "--output",
                str(path),
                "--log-file",
                str(path),
            ]
        )
    assert path.read_text() == "existing result"


def test_subset_keeps_haplotype_pairs_and_batched_transpose():
    widths = []

    class RecordingGraph(_DenseLinearArg):
        def _rmatmat(self, X):
            widths.append(X.shape[1])
            return super()._rmatmat(X)

    h = np.random.default_rng(17).integers(0, 2, size=(6, 9)).astype(float)
    ids = ["a", "b", "c"]
    graph = cli._linear_arg_for_samples(RecordingGraph(h, ids), ids, ["c", "a"])
    additive, interaction = cli.build_regional_kernels(graph, normalization=False)
    selected = h[[4, 5, 0, 1]]
    gram = selected @ selected.T
    pairing = np.array([[1, 1, 0, 0], [0, 0, 1, 1]])
    np.testing.assert_allclose(additive.matmat(np.eye(2)), pairing @ gram @ pairing.T)
    np.testing.assert_allclose(interaction.matmat(np.eye(2)), pairing @ ((gram**2 - gram) / 2) @ pairing.T)
    assert widths == [4]


def test_cli_records_exact_reml_and_signals_nonconvergence(tmp_path, monkeypatch):
    import json

    ids = [f"s{i}" for i in range(8)]
    h = np.random.default_rng(42).integers(0, 2, size=(16, 10)).astype(float)
    selection = cli.LinearArgSelection(_DenseLinearArg(h, ids), None, None)
    monkeypatch.setattr(cli, "load_linear_arg_selection", lambda *args, **kwargs: selection)
    path = tmp_path / "y.tsv"
    path.write_text("IID\ty\n" + "".join(f"{iid}\t{i - 3}\n" for i, iid in enumerate(ids)))
    output = tmp_path / "fit.json"
    args = ["fit", "test.h5", "--phenotype", str(path), "--phenotype-column", "y", "--output", str(output)]
    assert cli.main([*args, "--maxiter", "1"]) == 1
    assert not json.loads(output.read_text())["success"]
    assert cli.main(args) == 0
    payload = json.loads(output.read_text())
    assert payload["method"] == "AI-REML"
    assert payload["logdet_method"] == "cholesky"
    assert payload["projected_score_norm"] <= 1e-5


def test_region_loader_preserves_prefix_from_lazy_vcf_metadata(tmp_path, monkeypatch):
    graph = _FakeLinearARG()
    graph.variants = pl.LazyFrame({"CHROM": ["chr1"], "POS": [15]})

    class Reader:
        @staticmethod
        def read(path, *, block, load_metadata):
            return graph

    monkeypatch.setattr(cli, "_import_linear_dag", lambda: (Reader, lambda path: None, None))
    cli.load_linear_arg_selection(tmp_path / "root.h5", region="1:10-20")
    assert graph.filtered_bed is not None
    assert graph.filtered_bed["chrom"].to_list() == ["chr1"]


def test_scan_chunk_uses_retained_cohort_and_writes_inference(tmp_path, monkeypatch):
    ids = [f"s{i}" for i in range(10)]
    h = np.random.default_rng(42).integers(0, 2, size=(20, 10)).astype(float)
    h[:, 0] = 0
    h[-2:, 0] = 1
    selection = cli.LinearArgSelection(_DenseLinearArg(h, ids), None, None)
    monkeypatch.setattr(
        cli,
        "load_linear_arg_selection",
        lambda path, region: cli.LinearArgSelection(selection.linear_arg, None, region),
    )
    bed = tmp_path / "expression.bed"
    with bed.open("w") as out:
        print("#chr", "start", "end", "gene_id", *ids, sep="\t", file=out)
        for chrom, name in [("chr2", "other"), ("chr1", "first"), ("chr1", "second")]:
            print(chrom, 100, 101, name, *range(-4, 5), "NA", sep="\t", file=out)
    # Centered genetic kernels leave the constant direction to the fixed intercept.
    covariates = tmp_path / "covariates.tsv"
    covariates.write_text("IID\tintercept\n" + "".join(f"{iid}\t1\n" for iid in ids))
    dest = tmp_path / "results"
    args = [
        "scan",
        "test.h5",
        "--phenotype-bed",
        str(bed),
        "--covariates",
        str(covariates),
        "--output-dir",
        str(dest),
        "--chr",
        "1",
        "--chunk-size",
        "1",
        "--chunk-index",
        "1",
        "--window-bp",
        "25",
        "--allow-sample-subset",
        "--test",
        "interaction",
    ]
    assert cli.main(args) == 0
    assert list(dest.glob("*.json")) == [dest / "second.json"]
    result = json.loads((dest / "second.json").read_text())
    assert result["region"] == "chr1:75-125"
    assert result["n_individuals"] == 9
    assert result["n_monomorphic_excluded"] == 1
    assert result["method"] == "AI-REML"
    assert result["kernel_scaling"]["interaction_mode"] == "unordered_offdiag"
    assert result["tests"]["interaction"]["alternative_fit"]["success"]
    assert cli.main([*args, "--skip-existing"]) == 0
    assert pl.read_csv(dest / "summary.tsv", separator="\t")["status"].to_list() == ["skipped"]
    result["kernel_scaling"]["interaction_mode"] = "ordered_self"
    (dest / "second.json").write_text(json.dumps(result))
    assert cli.main([*args, "--skip-existing"]) == 1


@pytest.mark.parametrize("mismatch", [False, True])
def test_multi_block_window_preserves_cross_block_pairs_and_checks_ids(tmp_path, monkeypatch, mismatch):
    blocks = pl.DataFrame({"block_name": ["chr1:0-100", "chr1:100-200"]})
    h = np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    class Block(_DenseLinearArg):
        variants = pl.DataFrame({"CHROM": ["chr1"]})

        def filter_variants_by_bed(self, bed):
            assert bed["chrom"].to_list() == ["chr1"]

    class Reader:
        @staticmethod
        def read(path, *, block, load_metadata):
            index = blocks["block_name"].to_list().index(block)
            ids = ["b", "a"] if index and mismatch else ["a", "b"]
            return Block(h[:, index : index + 1], ids)

    monkeypatch.setattr(cli, "_import_linear_dag", lambda: (Reader, lambda path: blocks, None))
    if mismatch:
        with pytest.raises(ValueError, match="identical sample"):
            cli.load_linear_arg_selection(tmp_path / "bundle.h5", region="1:50-150")
        return
    selection = cli.load_linear_arg_selection(tmp_path / "bundle.h5", region="1:50-150")
    _, interaction = cli.build_regional_kernels(
        selection.linear_arg, interaction_mode="unordered_offdiag", normalization=False
    )
    np.testing.assert_allclose(interaction.to_dense(), [[1.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize("extra", [[], ["--no-standardize"]])
def test_fit_requires_two_polymorphic_variants_after_subsetting(tmp_path, monkeypatch, extra):
    h = np.array([[1, 0], [0, 0], [0, 0], [0, 0], [1, 1], [1, 0]], dtype=float)
    selection = cli.LinearArgSelection(_DenseLinearArg(h, ["a", "b", "c"]), None, None)
    monkeypatch.setattr(cli, "load_linear_arg_selection", lambda *args, **kwargs: selection)
    path = tmp_path / "y.tsv"
    path.write_text("IID\ty\na\t0.1\nb\t0.3\n")
    output = tmp_path / "fit.json"
    assert (
        cli.main(
            [
                "fit",
                "test.h5",
                "--phenotype",
                str(path),
                "--phenotype-column",
                "y",
                "--allow-sample-subset",
                "--output",
                str(output),
                *extra,
            ]
        )
        == 1
    )
    assert not output.exists()
    assert "at least two polymorphic variants" in Path(f"{output}.log").read_text()
