"""Cross-check nested AI-REML fits and simulation against simple group models."""

import json

import numpy as np
import pytest

from intergalactic import gaussian_log_likelihood, restricted_likelihood_ratio_test, VarianceComponents


def _groups():
    # Each group has its own mean. Its sample variance is 9, 4 or 1.
    x = np.repeat(np.eye(3), 3, axis=0)
    y = np.array([7, 10, 13, -4, -2, 0, 3, 4, 5])
    return y, np.diag(x[:, 0]), np.diag(x[:, 1]), x


def test_interaction_test_matches_pooled_null_and_unrestricted_likelihood():
    y, a, h, x = _groups()
    result = restricted_likelihood_ratio_test(y, a, h, covariates=x, method="asymptotic")
    assert result["success"]
    null = gaussian_log_likelihood(y, a, h, VarianceComponents(6.5, 0, 2.5), covariates=x)
    full = gaussian_log_likelihood(y, a, h, VarianceComponents(8, 3, 1), covariates=x)
    np.testing.assert_allclose(result["null_fit"]["log_likelihood"], null.log_likelihood)
    np.testing.assert_allclose(result["alternative_fit"]["log_likelihood"], full.log_likelihood)
    np.testing.assert_allclose(result["statistic"], 2 * (full.log_likelihood - null.log_likelihood))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("target", ["joint", "interaction"])
def test_bootstrap_repeats_with_fixed_seed_and_reports_all_replicates(target):
    y, a, h, x = _groups()

    def run():
        return restricted_likelihood_ratio_test(y, a, h, covariates=x, target=target, num_bootstrap=4, seed=0)

    result = run()
    assert result["success"]
    assert result["bootstrap_completed"] == 4
    assert result["p_value"] == (result["bootstrap_exceedances"] + 1) / 5
    assert result == run()


def test_nonidentifiable_components_have_no_p_value():
    y, a, _, x = _groups()
    result = restricted_likelihood_ratio_test(y, a, a, covariates=x)
    assert not result["success"]
    assert result["p_value"] is None
    assert "identifiable" in result["reason"]
