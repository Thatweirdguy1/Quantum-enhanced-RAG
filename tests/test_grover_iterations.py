from qrag.grover import optimal_iterations, validate_against_aer


def test_dense_marked_set_preserves_uniform_state():
    assert optimal_iterations(4, 3) == 0
    result = validate_against_aer(2, (0, 1, 2))
    assert result["agrees"]
    assert abs(result["success_prob_aer"] - 0.75) < 1e-9
