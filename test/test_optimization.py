import pytest

from zx200_autonomy.optimization import Estimate, maximize_throughput


def test_throughput_uses_whole_cycle_and_excludes_infeasible_options():
    choices = {'slow': Estimate(.5, 100), 'fast': Estimate(.48, 60), 'blocked': None}
    assert maximize_throughput(choices, choices.get) == ('fast', choices['fast'])
    assert maximize_throughput(['blocked'], choices.get) is None


def test_ties_and_invalid_estimates():
    scores = [Estimate(1, 20), Estimate(2, 40), Estimate(2, 40)]
    assert maximize_throughput(range(3), scores.__getitem__)[0] == 1
    with pytest.raises(ValueError):
        maximize_throughput([1], lambda _: Estimate(1, 0))
