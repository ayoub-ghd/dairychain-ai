import numpy as np
import pytest

from data_generation.generator import SCENARIOS, generate_dataset, generate_exogenous, load_config
from modules.simulation import simulate

# Golden numbers of the AS-IS history (SIMULATED data, seed 42). If one of them changes, behaviour
# changed: that must be a deliberate decision, never a side effect of a refactor.
GOLDEN = {  # scenario: (orders, stockout days, unmet cartons)
    "normal": (48, 94, 4_440_517),
    "scheduled_surge": (47, 96, 4_552_618),
    "unexpected_surge": (47, 95, 4_547_225),
    "packaging_disruption": (43, 151, 7_414_130),
}


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_as_is_history_matches_the_golden_numbers(cfg, scenario):
    daily, orders = generate_dataset(cfg, scenario=scenario)
    assert (len(orders), int((daily["unmet_demand"] > 0).sum()),
            int(daily["unmet_demand"].sum())) == GOLDEN[scenario]


class NeverOrder:
    """A trivial policy used only to prove that the simulator accepts any policy."""
    def decide(self, t, state):
        return None


class AlwaysOrderOneMoq:
    def __init__(self, moq):
        self.moq = moq

    def decide(self, t, state):
        return self.moq, 0


def test_any_policy_runs_in_the_same_world(cfg):
    exo = generate_exogenous(cfg, "normal")
    never, o_never = simulate(exo, cfg, NeverOrder())
    often, o_often = simulate(exo, cfg, AlwaysOrderOneMoq(cfg["procurement"]["moq_cartons"]))
    assert len(o_never) == 0 and len(o_often) > 0
    # the world is identical: requirement does not depend on the policy
    np.testing.assert_array_equal(never["carton_requirement"], often["carton_requirement"])
    # without any order the stock runs out; ordering every week keeps more stock
    assert (never["unmet_demand"] > 0).sum() > (often["unmet_demand"] > 0).sum()
    assert never["stock_end_of_day"].iloc[-1] == 0


def test_requirement_does_not_depend_on_stock_or_policy(cfg):
    exo = generate_exogenous(cfg, "unexpected_surge")
    a, _ = simulate(exo, cfg, NeverOrder())
    b, _ = generate_dataset(cfg, scenario="unexpected_surge")
    np.testing.assert_array_equal(a["carton_requirement"], b["carton_requirement"])