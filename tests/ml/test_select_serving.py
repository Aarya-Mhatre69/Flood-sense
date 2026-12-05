"""The serving choice is a pure function of the recorded evidence."""
import pytest

from training.select_serving import decide


def _ev(gnn, mlp):
    base = {"head_rmse_m": 2.0, "flow_nse": 0.0, "flood_f1": 0.1, "flood_pr_auc": 0.3}
    m = lambda d: {"summary": {"all": {k: {"mean": v} for k, v in d.items()}}}  # noqa: E731
    return {"models": {"gnn": m(gnn), "node_mlp": m(mlp), "ridge": m(base)}}


def _steady(g, n):
    return {"levels_mm_hr": [0, 25, 50, 100], "models": {"gnn": {"flood_agreement": g}, "node_mlp": {"flood_agreement": n}}}


GOOD = {"head_rmse_m": 0.45, "flow_nse": 0.88, "flood_f1": 0.95, "flood_pr_auc": 0.99}
OK = {"head_rmse_m": 0.50, "flow_nse": 0.92, "flood_f1": 0.93, "flood_pr_auc": 0.98}


def test_more_wins_is_served():
    d = decide(_ev(GOOD, OK), _steady([1, 1, 1, 0], [1, 0, 1, 1]), {"gnn": True, "node_mlp": True})
    assert d["chosen"] == "gnn" and d["wins"] == {"gnn": 4, "node_mlp": 1}  # 100 mm/h is outside the 0-50 window


def test_failed_rain_gate_is_never_served():
    d = decide(_ev(GOOD, OK), _steady([1, 1, 1, 1], [1, 0, 1, 1]), {"gnn": False, "node_mlp": True})
    assert d["chosen"] == "node_mlp"


def test_tie_keeps_cheaper_model():
    d = decide(_ev(OK, OK), _steady([1, 1, 1, 1], [1, 1, 1, 1]), {"gnn": True, "node_mlp": True})
    assert d["chosen"] == "node_mlp"


def test_nothing_passes():
    with pytest.raises(SystemExit):
        decide(_ev(GOOD, OK), _steady([1, 1, 1, 1], [1, 1, 1, 1]), {})
