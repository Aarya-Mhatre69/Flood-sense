import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

from app.models.gnn import load_model, node_flow_ls, save_checkpoint
from app.models.losses import LossWeights, flood_losses
from app.models.tensor_compat import to_tensor
from training.dataset import GraphBatcher, sanity
from training.train import TrainConfig, build_model, predict_gnn, train_gnn

ROOT = Path(__file__).resolve().parents[2]


def _model(net, **kw):
    torch.manual_seed(0)
    return build_model(net, {"hidden_dim": 16, "num_layers": 2, **kw})


def _batch(net, events=(0, 1)):
    return GraphBatcher(net).batch(np.array(events))


def test_sanity_and_batch_shapes(tiny_net):
    rep = sanity(tiny_net)
    assert rep["ok"], rep
    data, rain, tgt, ei, elev = _batch(tiny_net, (0, 1, 2))
    B, N, E, T = 3, tiny_net.N, tiny_net.E, tiny_net.T
    assert data.x.shape[0] == B * N and ei.shape == (2, B * E)
    assert rain.shape == (T, B * N, 1)
    assert tgt["flow"].shape == (T, B * E) and tgt["head"].shape == (T, B * N)
    assert int(ei.max()) < B * N


def test_forward_contract(tiny_net):
    m = _model(tiny_net).eval()
    data, rain, _, _, _ = _batch(tiny_net, (0,))
    out = m(data, rain)
    assert set(out) == {"hydraulic_head", "flood_depth", "flood_risk", "edge_flow"}
    N, E = tiny_net.N, tiny_net.E
    assert out["hydraulic_head"].shape == (N, 1) and out["flood_depth"].shape == (N, 1)
    assert out["flood_risk"].shape == (N, 1) and out["edge_flow"].shape == (E, 1)
    assert (out["flood_depth"] >= 0).all()
    assert ((out["flood_risk"] >= 0) & (out["flood_risk"] <= 1)).all()
    assert (out["hydraulic_head"] >= to_tensor(tiny_net.elev).unsqueeze(-1) - 1e-6).all()
    seq = m.run(data, rain)
    assert seq["hydraulic_head"].shape == (tiny_net.T, N, 1)
    assert seq["edge_flow"].shape == (tiny_net.T, E, 1)


def test_all_heads_receive_gradient(tiny_net):
    m = _model(tiny_net, dropout=0.0)
    m.train()
    data, rain, tgt, ei, elev = _batch(tiny_net, (0, 1, 2, 3))
    out = m.run(data, rain)
    loss, comps = flood_losses(out, tgt, ei, elev, 1.0, 0.5, 0.01, 3.0, LossWeights(balance=0.1))
    loss.backward()
    for name in ("depth_head", "fdepth_head", "risk_head", "flow_head", "gru", "node_enc",
                 "edge_enc", "fusion", "rain_enc"):
        gsum = sum(p.grad.abs().sum().item() for p in getattr(m, name).parameters()
                   if p.grad is not None)
        assert gsum > 0, f"no gradient reached {name}"
    assert m.blocks[0].conv.lin_l.weight.grad.abs().sum() > 0  # GATv2 layer
    assert m.dir_emb.grad.abs().sum() > 0
    assert all(np.isfinite(v) for v in comps.values())


def test_state_carried_through_time(tiny_net):
    """Perturbing early rain must change late outputs (state carried, not detached)."""
    m = _model(tiny_net, dropout=0.0).eval()
    data, rain, _, _, _ = _batch(tiny_net, (0,))
    r2 = rain.clone()
    r2[0] += 50.0
    assert not torch.allclose(m(data, rain)["hydraulic_head"], m(data, r2)["hydraulic_head"])


def test_bidirectional_backwater(tiny_net):
    """Upstream output depends on a downstream node's features only with reverse edges."""
    data, rain, _, _, _ = _batch(tiny_net, (0,))
    d2 = data.clone()
    d2.x = data.x.clone()
    d2.x[3, 2] += 400.0   # node 3 is 3 hops downstream of node 0
    res = {}
    for bi in (True, False):
        m = _model(tiny_net, dropout=0.0, num_layers=3, bidirectional=bi).eval()
        res[bi] = (m(data, rain)["flood_risk"][0] - m(d2, rain)["flood_risk"][0]).abs().item()
    assert res[True] > 0
    assert res[False] == 0.0


def test_no_message_passing_ablation_is_nodewise(tiny_net):
    data, rain, _, _, _ = _batch(tiny_net, (0,))
    m = _model(tiny_net, dropout=0.0, message_passing=False).eval()
    d2 = data.clone()
    d2.x = data.x.clone()
    d2.x[3, 2] += 400.0
    assert torch.equal(m(data, rain)["flood_risk"][0], m(d2, rain)["flood_risk"][0])


def test_node_flow_ls(tiny_net):
    ei = to_tensor(tiny_net.edge_index)
    q = torch.ones(tiny_net.E, 1)
    out = node_flow_ls(q, ei, tiny_net.N)
    assert out.shape == (tiny_net.N, 1)
    assert out[1].item() == 2000.0 and out[5].item() == 0.0 and out[3].item() == 1000.0
    assert node_flow_ls(q.expand(4, -1, -1), ei, tiny_net.N).shape == (4, tiny_net.N, 1)


def test_train_smoke_and_checkpoint_roundtrip(tiny_net, tmp_path):
    tc = TrainConfig(epochs=2, batch_events=4, model={"hidden_dim": 16, "num_layers": 2})
    r1 = train_gnn(tiny_net, tc, seed=3, log_csv=str(tmp_path / "log.csv"), verbose=False)
    r2 = train_gnn(tiny_net, tc, seed=3, verbose=False)
    assert np.isfinite(r1.best_val_loss) and r1.best_val_loss == r2.best_val_loss  # deterministic
    lines = (tmp_path / "log.csv").read_text().strip().splitlines()
    assert lines[0].startswith("epoch") and len(lines) == 1 + len(r1.history)
    ck = tmp_path / "m.pt"
    save_checkpoint(r1.model, str(ck), {"x": 1.0}, "abc")
    m = load_model(str(ck))
    te = tiny_net.idx(2)
    a, b = predict_gnn(r1.model, tiny_net, te), predict_gnn(m, tiny_net, te)
    for k in a:
        assert np.array_equal(a[k], b[k])
    raw = torch.load(str(ck), weights_only=True)
    # documented checkpoint contract (app/models/gnn.py: save_checkpoint)
    assert set(raw) == {"arch", "state_dict", "config", "rain_scale", "metrics", "data_hash",
                        "serving", "extra"}
    assert raw["arch"] == "gnn" and raw["serving"]["dt_minutes"] == 20 and raw["serving"]["seq_len"] == 24
    assert m.serving["dt_minutes"] == 20 and m.arch == "gnn"


def test_no_pyg_raises():
    code = ("import sys\n"
            "for k in ('torch_geometric','torch_geometric.nn','torch_geometric.data'):\n"
            "    sys.modules[k] = None\n"
            "try:\n    import app.models.gnn\nexcept ImportError as e:\n    print('IMPORTERROR', e)\n")
    p = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    assert "IMPORTERROR" in p.stdout, p.stdout + p.stderr


def test_two_process_determinism(tiny_net, tmp_path):
    m = _model(tiny_net)
    ck = tmp_path / "det.pt"
    save_checkpoint(m, str(ck), {}, "h")
    script = textwrap.dedent(f"""
        import hashlib, torch
        from app.models.gnn import load_model
        from torch_geometric.data import Data
        m = load_model(r"{ck}")
        N, E = {tiny_net.N}, {tiny_net.E}
        x = torch.tensor({tiny_net.x.tolist()}); ei = torch.tensor({tiny_net.edge_index.tolist()})
        ea = torch.tensor({tiny_net.edge_attr.tolist()})
        rain = torch.linspace(0, 80, 5).view(5, 1, 1).expand(5, N, 1).contiguous()
        with torch.no_grad():
            o = m(Data(x=x, edge_index=ei, edge_attr=ea), rain)
        h = hashlib.sha256()
        for k in sorted(o): h.update(repr(o[k].tolist()).encode())
        print('HASH', h.hexdigest())
    """)
    outs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-W", "ignore", "-c", script], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        line = [ln for ln in p.stdout.splitlines() if ln.startswith("HASH")]
        assert line, p.stdout + p.stderr
        outs.append(line[0])
    assert outs[0] == outs[1]


def test_served_node_mlp_matches_training_baseline(tiny_net, tmp_path):
    """The servable node MLP reproduces MLPBaseline.predict (what evaluate.py scores) and
    survives a checkpoint round trip with arch dispatch + the static cache."""
    from app.models.gnn import save_checkpoint as save_ck
    from training.baselines import MLPBaseline
    from training.export_serving import build_served, parity

    mlp = MLPBaseline(2000, steps=250, t_batch=8).fit(tiny_net, seed=0, verbose=False)
    served = build_served(tiny_net, mlp)
    ev = tiny_net.idx(2)
    assert parity(tiny_net, mlp, served, ev) < 1e-4

    ck = tmp_path / "mlp.pt"
    save_ck(served, str(ck), {"beats_baselines": True}, "h")
    m = load_model(str(ck))
    assert m.arch == "node_mlp" and m.metrics["beats_baselines"] is True
    data, rain, _, _, _ = GraphBatcher(tiny_net).batch(ev)
    a = served.run(data, rain)
    with torch.inference_mode():
        st = m.precompute_static(data)
        b = m(data, rain, static=st)
    assert torch.allclose(a["flood_risk"][-1], b["flood_risk"], atol=1e-6)
    assert torch.allclose(a["hydraulic_head"][-1], b["hydraulic_head"], atol=1e-5)
    # head never below the invert, even for zero rain
    z = m(data, torch.zeros_like(rain))
    assert (z["hydraulic_head"] >= data.x[:, :1] - 1e-6).all()
