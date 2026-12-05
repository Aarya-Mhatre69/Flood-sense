"""FloodSense SWMM ground-truth tooling (network synthesis, storms, solver runner).

NOTE: the third-party packages swmm-toolkit / swmm-api / pyswmm live in the
`swmm` *namespace* package (swmm.toolkit, swmm.api). This local package has the
same name, so we extend __path__ to keep those importable alongside our modules.
"""
import pkgutil as _pkgutil

__path__ = _pkgutil.extend_path(__path__, __name__)  # type: ignore[name-defined]


def load_net(name: str, root=None):
    """Rebuild the exact network a dataset was generated on, from data/swmm/<name>/graph.json build_params."""
    import json
    from pathlib import Path
    root = Path(root) if root else Path(__file__).resolve().parent.parent
    meta = json.load(open(root / "data" / "swmm" / name / "graph.json"))
    bp = meta["build_params"]
    if bp.get("network") == "osm":
        from swmm.osm_network import build_osm_network
        net = build_osm_network(root.parent / "citytwin" / "out" / meta.get("city", name), root / "data" / "osm" / bp["osm_json"],
                                root.parent / "citytwin" / "cache" / meta.get("city", name) / "overture_buildings.parquet",
                                design_mm_hr=bp["design_mm_hr"], min_slope=0.0005)
    else:
        from swmm.network import build_network
        net = build_network(grid=bp["grid"], seed=bp["seed"], design_mm_hr=bp["design_mm_hr"])
    if len(net.node_ids) != meta["n_nodes"]:
        raise SystemExit(f"rebuilt network for {name} has {len(net.node_ids)} nodes, dataset has {meta['n_nodes']}")
    return net
