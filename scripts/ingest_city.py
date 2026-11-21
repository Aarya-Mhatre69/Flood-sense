"""
FloodSense - city ingestion CLI.

Builds a city graph from a SWMM .inp file or (explicitly) from OpenStreetMap,
writes data/graph/<city>.npz + <city>.json (no pickle), and optionally
registers a summary row in Supabase (needs SUPABASE_URL +
SUPABASE_SERVICE_ROLE_KEY; skipped with a message otherwise).

Usage
-----
  # real drainage network (coordinates in a projected CRS):
  python scripts/ingest_city.py --city-name demo --display-name "Demo" \
      --lat 19.076 --lon 72.877 --swmm-file net.inp --crs EPSG:32643

  # no CRS: network is laid out in a local planar frame near --lat/--lon
  # (flagged coords_are_local in the metadata)

  # OSM ROAD-network stand-in (topology only, NOT a drainage network):
  python scripts/ingest_city.py --city-name mumbai --display-name "Mumbai" \
      --lat 19.076 --lon 72.877 --osm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import GRAPH_DIR  # noqa: E402
from app.data.graph_builder import build_graph  # noqa: E402
from app.data.swmm_parser import load_swmm_file  # noqa: E402


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Register a city in FloodSense")
    p.add_argument("--city-name", required=True, help="Short slug, e.g. 'mumbai'")
    p.add_argument("--display-name", required=True)
    p.add_argument("--lat", type=float, required=True, help="centre latitude")
    p.add_argument("--lon", type=float, required=True, help="centre longitude")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--swmm-file", help="path to a SWMM .inp file")
    src.add_argument("--osm", action="store_true",
                     help="use OSM road network as a topology-only stand-in (explicit opt-in)")
    p.add_argument("--crs", default=None, help="CRS of SWMM [COORDINATES], e.g. EPSG:32643")
    p.add_argument("--radius-m", type=float, default=4000.0, help="OSM download radius")
    p.add_argument("--bidirectional", action="store_true", help="add reverse edges (SWMM; OSM is always on)")
    p.add_argument("--no-elevation", action="store_true", help="OSM: skip the DEM elevation lookup")
    p.add_argument("--no-db", action="store_true", help="do not register in Supabase")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    city = args.city_name.lower().strip()
    print(f"FloodSense - ingesting {args.display_name}")

    try:
        if args.swmm_file:
            network = load_swmm_file(args.swmm_file, crs=args.crs,
                                     center_lat=args.lat, center_lon=args.lon)
            print(f"  SWMM parsed: {len(network.nodes)} nodes, {len(network.edges)} conduits, "
                  f"units={network.flow_units}, coords_are_local={network.coords_are_local}")
            graph = build_graph(network, city_name=city, display_name=args.display_name,
                                center_lat=args.lat, center_lon=args.lon,
                                bidirectional=args.bidirectional)
        else:
            graph = build_graph(None, use_osm_fallback=True, city_name=city,
                                display_name=args.display_name, center_lat=args.lat,
                                center_lon=args.lon, radius_m=args.radius_m,
                                bidirectional=None,  # OSM roads default to bidirectional
                                fetch_elevation=not args.no_elevation)
    except Exception as exc:  # fail loudly: no silent fallback to a different source
        print(f"ERROR: ingest failed: {exc}", file=sys.stderr)
        return 1

    meta = graph["metadata"]
    print(f"  Graph: {meta['n_nodes']:,} nodes, {meta['n_edges']:,} edges, source={meta['data_source']}")
    print(f"  Flood-prone (hotspot) nodes: {int(graph['flood_prone'].sum())}")
    if meta.get("topology_only"):
        print("  WARNING: topology_only=True - not a real drainage network; "
              f"elevation_source={meta.get('elevation_source')}")
    print(f"  Saved: {GRAPH_DIR / (city + '.npz')} (+ .json)")

    if not args.no_db:
        from app.db.supabase_client import register_city
        ok = register_city(
            name=city, display_name=args.display_name, center_lat=args.lat, center_lon=args.lon,
            node_count=meta["n_nodes"], edge_count=meta["n_edges"], data_source=meta["data_source"],
            graph_storage_path=f"data/graph/{city}.npz",
        )
        print("  Registered in Supabase" if ok else "  Supabase registration skipped/failed (non-fatal)")

    print("\n  Next: generate SWMM ground truth + train; see docs/BACKEND_PLAN.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
