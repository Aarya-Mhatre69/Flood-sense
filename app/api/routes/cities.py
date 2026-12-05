"""
GET /api/v1/cities                  list registered cities
GET /api/v1/cities/{name}           info for one city
GET /api/v1/cities/{name}/graph     nodes + edges (for the 3D twin)
GET /api/v1/cities/{name}/history   recent prediction summaries (in-memory, ephemeral)
"""


from fastapi import APIRouter, Query, Request

from app.api import history
from app.api.city_meta import get_city_meta
from app.api.deps import get_bundle
from app.api.graph_store import GraphBundle
from app.api.inference import model_status
from app.api.schemas import CityInfo, GraphNode, GraphResponse, HistoryRow

router = APIRouter()


def _city_info(bundle: GraphBundle, model) -> CityInfo:
    meta = get_city_meta(bundle)
    rloc = meta.rainfall_location
    return CityInfo(
        coords_are_local=meta.coords_are_local, synthetic=meta.synthetic,
        live_rainfall_available=rloc is not None,
        rainfall_lat=None if rloc is None else rloc[0],
        rainfall_lon=None if rloc is None else rloc[1],
        name=bundle.city, display_name=bundle.display_name,
        center_lat=bundle.center_lat, center_lon=bundle.center_lon,
        node_count=bundle.n_nodes, edge_count=bundle.n_edges,
        data_source=bundle.data_source,
        model_loaded=model is not None, model_status=model_status(model),
    )


@router.get("/cities", response_model=list[CityInfo])
def list_cities(request: Request):
    model = getattr(request.app.state, "model", None)
    return [_city_info(b, model) for b in request.app.state.graphs.values()]


@router.get("/cities/{city_name}", response_model=CityInfo)
def get_city(city_name: str, request: Request):
    return _city_info(get_bundle(request, city_name.lower()),
                      getattr(request.app.state, "model", None))


@router.get("/cities/{city_name}/graph", response_model=GraphResponse)
def get_graph(city_name: str, request: Request):
    """Static topology for visualisation. Built once per city, then served from memory."""
    b = get_bundle(request, city_name.lower())
    cached = b.cache.get("graph_response")
    if cached is None:
        cached = GraphResponse(
            city=b.city, data_source=b.data_source,
            nodes=tuple(
                GraphNode.model_construct(id=i, lat=la, lon=lo, elevation_m=e, max_depth_m=m)
                for i, la, lo, e, m in zip(
                    b.node_ids.tolist(), b.lat.tolist(), b.lon.tolist(),
                    b.elevation_m.tolist(), b.max_depth_m.tolist())
            ),
            edges=tuple(map(tuple, b.edge_index.T.tolist())),
        )
        b.cache["graph_response"] = cached
    return cached


@router.get("/cities/{city_name}/history", response_model=list[HistoryRow])
def get_history(city_name: str, request: Request, limit: int = Query(100, ge=1, le=500)):
    """Summary rows of recent /predict calls. Process-local, lost on restart."""
    get_bundle(request, city_name.lower())
    return history.get(city_name.lower(), limit)
