"""Context requests: what the calling LLM should look up, and how.

geovision never fetches anything. This module writes ready-to-run queries
(Overpass QL, SPARQL, REST URLs, STAC bodies, DuckDB SQL) and says why each
one helps, so the LLM can run whichever its environment allows: a web or
fetch tool, another MCP server (OSM, GIS, news), or a local database.
"""

from __future__ import annotations

import urllib.parse
from datetime import datetime, timedelta

from .tiles import tiles_for
from .util import load_data

THEMES = (
    "overview",
    "landuse",
    "buildings",
    "infrastructure",
    "transport",
    "energy",
    "industry",
    "water",
    "agriculture",
    "maritime",
    "aviation",
    "military",
    "amenities",
    "heritage",
    "news",
    "events",
    "imagery",
    "elevation",
    "landcover",
    "cadastre",
    "fires",
    "disasters",
)


def _overpass(lat: float, lon: float, r: int, filters: list[str]) -> str:
    body = "\n".join(f"  nwr{f}(around:{r},{lat:.6f},{lon:.6f});" for f in filters)
    return f"[out:json][timeout:60];\n(\n{body}\n);\nout tags center qt 400;"


_OVERPASS_SETS = {
    "overview": ['["place"]', '["landuse"]', '["natural"]', '["amenity"]["name"]', '["tourism"]', '["historic"]'],
    "landuse": ['["landuse"]', '["natural"]', '["leisure"]'],
    "buildings": [
        '["building"]["name"]',
        '["building"~"industrial|warehouse|commercial|hangar|religious|hospital|school|university|government|military"]',
    ],
    "infrastructure": ['["power"]', '["man_made"]', '["telecom"]', '["pipeline"]', '["bridge"="yes"]["name"]'],
    "transport": [
        '["highway"~"motorway|trunk|primary|secondary"]',
        '["railway"]',
        '["public_transport"="station"]',
        '["amenity"="fuel"]',
    ],
    "energy": [
        '["power"~"plant|generator|substation"]',
        '["generator:source"]',
        '["man_made"="storage_tank"]',
        '["industrial"~"refinery|oil|gas"]',
    ],
    "industry": [
        '["landuse"="industrial"]',
        '["industrial"]',
        '["man_made"~"works|chimney|silo|storage_tank|kiln"]',
        '["landuse"="quarry"]',
    ],
    "water": [
        '["waterway"]',
        '["natural"="water"]',
        '["man_made"~"water_works|wastewater_plant|reservoir_covered|water_tower"]',
        '["waterway"="dam"]',
    ],
    "agriculture": ['["landuse"~"farmland|orchard|vineyard|greenhouse_horticulture|meadow|aquaculture|farmyard"]', '["crop"]'],
    "maritime": [
        '["harbour"]',
        '["landuse"="port"]',
        '["man_made"~"pier|breakwater|lighthouse"]',
        '["seamark:type"]',
        '["industrial"="port"]',
    ],
    "aviation": ['["aeroway"]'],
    "military": ['["landuse"="military"]', '["military"]'],
    "amenities": ['["amenity"]["name"]', '["shop"]["name"]', '["office"]["name"]'],
    "heritage": ['["historic"]', '["heritage"]', '["tourism"~"attraction|museum|viewpoint"]', '["wikidata"]'],
}

_COUNTRY_SOURCES = {
    "FR": [
        ("cadastre", "IGN API Carto, cadastral parcel at the point", "https://apicarto.ign.fr/api/cadastre/parcelle?geom={geom}"),
        (
            "cadastre",
            "Geoportail de l'urbanisme: zoning (PLU) at the point",
            "https://apicarto.ign.fr/api/gpu/zone-urba?geom={geom}",
        ),
        (
            "buildings",
            "BD TOPO buildings (WFS Geoplateforme), with use and height",
            "https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=BDTOPO_V3:batiment&OUTPUTFORMAT=application/json&BBOX={s},{w},{n},{e},urn:ogc:def:crs:EPSG::4326&COUNT=500",
        ),
        (
            "landcover",
            "Registre parcellaire graphique (declared crops), WFS",
            "https://data.geopf.fr/wfs/ows?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature&TYPENAMES=RPG.LATEST:parcelles_graphiques&OUTPUTFORMAT=application/json&BBOX={s},{w},{n},{e},urn:ogc:def:crs:EPSG::4326&COUNT=500",
        ),
        (
            "elevation",
            "LiDAR HD tiles over the point (IGN)",
            "https://diffusion-lidarhd.ign.fr/ (tile grid; local r.in.lidarhd addon)",
        ),
    ],
    "US": [
        (
            "overview",
            "US Census reverse geocoder: state, county, tract, place",
            "https://geocoding.geo.census.gov/geocoder/geographies/coordinates?x={lon}&y={lat}&benchmark=Public_AR_Current&vintage=Current_Current&format=json",
        ),
        (
            "elevation",
            "USGS 3DEP elevation point query",
            "https://epqs.nationalmap.gov/v1/json?x={lon}&y={lat}&units=Meters&wkid=4326",
        ),
    ],
    "GB": [("overview", "postcodes.io reverse lookup (admin areas)", "https://api.postcodes.io/postcodes?lon={lon}&lat={lat}")],
}


def plan(
    lat: float,
    lon: float,
    radius_m: int = 1000,
    when: str | None = None,
    themes: list[str] | None = None,
    country_iso2: str | None = None,
    place_name: str | None = None,
    modality: str | None = None,
) -> dict:
    """Build the list of context requests for a location (and optional date)."""
    themes = [t for t in (themes or ["overview"]) if t in THEMES] or ["overview"]
    radius_m = int(max(50, min(radius_m, 50000)))
    d_lat = radius_m / 111320
    import math

    d_lon = radius_m / (111320 * max(math.cos(math.radians(lat)), 0.01))
    s, n, w, e = lat - d_lat, lat + d_lat, lon - d_lon, lon + d_lon
    reqs: list[dict] = []

    def add(theme, source, why, kind, query, online=True, note=None):
        reqs.append(
            {
                k: v
                for k, v in dict(theme=theme, source=source, why=why, kind=kind, query=query, online=online, note=note).items()
                if v is not None
            }
        )

    add(
        "overview",
        "Nominatim reverse geocoding (OSM)",
        "Street-level address and the named feature under the point.",
        "GET",
        f"https://nominatim.openstreetmap.org/reverse?lat={lat:.6f}&lon={lon:.6f}&format=jsonv2&zoom=18&extratags=1&namedetails=1",
        note="Usage policy: max 1 request/s with a descriptive User-Agent.",
    )
    for t in themes:
        if t in _OVERPASS_SETS:
            add(
                t,
                "OpenStreetMap via Overpass API",
                f"OSM features ({t}) within {radius_m} m: names and functions of what is visible.",
                "POST https://overpass-api.de/api/interpreter (body: data=<query>)",
                _overpass(lat, lon, radius_m, _OVERPASS_SETS[t]),
            )
    if "overview" in themes or "heritage" in themes:
        sparql = (
            "SELECT ?item ?itemLabel ?typeLabel ?dist WHERE {\n"
            f'  SERVICE wikibase:around {{ ?item wdt:P625 ?loc . bd:serviceParam wikibase:center "Point({lon:.6f} {lat:.6f})"^^geo:wktLiteral .\n'
            f'    bd:serviceParam wikibase:radius "{max(radius_m / 1000, 0.5):.1f}" . bd:serviceParam wikibase:distance ?dist . }}\n'
            "  OPTIONAL { ?item wdt:P31 ?type . }\n"
            '  SERVICE wikibase:label { bd:serviceParam wikibase:language "en,fr,de,es,ar,zh,ru" . }\n'
            "} ORDER BY ?dist LIMIT 60"
        )
        add(
            "overview",
            "Wikidata Query Service",
            "Notable entities nearby with their type (instance of), for naming landmarks and facilities.",
            "GET https://query.wikidata.org/sparql?format=json&query=<urlencoded>",
            sparql,
        )
        add(
            "overview",
            "Wikipedia GeoSearch",
            "Articles about places near the point (history, function, events).",
            "GET",
            f"https://en.wikipedia.org/w/api.php?action=query&list=geosearch&gscoord={lat:.6f}%7C{lon:.6f}&gsradius={min(radius_m, 10000)}&gslimit=50&format=json",
            note="Swap 'en' for the local-language Wikipedia for denser coverage.",
        )
        add(
            "overview",
            "Wikimapia",
            "User-drawn named places, often industrial sites and compounds absent from OSM.",
            "GET",
            f"http://api.wikimapia.org/?function=place.getnearest&lat={lat:.6f}&lon={lon:.6f}&format=json&count=50&key=<KEY>",
            note="Needs a Wikimapia API key; crowd-sourced, verify against other sources.",
        )
        from .geonames import index_path

        if not index_path().exists():
            add(
                "overview",
                "GeoNames findNearby",
                "Gazetteer names (hills, wadis, localities) that OSM may not tag.",
                "GET",
                f"http://api.geonames.org/findNearbyJSON?lat={lat:.6f}&lng={lon:.6f}&radius={min(radius_m / 1000, 300):.1f}&maxRows=50&username=<USER>",
                note="Free account username required. Better: download allCountries.zip once into ~/GISDATA/GeoNames and run `geovision geonames`; name_place then answers offline.",
            )
    if "overview" in themes:
        add(
            "overview",
            "Overture Maps (places, buildings, divisions) with DuckDB",
            "Commercial-grade POI and building footprints with categories and confidence.",
            "SQL (duckdb, httpfs + spatial)",
            "INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; SET s3_region='us-west-2';\n"
            "SELECT names.primary AS name, categories.primary AS category, confidence, ST_AsText(geometry) AS wkt\n"
            "FROM read_parquet('s3://overturemaps-us-west-2/release/<RELEASE>/theme=places/type=place/*', hive_partitioning=1)\n"
            f"WHERE bbox.xmin BETWEEN {w:.5f} AND {e:.5f} AND bbox.ymin BETWEEN {s:.5f} AND {n:.5f};",
            note="Replace <RELEASE> with the latest from docs.overturemaps.org/release.",
        )
    tl = tiles_for(lat, lon)
    if "landcover" in themes or "overview" in themes:
        add(
            "landcover",
            "ESA WorldCover 10 m (2021)",
            "Independent land-cover class at the point and its surroundings.",
            "DOWNLOAD once into ~/RSDATA/ESA_WorldCover/, then read locally",
            tl["esa_worldcover_url"],
            note="Classes: 10 tree, 20 shrub, 30 grass, 40 crop, 50 built-up, 60 bare, 70 snow/ice, 80 water, 90 wetland, 95 mangrove, 100 moss/lichen.",
        )
    if "elevation" in themes:
        add(
            "elevation",
            "Copernicus DEM GLO-30",
            "Terrain height, slope and viewshed checks (horizon profile matching for photos).",
            "DOWNLOAD once into ~/RSDATA/CopernicusDEM/, then read locally",
            tl["copernicus_dem_glo30_url"],
        )
    if "imagery" in themes or modality in ("ground_photo", "aerial_photo", "thermal_radiometric"):
        dt = None
        if when:
            try:
                dt = datetime.fromisoformat(when.replace("Z", "+00:00"))
            except ValueError:
                dt = None
        rng = (
            f"{(dt - timedelta(days=15)).date()}T00:00:00Z/{(dt + timedelta(days=15)).date()}T23:59:59Z"
            if dt
            else "<start>/<end>"
        )
        add(
            "imagery",
            "Earth Search STAC (Sentinel-2 L2A, Landsat C2 L2, Sentinel-1 GRD)",
            f"Satellite scenes near the date for change checks; Sentinel-2 tile {tl['mgrs_sentinel2_tile']}.",
            "POST https://earth-search.aws.element84.com/v1/search",
            '{"collections":["sentinel-2-l2a"],"intersects":{"type":"Point","coordinates":[%.6f,%.6f]},"datetime":"%s","query":{"eo:cloud_cover":{"lt":30}},"limit":10}'
            % (lon, lat, rng),
        )
    if "news" in themes or "events" in themes:
        name = place_name or "<place name>"
        q = urllib.parse.quote(f'"{name}"')
        span = ""
        if when:
            try:
                dt = datetime.fromisoformat(when.replace("Z", "+00:00"))
                span = (
                    f"&startdatetime={(dt - timedelta(days=7)):%Y%m%d%H%M%S}&enddatetime={(dt + timedelta(days=7)):%Y%m%d%H%M%S}"
                )
            except ValueError:
                pass
        add(
            "news",
            "GDELT DOC 2.0 API",
            "News articles mentioning the place around the date (events, incidents, construction).",
            "GET",
            f"https://api.gdeltproject.org/api/v2/doc/doc?query={q}&mode=artlist&format=json&maxrecords=75{span}",
            note="Also search the local-language name; GDELT covers 65 languages machine-translated.",
        )
        add(
            "events",
            "ReliefWeb API",
            "Disasters and humanitarian reports for the country/place.",
            "GET",
            f"https://api.reliefweb.int/v1/reports?appname=<APP>&query[value]={urllib.parse.quote(name)}&limit=20&sort[]=date:desc",
        )
    if "fires" in themes or modality in ("thermal_radiometric",):
        add(
            "fires",
            "NASA FIRMS active fires (VIIRS/MODIS)",
            "Satellite thermal anomalies near the point (fires, flares, industrial heat).",
            "GET",
            f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/<MAP_KEY>/VIIRS_SNPP_NRT/{w:.4f},{s:.4f},{e:.4f},{n:.4f}/5/{(when or '<YYYY-MM-DD>')[:10]}",
            note="Free MAP_KEY; window is 1-10 days from the date.",
        )
    if "disasters" in themes:
        add(
            "disasters",
            "Copernicus EMS Rapid Mapping",
            "Activation maps (floods, earthquakes, fires) covering the area.",
            "GET",
            "https://emergency.copernicus.eu/mapping/list-of-activations-rapid (filter by country and date)",
        )
    if "maritime" in themes:
        add(
            "maritime",
            "Global Fishing Watch / AIS",
            "Vessel identity and tracks near the date for ships seen in imagery or SAR.",
            "GET",
            "https://gateway.api.globalfishingwatch.org/v3/ (token required; AIS gaps are informative too)",
        )
    if "energy" in themes or "industry" in themes:
        add(
            "energy",
            "Global Energy Monitor trackers / WRI Global Power Plant Database",
            "Operator, capacity and status of power plants, mines, pipelines, steel and cement plants.",
            "dataset",
            "https://globalenergymonitor.org/projects/ ; https://datasets.wri.org/dataset/globalpowerplantdatabase",
            online=False,
            note="Download once into ~/GISDATA for offline joins.",
        )
        add(
            "energy",
            "Open Infrastructure Map",
            "Rendered OSM power, telecoms, oil and gas: quick visual check.",
            "GET",
            f"https://openinframap.org/#15/{lat:.5f}/{lon:.5f}",
        )
    for theme, label, url in _COUNTRY_SOURCES.get((country_iso2 or "").upper(), []):
        if theme in themes or theme == "overview" or "cadastre" in themes:
            geom = urllib.parse.quote(f'{{"type":"Point","coordinates":[{lon:.6f},{lat:.6f}]}}')
            add(
                theme,
                label,
                "National authoritative data for this country.",
                "GET",
                url.format(lat=f"{lat:.6f}", lon=f"{lon:.6f}", geom=geom, s=f"{s:.6f}", n=f"{n:.6f}", w=f"{w:.6f}", e=f"{e:.6f}"),
            )
    return {
        "point": [lat, lon],
        "radius_m": radius_m,
        "bbox_wgs84": [round(w, 6), round(s, 6), round(e, 6), round(n, 6)],
        "tiles": tl,
        "requests": reqs,
        "instructions": (
            "geovision did not run these. Check local_data_near first. Datasets and tiles (DOWNLOAD entries, "
            "rasters, dumps) are downloaded once into the default folders (~/RSDATA imagery, ~/GISDATA layers, "
            "~/DBDATA databases) and read locally, never streamed on the fly; ask the user before large downloads. "
            "Small API answers (Overpass, SPARQL, news) can be fetched directly. Respect each service's usage "
            "policy and cite what you used."
        ),
    }


def function_guide(name: str | None = None) -> dict:
    kb = load_data("osm_functions.json")["functions"]
    if name:
        hits = {k: v for k, v in kb.items() if name.lower() in k}
        return hits or {"error": f"No function matches '{name}'. Known: {', '.join(kb)}"}
    return kb
