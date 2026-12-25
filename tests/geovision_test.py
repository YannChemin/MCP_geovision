"""Tests on synthetic files: no network, no external data required (place tests skip without Natural Earth)."""

from __future__ import annotations

import struct
from datetime import datetime, timezone

import numpy as np
import pytest
from osgeo import gdal, osr

from geovision import analysis, sun, tiles
from geovision.lidar import analyse as lidar_analyse
from geovision.meta import read_metadata
from geovision.photo import script_hints
from geovision.render import render
from geovision.report import analyse, to_markdown
from geovision.sniff import sniff
from geovision.util import natural_earth_dir


def _geotiff(path, arr, wl=None, epsg=32631, origin=(500000, 4830000), px=10.0, dtype=gdal.GDT_Float32):
    nb, h, w = arr.shape
    ds = gdal.GetDriverByName("GTiff").Create(str(path), w, h, nb, dtype)
    ds.SetGeoTransform((origin[0], px, 0, origin[1], 0, -px))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    ds.SetProjection(srs.ExportToWkt())
    for i in range(nb):
        b = ds.GetRasterBand(i + 1)
        b.WriteArray(arr[i])
        if wl:
            b.SetMetadataItem("wavelength", str(wl[i]))
            b.SetMetadataItem("wavelength_units", "nanometers")
    ds = None
    return path


def test_sun_against_reference():
    sp = sun.sun_position(48.8566, 2.3522, datetime(2024, 6, 21, 12, tzinfo=timezone.utc))
    assert abs(sp["elevation_deg"] - 64.54) < 0.1
    assert abs(sp["azimuth_deg"] - 184.0) < 0.3


def test_shadow_match_recovers_time():
    t = datetime(2025, 9, 1, 9, 30, tzinfo=timezone.utc)
    sp = sun.sun_position(43.6, 1.44, t)
    best = sun.match_shadow(43.6, 1.44, t, sp["shadow_azimuth_deg"], sp["shadow_ratio"])
    assert best[0]["utc"].endswith("09:30")


@pytest.mark.parametrize(
    "lat,lon,tile",
    [(43.6045, 1.444, "31TCJ"), (48.8566, 2.3522, "31UDQ"), (-33.8688, 151.2093, "56HLH"), (40.7128, -74.006, "18TWL")],
)
def test_mgrs(lat, lon, tile):
    assert tiles.mgrs_tile(lat, lon) == tile


def test_multispectral_indices_and_type(tmp_path):
    rng = np.random.default_rng(0)
    h = w = 64
    veg = np.stack(
        [
            np.full((h, w), 0.04),
            np.full((h, w), 0.08),
            np.full((h, w), 0.05),
            np.full((h, w), 0.45),
            np.full((h, w), 0.2),
            np.full((h, w), 0.1),
        ]
    ).astype(np.float32)
    veg[:, :, :20] = np.array([0.05, 0.04, 0.03, 0.02, 0.01, 0.01])[:, None, None]  # Water on the left.
    veg += rng.normal(0, 0.002, veg.shape).astype(np.float32)
    p = _geotiff(tmp_path / "ms.tif", veg, wl=[490, 560, 665, 842, 1610, 2190])
    s = sniff(p, {})
    assert s["modality"] == "multispectral"
    rep = analyse(str(p), place=False)
    fr = rep["spectral"]["fractions"]
    assert 0.25 < fr["water (MNDWI>0.2)"] < 0.4
    assert fr["dense_vegetation (NDVI>0.6)"] > 0.5
    png, cap = render(p, "multispectral", "cir")
    assert png[:4] == b"\x89PNG" and "infrared" in cap


def test_hyperspectral_detects_clay_feature(tmp_path):
    wl = np.arange(400, 2500, 10.0)
    base = 0.3 + 0.0001 * (wl - 400)
    spec = base * (1 - 0.25 * np.exp(-0.5 * ((wl - 2205) / 12) ** 2))
    cube = np.repeat(spec[:, None, None], 16, axis=1).repeat(16, axis=2).astype(np.float32)
    p = _geotiff(tmp_path / "hs.tif", cube, wl=list(wl))
    assert sniff(p, {})["modality"] == "hyperspectral"
    feats = analysis.spectrum_features(cube, list(wl))["diagnostic_features"]
    assert any(abs(f["nm"] - 2205) <= 40 for f in feats[:2])


def test_dem_and_thermal_detection(tmp_path):
    y, x = np.mgrid[0:200, 0:200]
    dem = (300 + 2 * x + 50 * np.sin(y / 30)).astype(np.float32)[None]
    p = _geotiff(tmp_path / "terrain.tif", dem)
    assert sniff(p, {})["modality"] == "dem"
    rep = analyse(str(p), place=False)
    assert rep["dem"]["relief_m"] > 300
    t = (290 + np.random.default_rng(1).normal(0, 2, (1, 100, 100))).astype(np.float32)
    t[0, 50, 50] = 400
    p2 = _geotiff(tmp_path / "lst.tif", t)
    assert sniff(p2, {})["modality"] == "thermal_radiometric"
    st = analysis.thermal_stats(t[0])
    assert st["assumed_unit"] == "K" and st["max_c"] > 100


def test_jpeg_exif_gps_and_footprint(tmp_path):
    piexif = pytest.importorskip("piexif")
    from PIL import Image

    img = Image.fromarray((np.random.default_rng(2).random((300, 400, 3)) * 255).astype(np.uint8))
    deg = lambda v: ((int(v), 1), (int((v % 1) * 60), 1), (int(((v * 60) % 1) * 60 * 100), 100))  # noqa: E731
    exif = {
        "0th": {piexif.ImageIFD.Make: b"DJI", piexif.ImageIFD.Model: b"FC6310"},
        "Exif": {
            piexif.ExifIFD.DateTimeOriginal: b"2025:07:14 10:30:00",
            piexif.ExifIFD.OffsetTimeOriginal: b"+02:00",
            piexif.ExifIFD.FocalLength: (88, 10),
            piexif.ExifIFD.FocalLengthIn35mmFilm: 24,
            piexif.ExifIFD.PixelXDimension: 400,
            piexif.ExifIFD.PixelYDimension: 300,
        },
        "GPS": {
            piexif.GPSIFD.GPSLatitudeRef: b"N",
            piexif.GPSIFD.GPSLatitude: deg(47.66),
            piexif.GPSIFD.GPSLongitudeRef: b"W",
            piexif.GPSIFD.GPSLongitude: deg(2.76),
        },
    }
    p = tmp_path / "DJI_0001.JPG"
    img.save(p, exif=piexif.dump(exif))
    # Append a DJI-style XMP packet with drone attitude.
    xmp = (
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF><rdf:Description drone-dji:RelativeAltitude="+100.0" '
        b'drone-dji:GimbalPitchDegree="-90.0" drone-dji:GimbalYawDegree="45.0"/></rdf:RDF></x:xmpmeta>'
    )
    p.write_bytes(p.read_bytes() + xmp)
    m = read_metadata(p)
    assert abs(m["lat"] - 47.66) < 1e-3 and abs(m["lon"] + 2.76) < 1e-3
    assert m["capture_utc"].startswith("2025-07-14T08:30")
    fp = m["footprint"]
    assert abs(fp["gsd_m"] - 0.375) < 0.005  # 13.2 mm sensor, 8.8 mm lens, 100 m, 400 px.
    s = sniff(p, m)
    assert s["platform"] == "drone" and s["modality"] == "aerial_photo" and s["view"] == "nadir"


def _write_las(path, xyz, cls, scale=0.01):
    n = len(xyz)
    off = xyz.min(axis=0)
    hdr = bytearray(227)
    hdr[0:4] = b"LASF"
    hdr[24], hdr[25] = 1, 2
    struct.pack_into("<H", hdr, 94, 227)
    struct.pack_into("<I", hdr, 96, 227)
    struct.pack_into("<I", hdr, 100, 0)
    hdr[104] = 0
    struct.pack_into("<H", hdr, 105, 20)
    struct.pack_into("<I", hdr, 107, n)
    struct.pack_into("<3d", hdr, 131, scale, scale, scale)
    struct.pack_into("<3d", hdr, 155, *off)
    mx, mn = xyz.max(axis=0), xyz.min(axis=0)
    struct.pack_into("<6d", hdr, 179, mx[0], mn[0], mx[1], mn[1], mx[2], mn[2])
    rec = np.zeros(
        n,
        dtype=[
            ("x", "<i4"),
            ("y", "<i4"),
            ("z", "<i4"),
            ("i", "<u2"),
            ("rf", "u1"),
            ("c", "u1"),
            ("sa", "i1"),
            ("ud", "u1"),
            ("ps", "<u2"),
        ],
    )
    q = np.round((xyz - off) / scale).astype(np.int32)
    rec["x"], rec["y"], rec["z"], rec["c"] = q[:, 0], q[:, 1], q[:, 2], cls
    path.write_bytes(bytes(hdr) + rec.tobytes())


def test_lidar_classes(tmp_path):
    rng = np.random.default_rng(3)
    n = 20000
    xyz = np.column_stack([rng.uniform(0, 100, n), rng.uniform(0, 100, n), np.zeros(n)])
    cls = np.full(n, 2, np.uint8)
    cls[:6000] = 6
    xyz[:6000, 2] = 12.0
    cls[6000:12000] = 5
    xyz[6000:12000, 2] = 20.0
    p = tmp_path / "tile.las"
    _write_las(p, xyz, cls)
    a = lidar_analyse(p)
    assert abs(a["classes"]["6 building"] - 0.3) < 0.01
    assert abs(a["building_height_p95_above_ground_median_m"] - 12) < 0.1
    png, _ = render(p, "lidar", "classification", 256)
    assert png[:4] == b"\x89PNG"


def test_script_hints():
    h = script_hints("Добро пожаловать в Санкт-Петербург")
    assert "RU" in h["script_country_hints"]["CYRILLIC"]
    h2 = script_hints("Ulica Łąkowa, Gdańsk")
    assert any("PL" in d["countries"] for d in h2["diacritic_hints"])


@pytest.mark.skipif(not natural_earth_dir().exists(), reason="Natural Earth not available")
def test_place_and_report_markdown(tmp_path):
    from geovision.places import name_place

    p = name_place(47.66, -2.76, gadm=False)
    assert p["country"]["ADM0_A3"] == "FRA"
    assert p["admin1"]["name"] == "Morbihan"
    arr = np.ones((4, 32, 32), np.float32) * np.array([0.05, 0.08, 0.06, 0.4])[:, None, None]
    tif = _geotiff(tmp_path / "vannes.tif", arr, wl=[490, 560, 665, 842], epsg=4326, origin=(-2.77, 47.67), px=0.0005)
    rep = analyse(str(tif))
    md = to_markdown(rep)
    assert "Morbihan" in md and "Context requests" in md
    assert any("Overpass" in q["source"] for q in rep["context_requests"])


def test_time_zone_lookup():
    from geovision.places import _ne, time_zone

    if not _ne("ne_10m_time_zones"):
        pytest.skip("Natural Earth time-zone layer not installed")
    assert time_zone(26.45, 80.33)["zone"] == 5.5
    assert time_zone(27.7, 85.3)["zone"] == 5.75
    assert time_zone(32.2, -110.9)["zone"] == -7.0


def _geonames_row(gid, name, lat, lon, fclass, fcode, cc, pop, tz):
    f = [
        str(gid),
        name,
        name,
        "",
        str(lat),
        str(lon),
        fclass,
        fcode,
        cc,
        "",
        "",
        "",
        "",
        "",
        str(pop),
        "",
        "100",
        tz,
        "2025-01-01",
    ]
    return "\t".join(f) + "\n"


def test_geonames_index_and_lookup(tmp_path, monkeypatch):
    import zipfile

    from geovision import geonames

    rows = [
        _geonames_row(1, "Tucson", 32.2217, -110.9265, "P", "PPLA2", "US", 542629, "America/Phoenix"),
        _geonames_row(2, "South Tucson", 32.1959, -110.9685, "P", "PPL", "US", 4800, "America/Phoenix"),
        _geonames_row(3, "Davis-Monthan Air Force Base", 32.1665, -110.8832, "S", "MILB", "US", 0, "America/Phoenix"),
        _geonames_row(4, "Paris", 48.8534, 2.3488, "P", "PPLC", "FR", 2138551, "Europe/Paris"),
    ]
    with zipfile.ZipFile(tmp_path / "allCountries.zip", "w") as zf:
        zf.writestr("allCountries.txt", "".join(rows))
    monkeypatch.setenv("GEOVISION_GEONAMES", str(tmp_path))
    monkeypatch.setenv("METAMONITOR_SPOOL", str(tmp_path / "spool"))
    geonames._conn.cache_clear()
    assert geonames.build()["rows"] == 4
    assert geonames.build()["status"] == "up to date"
    # Beside the base: Tucson is the nearest locality, the base a named feature.
    d = geonames.describe(32.17, -110.89)
    assert d["locality"]["name"] == "Tucson"
    assert "largest_town_within_50km" not in d
    assert d["named_features_within_3km"][0]["feature"] == "military base"
    # In South Tucson: the small town is the locality, Tucson the larger town.
    d2 = geonames.describe(32.196, -110.968)
    assert d2["locality"]["name"] == "South Tucson"
    assert d2["largest_town_within_50km"]["name"] == "Tucson"
    geonames._conn.cache_clear()
    assert d["timezone"] == "America/Phoenix"


def test_local_to_utc_with_daylight_saving():
    from geovision.report import _local_to_utc

    # Arizona keeps UTC-7 all year; Paris is UTC+2 in July.
    assert _local_to_utc("2025:07:14 10:30:00", {"geonames": {"timezone": "America/Phoenix"}})[0].startswith("2025-07-14T17:30")
    assert _local_to_utc("2025:07:14 10:30:00", {"geonames": {"timezone": "Europe/Paris"}})[0].startswith("2025-07-14T08:30")
    assert _local_to_utc("2025:01:14 10:30:00", {"time_zone": {"zone": 1.0}})[0].startswith("2025-01-14T09:30")


def test_geonames_name_matching(tmp_path, monkeypatch):
    import zipfile

    from geovision import geonames, geonames_names

    def row(gid, name, alts, lat, lon, fclass, fcode, cc, pop):
        f = [
            str(gid),
            name,
            name,
            alts,
            str(lat),
            str(lon),
            fclass,
            fcode,
            cc,
            "",
            "",
            "",
            "",
            "",
            str(pop),
            "",
            "0",
            "",
            "2025-01-01",
        ]
        return "\t".join(f) + "\n"

    rows = [
        row(1, "Paris", "PAR,Paname,Париж,París", 48.8534, 2.3488, "P", "PPLC", "FR", 2138551),
        row(2, "Paris", "", 33.6609, -95.5555, "P", "PPLA2", "US", 24782),
        row(3, "Kanpur", "Cawnpore,कानपुर", 26.4652, 80.3498, "P", "PPL", "IN", 2823249),
        row(4, "Saint-Étienne", "Saint-Etienne", 45.4339, 4.39, "P", "PPLA3", "FR", 176280),
        row(5, "Gare de Nantes", "", 47.2173, -1.5423, "S", "RSTN", "FR", 0),
    ]
    with zipfile.ZipFile(tmp_path / "allCountries.zip", "w") as zf:
        zf.writestr("allCountries.txt", "".join(rows))
    monkeypatch.setenv("GEOVISION_GEONAMES", str(tmp_path))
    monkeypatch.setenv("METAMONITOR_SPOOL", str(tmp_path / "spool"))
    geonames._conn.cache_clear()
    geonames_names._conn.cache_clear()
    geonames.build()
    assert geonames_names.build()["status"] == "built"

    m = geonames_names.match_text("BIENVENUE A SAINT-ETIENNE\nHotel du Commerce")
    assert m["matches"][0]["name"] == "Saint-Étienne" and m["country_votes"] == {"FR": 1.0}
    assert geonames_names.match_text("कानपुर जंक्शन")["matches"][0]["name"] == "Kanpur"
    assert geonames_names.match_text("Париж")["matches"][0]["country"] == "FR"
    # The airport code is not indexed, so the French word "par" matches nothing.
    assert geonames_names.match_text("Fermé par arrêté")["matches"] == []
    # Two places named Paris: a prior point in Texas puts the American one first.
    assert geonames_names.match_text("Paris", 33.0, -96.0)["matches"][0]["country"] == "US"
    assert geonames_names.match_text("Paris")["matches"][0]["country"] == "FR"
    geonames._conn.cache_clear()
    geonames_names._conn.cache_clear()


def test_client_config_editing():
    import tomllib

    from geovision.clients import _codex_set, _loads, _vibe_set, jsonc_remove, jsonc_set

    entry = {"command": "/x/geovision-mcp", "args": []}
    # JSON with comments and an existing server: comments survive, entry added, then idempotent.
    zed = '// Zed settings\n{\n  "theme": "One", // inline\n  "context_servers": {\n    "other": {"command": "o"},\n  },\n}\n'
    t, a = jsonc_set(zed, "context_servers", "geovision", entry)
    assert a == "added" and "// inline" in t and _loads(t)["context_servers"]["geovision"] == entry
    assert jsonc_set(t, "context_servers", "geovision", entry)[1] == "unchanged"
    t2, a = jsonc_set(t, "context_servers", "geovision", {"command": "/y", "args": []})
    assert a == "updated" and _loads(t2)["context_servers"]["geovision"]["command"] == "/y"
    t3, a = jsonc_remove(t2, "context_servers", "geovision")
    assert a == "removed" and "geovision" not in _loads(t3)["context_servers"] and "other" in _loads(t3)["context_servers"]
    # Missing top key, empty file.
    assert _loads(jsonc_set('{"security": {}}', "mcpServers", "geovision", entry)[0])["mcpServers"]["geovision"] == entry
    assert _loads(jsonc_set("", "mcpServers", "geovision", entry)[0]) == {"mcpServers": {"geovision": entry}}
    # Codex TOML.
    c, a = _codex_set('model = "o3"\n', "geovision", "/x/geovision-mcp")
    assert a == "added" and tomllib.loads(c)["mcp_servers"]["geovision"]["command"] == "/x/geovision-mcp"
    assert _codex_set(c, "geovision", "/x/geovision-mcp")[1] == "unchanged"
    assert "geovision" not in tomllib.loads(_codex_set(c, "geovision", "", remove=True)[0]).get("mcp_servers", {})
    # Vibe: inline array, then array of tables.
    v = 'theme = "dark"\nmcp_servers = [\n    { name = "debtool", transport = "stdio", command = "/d" },\n]\n\n[tools.bash]\nx = 1\n'
    v1, a = _vibe_set(v, "geovision", "/x/geovision-mcp")
    names = [s["name"] for s in tomllib.loads(v1)["mcp_servers"]]
    assert a == "added" and names == ["debtool", "geovision"]
    assert _vibe_set(v1, "geovision", "/x/geovision-mcp")[1] == "unchanged"
    v2 = _vibe_set(v1, "geovision", "", remove=True)[0]
    assert [s["name"] for s in tomllib.loads(v2)["mcp_servers"]] == ["debtool"]
    vt, a = _vibe_set('theme = "dark"\n', "geovision", "/x/geovision-mcp")
    assert a == "added" and tomllib.loads(vt)["mcp_servers"][0]["command"] == "/x/geovision-mcp"


def test_describe_layout_and_objects():
    import numpy as np

    from geovision.describe import _parse_detections, layout_colour, layout_levels, summarise_objects

    # Sky on top, vegetation at the bottom of a ground photo.
    img = np.zeros((90, 90, 3), np.uint8)
    img[:30] = (110, 160, 230)
    img[30:60] = (128, 128, 128)
    img[60:] = (60, 140, 50)
    lay = layout_colour(img, ground=True)
    assert lay["cells"]["top centre"].startswith("sky") and lay["cells"]["bottom centre"].startswith("vegetation")
    assert lay["cells"]["centre"].startswith("built")
    # A hot spot in the lower right of a thermal grid.
    t = np.full((90, 90), 20.0)
    t[70:, 70:] = 60
    assert "warmer" in layout_levels(t, ("cooler", "warmer", "temperature"))["cells"]["lower right"]
    # Detections in the two usual JSON shapes; aligned oriented boxes are reported as rows.
    objs = _parse_detections(
        {"objects": [{"name": "plane", "conf": 0.9, "box": [10, 10, 30, 20], "obb": [20, 15, 20, 10, 0.52]}] * 5}
    )
    assert len(objs) == 5 and abs(objs[0]["angle_deg"] - 29.8) < 0.1
    gj = {"features": [{"properties": {"class_name": "ship", "confidence": 0.7, "bbox": [0, 0, 5, 5]}}]}
    assert _parse_detections(gj)[0]["cls"] == "ship"
    # The yolocl writer: obb as an object with the angle in degrees.
    yc = {
        "objects": [
            {
                "class": "ship",
                "confidence": 0.8,
                "box": [0, 0, 9, 4],
                "obb": {"cx": 4.5, "cy": 2, "w": 12, "h": 3, "angle_deg": 30},
            }
        ]
    }
    o = _parse_detections(yc)[0]
    assert o["angle_deg"] == 30 and o["len_px"] == 12
    from geovision.describe import _task_of

    assert _task_of("yolo26m-obb") == ("obb", "m") and _task_of("yolo11x") == ("detect", "x")
    assert _task_of("yolo26s-seg")[0] == "detect" and _task_of("yolo26n-sem")[0] == "semantic"
    s = summarise_objects(objs, 90, 90, 2.0)[0]
    assert s["count"] == 5 and s["length_m"][1] == 40.0 and "aligned" in s["arrangement"] and s["where"] == {"upper left": 5}


def test_mask_fill_and_envi_time(tmp_path):
    import numpy as np

    from geovision.analysis import mask_fill
    from geovision.raster import envi_header_time

    a = np.random.default_rng(0).random((10, 4, 4)).astype(np.float32)
    a[:, :2, :] = -1  # Undeclared fill outside a strip footprint.
    m, f = mask_fill(a)
    assert f == 0.5 and np.isnan(m[:, 0, 0]).all() and np.isfinite(m[:, 3, 3]).all()
    img = tmp_path / "cube.bsq"
    img.write_bytes(b"")
    (tmp_path / "cube.hdr").write_text("ENVI\nacquisition time =  2026-04-02T10:11:49.0Z\n")
    assert envi_header_time(img)[0] == "2026-04-02T10:11:49.0+00:00"
    (tmp_path / "cube.hdr").write_text("ENVI\nacquisition date = 2026-04-02\nacquisition start time = 9:11:49\n")
    assert envi_header_time(img)[0] == "2026-04-02T09:11:49+00:00"


def test_fill_mask_and_implausible_size():
    import numpy as np

    from geovision.describe import fill_mask, layout_colour, summarise_objects

    img = np.full((90, 90, 3), 1, np.uint8)  # Fill value 1, as in an orthomosaic.
    img[30:60, 30:60] = (60, 140, 50)
    assert fill_mask(img).mean() > 0.8
    lay = layout_colour(img, ground=False)
    assert lay["cells"]["upper left"] == "no data" and lay["overall"] == {"vegetation": 1.0}
    objs = [{"cls": "plane", "conf": 0.5, "box": [0, 0, 35, 10]}]
    assert "implausible" in summarise_objects(objs, 90, 90, 0.04)[0]
    assert "implausible" not in summarise_objects(objs, 90, 90, 1.0)[0]


def test_saturation_bands_left_out():
    """Bands saturated in bright pixels must not be averaged over the dark rest."""
    from geovision import analysis

    wl = list(np.linspace(400, 2400, 120))
    w = np.array(wl)
    base = 0.05 + 0.3 * (w > 720)
    rng = np.random.default_rng(1)
    gain = rng.uniform(0.3, 1.5, (20, 20))
    arr = (base[:, None, None] * gain[None]).astype(np.float32)
    swir = (w > 1000) & (w < 1700)
    bright = gain > 0.6
    for k in np.flatnonzero(swir):
        arr[k][bright] = np.nan
    sat = analysis.saturation_report(arr, wl)
    assert sat is not None and sat["worst_share"] > 0.5
    assert sat["ranges_nm"][0].startswith("10")
    f = analysis.spectrum_features(arr, wl)
    assert f["bands_left_out_nm"]
    assert "pixels complete" in f["mean_over"]
    # A flat continuum leaves no spurious water-vapour hump.
    assert not f.get("water_vapour_residuals")


def test_gpx_empty_layers_do_not_move_the_centre(tmp_path):
    """GPX files carry empty route and track layers whose extent is (0, 0)."""
    from osgeo import ogr

    from geovision.report import vector_summary

    p = tmp_path / "wp.gpx"
    ds = ogr.GetDriverByName("GPX").CreateDataSource(str(p))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    lyr = ds.CreateLayer("waypoints", srs, ogr.wkbPoint)
    for lon, lat in ((5.7580, 43.5433), (5.7585, 43.5436)):
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetGeometry(ogr.CreateGeometryFromWkt(f"POINT ({lon} {lat})"))
        lyr.CreateFeature(f)
    ds.CreateLayer("routes", srs, ogr.wkbLineString)
    ds = None
    lon, lat = vector_summary(p)["centre_lonlat"]
    assert abs(lat - 43.54345) < 0.001 and abs(lon - 5.75825) < 0.001


def test_height_model_reports_cover_not_landform():
    rng = np.random.default_rng(1)
    chm = np.where(rng.random((200, 200)) < 0.3, 8.0, 0.2) + rng.random((200, 200))
    out = analysis.dem_stats(chm, 0.5, height_model=True)
    assert "landform" not in out and "mean_slope_deg" not in out
    assert 0.25 < out["share_above_m"][">5"] < 0.35


def test_snow_needs_a_bright_green_band():
    """NDSI equals MNDWI: dark water must not count as snow."""
    wl = [490, 560, 665, 842, 1650, 2200]
    cube = np.zeros((6, 50, 50), np.float32)
    cube[:, :, :25] = np.array([0.05, 0.06, 0.04, 0.02, 0.005, 0.003])[:, None, None]  # Water.
    cube[:, :, 25:] = np.array([0.9, 0.9, 0.88, 0.8, 0.1, 0.05])[:, None, None]  # Snow.
    fr = analysis.spectral_indices(cube, wl)["fractions"]
    assert fr["snow_ice (NDSI>0.4 and green>0.3)"] == pytest.approx(0.5, abs=0.01)
    assert fr["water (MNDWI>0.2)"] == pytest.approx(1.0, abs=0.01)


def test_grass_mapset_in_catalogue(tmp_path):
    from geovision import catalog

    perm = tmp_path / "proj" / "PERMANENT"
    (perm / "cellhd").mkdir(parents=True)
    (perm / "vector" / "pts").mkdir(parents=True)
    (perm / "PROJ_SRID").write_text("EPSG:32631\n")
    (perm / "WIND").write_text("north: 4824974\nsouth: 4824755\neast: 722890\nwest: 722635\n")
    (perm / "cellhd" / "dsm").write_text(
        "proj: 1\nzone: 31\nnorth: 4824974\nsouth: 4824755\neast: 722890\nwest: 722635\n"
        "cols: 500\nrows: 438\ne-w resol: 0.5\nn-s resol: 0.5\n"
    )
    (row,) = catalog._describe(perm)
    layer, kind, (x0, y0, x1, y1), info = row
    assert kind == "grass-mapset" and info["rasters"] == 1 and info["vectors"] == 1
    assert 5.75 < x0 < x1 < 5.76 and 43.54 < y0 < y1 < 43.55


def test_overhead_tiles_follow_ground_resolution(tmp_path):
    from geovision.describe import _tiles

    img = np.zeros((3, 64, 64), np.uint8)
    fine = _geotiff(tmp_path / "fine.tif", img, px=0.03, dtype=gdal.GDT_Byte)
    coarse = _geotiff(tmp_path / "coarse.tif", img, px=50.0, dtype=gdal.GDT_Byte)
    assert _tiles(fine) == 1  # 1.9 m across: one detector input is plenty.
    assert _tiles(coarse) == 4  # 3.2 km across: capped at 4 x 4.


def test_target_detection_finds_implanted_material(tmp_path):
    """ACE and MF find a sub-pixel material implanted in a textured background; RX flags it."""
    from geovision.raster import open_raster, pixel_to_lonlat
    from geovision.target import detect

    rng = np.random.default_rng(1)
    nb, h, w = 60, 80, 80
    wl = list(np.linspace(450, 2400, nb))
    x = np.linspace(0, 1, nb)
    soil, grass = 0.1 + 0.2 * x, 0.05 + 0.4 * (x > 0.25) * np.exp(-2 * x)
    tgt = 0.3 + 0.1 * np.sin(12 * x)
    frac = rng.uniform(0, 1, (h, w))
    cube = frac[None] * soil[:, None, None] + (1 - frac[None]) * grass[:, None, None]
    cube *= rng.uniform(0.8, 1.2, (1, h, w))
    cube += rng.normal(0, 0.002, cube.shape)
    hits = [(10, 12), (40, 55), (66, 20)]
    for r, c in hits:
        cube[:, r, c] = 0.5 * cube[:, r, c] + 0.5 * tgt
    f = _geotiff(tmp_path / "cube.tif", cube.astype(np.float32), wl, px=0.1)
    ds = open_raster(f)
    # Target given as a cube pixel (lon/lat), as for an object seen but not in a library.
    lon, lat = pixel_to_lonlat(ds, 55.5, 40.5)
    for method in ("ace", "mf"):
        res = detect(f, target_points=[(lon, lat)], method=method, write=False)
        found = {
            (round((4830000 - d["y"]) / 0.1 - 0.5), round((d["x"] - 500000) / 0.1 - 0.5))
            for d in res["targets"][0]["detections"][:3]
        }
        assert found == set(hits), (method, found)
    rx = detect(f, method="rx", write=False)
    top = {
        (round((4830000 - d["y"]) / 0.1 - 0.5), round((d["x"] - 500000) / 0.1 - 0.5)) for d in rx["targets"][0]["detections"][:3]
    }
    assert top == set(hits)
    with pytest.raises(ValueError):
        detect(f, method="ace", write=False)
    # A named spectrum on the cube's own bands (e.g. one half of an outline).
    spec = (0.5 * cube[:, 40, 55] + 0.5 * tgt).tolist()
    res = detect(f, target_spectra={"half": spec}, write=False)
    assert res["targets"][0]["target"] == "half"
    found = {
        (round((4830000 - d["y"]) / 0.1 - 0.5), round((d["x"] - 500000) / 0.1 - 0.5)) for d in res["targets"][0]["detections"][:3]
    }
    assert found == set(hits)
    with pytest.raises(ValueError):
        detect(f, target_spectra={"short": spec[:10]}, write=False)
    # A saturated implant (a quarter of its bands null) is still scored, on its own bands.
    sat = cube.copy()
    sat[40:55, 40, 55] = np.nan
    fs = _geotiff(tmp_path / "sat.tif", sat.astype(np.float32), wl, px=0.1)
    res = detect(fs, target_spectra={"half": spec}, write=False)
    assert res["cube"]["partial_spectra_scored"] == 1
    found = {
        (round((4830000 - d["y"]) / 0.1 - 0.5), round((d["x"] - 500000) / 0.1 - 0.5)) for d in res["targets"][0]["detections"][:3]
    }
    assert found == set(hits)


def test_grass_names_are_parsed_and_checked(tmp_path):
    from geovision import grass_io

    ms = tmp_path / "proj" / "PERMANENT"
    (ms / "cellhd").mkdir(parents=True)
    (ms / "WIND").write_text("proj: 1\n")
    (ms / "PROJ_SRID").write_text("EPSG:32631\n")
    (ms / "cellhd" / "dem").write_text("north: 10\nsouth: 0\neast: 10\nwest: 0\nn-s resol: 1\ne-w resol: 1\n")
    (ms / "grid3" / "dem").mkdir(parents=True)
    gm = grass_io.parse(f"grass:{ms}/raster/dem")
    assert (gm.name, gm.kind, gm.mapset) == ("dem", "raster", "PERMANENT")
    assert "32631" in grass_io.crs_wkt(gm) and grass_io.crs_wkt(gm).startswith("PROJCS")
    with pytest.raises(ValueError, match="exists as raster, raster_3d"):
        grass_io.parse(f"grass:{ms}/dem")
    with pytest.raises(FileNotFoundError):
        grass_io.parse(f"grass:{ms}/nothing")
    with pytest.raises(FileNotFoundError, match="not a GRASS mapset"):
        grass_io.parse(f"grass:{tmp_path}/proj/other/dem")
    # Windows snap to the map's own grid.
    w, n, cols, rows, r = grass_io._grid(gm, (2.4, 3.6, 7.2, 8.7), None, 10**6)
    assert (w, n, r) == (2.0, 9.0, 1.0) and (cols, rows) == (5, 5)


def test_cube_composites_span_the_range_and_merge():
    """A full-range cube gives true colour first, then at least five VIS/NIR/SWIR
    triplets and about a dozen in all, none in water-vapour bands; a VNIR cube
    is filled with spread triplets; detections merge across composites."""
    from geovision.composites import MIN_VIS_NIR_SWIR, merge, plan

    wl = list(np.arange(410.0, 2451.0, 5.0))
    comps = plan(wl)
    assert comps[0]["name"] == "true_colour"
    assert sum(c["vis_nir_swir"] for c in comps) >= MIN_VIS_NIR_SWIR
    assert 10 <= len(comps) <= 15
    for c in comps:
        for nm in c["nm"]:
            assert not (1340 <= nm <= 1460 or 1790 <= nm <= 1960)
    assert len({tuple(c["nm"]) for c in comps}) == len(comps)
    vnir = plan(list(np.arange(400.0, 1001.0, 4.0)))
    assert vnir[0]["name"] == "true_colour" and len(vnir) >= 10
    assert not any(c["vis_nir_swir"] for c in vnir)
    objs = merge(
        {
            "true_colour": [{"cls": "car", "conf": 0.5, "box": [0, 0, 10, 10]}],
            "swir1_nir_red": [
                {"cls": "truck", "conf": 0.8, "box": [1, 1, 11, 11]},
                {"cls": "ship", "conf": 0.6, "box": [50, 50, 60, 60]},
            ],
        }
    )
    assert len(objs) == 2
    assert objs[0]["cls"] == "truck" and objs[0]["n_composites"] == 2 and not objs[0]["false_colour_only"]
    assert objs[1]["false_colour_only"] and objs[1]["found_in"] == {"swir1_nir_red": "ship"}


def test_grass_block_mean_matches_numpy(tmp_path, monkeypatch):
    """The block-mean export of a 3D raster equals a NaN-aware k x k mean of the
    full-resolution strips, whatever the strip boundaries; a pixel more than
    half empty is no data."""
    from geovision import grass_io

    ms = tmp_path / "proj" / "PERMANENT"
    (ms / "grid3" / "cube").mkdir(parents=True)
    (ms / "WIND").write_text("proj: 1\n")
    (ms / "PROJ_SRID").write_text("EPSG:32631\n")
    (ms / "grid3" / "cube" / "cellhd").write_text(
        "north: 12\nsouth: 0\neast: 12\nwest: 0\nn-s resol: 1\ne-w resol: 1\nt-b resol: 1\n"
        "bottom: 0\ntop: 3\nnofdepths: 3\ntiledimensionx: 5\ntiledimensiony: 5\ntiledimensionz: 2\n"
    )
    monkeypatch.setattr(grass_io, "CACHE_DIR", tmp_path / "cache")
    rng = np.random.default_rng(3)
    full = rng.uniform(0, 1, (3, 12, 12)).astype(np.float32)
    full[:, 0, 0] = np.nan  # One voxel column missing: its 4 x 4 block keeps 15 of 16.
    full[:, 8:12, 8:11] = np.nan  # 12 of 16 missing: the block becomes no data.

    def fake_stream(gm, grid, strip_bytes=0, label=""):
        w, n, cols, rows, r = grid
        assert (cols, rows, r) == (12, 12, 1.0)
        for a, h in ((0, 3), (3, 5), (8, 4)):  # Strips not aligned on the 4-pixel blocks.
            yield a, full[:, a : a + h].copy()

    monkeypatch.setattr(grass_io, "stream_3d", fake_stream)
    out = grass_io.export(f"grass:{ms}/cube", None, 4.0, resample="mean")
    got = np.fromfile(out, "<f4").reshape(3, 3, 3)
    got[got == -9999] = np.nan
    ref = np.nanmean(full.reshape(3, 3, 4, 3, 4), axis=(2, 4))
    ref[:, 2, 2] = np.nan
    np.testing.assert_allclose(got, ref, rtol=1e-6)
    assert "block mean of 4 x 4" in out.with_suffix(".hdr").read_text()
    with pytest.raises(ValueError, match="multiple"):
        grass_io.export(f"grass:{ms}/cube", None, 2.5, resample="mean")


def test_unmixing_recovers_known_fractions(tmp_path):
    """FCLS recovers the fractions of a synthetic three-member mixture, also on
    a pixel with missing bands; sparse unmixing over a larger library keeps
    the members actually present."""
    from geovision.unmix import admm, unmix

    rng = np.random.default_rng(5)
    nb, h, w = 80, 30, 30
    wl = list(np.linspace(450, 2400, nb))
    x = np.linspace(0, 1, nb)
    soil, grass, sheet = 0.1 + 0.2 * x, 0.05 + 0.4 * (x > 0.25) * np.exp(-2 * x), 0.3 + 0.1 * np.sin(12 * x)
    fr = rng.dirichlet([1, 1, 1], size=h * w).T  # (3, n)
    E = np.stack([soil, grass, sheet], axis=1)
    cube = (E @ fr).reshape(nb, h, w) + rng.normal(0, 0.001, (nb, h, w))
    cube[10:25, 4, 7] = np.nan  # Saturated bands on one pixel.
    f = _geotiff(tmp_path / "mix.tif", cube.astype(np.float32), wl, px=0.1)
    spectra = {"soil": soil.tolist(), "grass": grass.tolist(), "sheet": sheet.tolist()}
    res = unmix(f, endmember_spectra=spectra, write=True)
    assert res["cube"]["partial_spectra"] == 1
    from osgeo import gdal

    got = gdal.Open(res["fraction_raster"]).ReadAsArray()[:3].reshape(3, -1)
    assert np.abs(got - fr).max() < 0.05
    assert abs(res["endmembers"][2]["equivalent_area_m2"] - fr[2].sum() * 0.01) < 0.05
    # Sparse over a library of 8 where only soil and sheet are present.
    lib = np.stack([soil, grass, sheet] + [0.2 + 0.1 * np.cos((k + 2) * 5 * x) for k in range(5)], axis=1)
    X = lib[:, [0, 2]] @ np.array([[0.6], [0.4]])
    a = admm(lib, X, "sparse", 1e-4)
    assert set(np.flatnonzero(a[:, 0] > 0.05)) == {0, 2}
    with pytest.raises(ValueError):
        unmix(f, endmember_spectra={"soil": spectra["soil"]}, write=False)


def test_vehicles_and_roofs_are_looked_for_by_default(tmp_path, monkeypatch):
    """SAM 3's default concepts cover ground, sea and air vehicles and roof
    shapes and materials; an overhead YOLO pass adds COCO vehicles without
    counting a box twice, and reports vehicles by domain."""
    from geovision import describe
    from geovision.concepts import concept_family, sam3_default_concepts, vehicle_summary

    cs = sam3_default_concepts()
    fams = {concept_family(c) for c in cs}
    assert {"vehicle/ground", "vehicle/sea", "vehicle/air", "roof/shape", "roof/material"} <= fams
    assert len(cs) == len(set(cs)) > 50
    det = {"detector": "yolocl (obb)", "objects": [{"cls": "small vehicle", "conf": 0.9, "box": [0, 0, 10, 5]}]}
    coco = {
        "objects": [
            {"class": "car", "confidence": 0.8, "box": [1, 0, 10, 5]},  # Same car: not added.
            {"class": "boat", "confidence": 0.7, "box": [50, 50, 70, 60]},
            {"class": "person", "confidence": 0.9, "box": [80, 80, 82, 85]},  # Not a vehicle.
        ]
    }
    monkeypatch.setattr(describe, "_yolocl_models", lambda task: [tmp_path / "yolo-seg.yolocl"])
    monkeypatch.setattr(describe, "run_yolocl", lambda *a, **k: coco)
    describe._add_coco_vehicles(det, tmp_path / "x.png", 0.3, "")
    assert det["coco_vehicles_added"] == 1
    v = vehicle_summary(det["objects"])
    assert v["ground"] == {"small vehicle": 1} and v["sea"] == {"boat": 1} and v["total"] == 2
    assert "SAM 3" in v["roofs"]


def test_alphaearth_profile_similar_and_change(tmp_path, monkeypatch):
    """Local AlphaEarth files: dequantisation as documented, a profile across
    years, similar areas by cosine and the change between years."""
    from osgeo import gdal, osr

    from geovision import alphaearth as ae

    q = np.array([-128, -127, 0, 64, 127], np.int8)
    np.testing.assert_allclose(ae.dequantise(q)[1:], [-((127 / 127.5) ** 2), 0, (64 / 127.5) ** 2, (127 / 127.5) ** 2], rtol=1e-6)
    assert np.isnan(ae.dequantise(q)[0])
    monkeypatch.setenv("GEOVISION_AEF", str(tmp_path))
    monkeypatch.setattr(ae, "CACHE_DIR", tmp_path / "cache")
    rng = np.random.default_rng(2)
    base = rng.normal(size=(64, 40, 40))
    base[:, 10:20, 10:20] = rng.normal(size=(64, 1, 1))  # One kind of place over a 10 x 10 block.

    def save(year, emb):
        emb = emb / np.linalg.norm(emb, axis=0, keepdims=True)
        v = (np.sqrt(np.abs(emb)) * np.sign(emb) * 127.5).round().clip(-127, 127).astype(np.int8)
        ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / f"aef_{year}_test.tif"), 40, 40, 64, gdal.GDT_Int8)
        ds.SetGeoTransform((700000, 10, 0, 4830000, 0, -10))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(32631)
        ds.SetProjection(srs.ExportToWkt())
        for k in range(64):
            ds.GetRasterBand(k + 1).WriteArray(v[k])
            ds.GetRasterBand(k + 1).SetNoDataValue(-128)
        ds = None

    save(2024, base)
    after = base.copy()
    after[:, 30:36, 30:36] = rng.normal(size=(64, 6, 6))  # A 0.36 ha patch changed.
    save(2025, after)
    from geovision.raster import pixel_to_lonlat

    ds = gdal.Open(str(tmp_path / "aef_2024_test.tif"))
    lon, lat = pixel_to_lonlat(ds, 15.5, 15.5)
    p = ae.profile(lon, lat)
    assert p["years"] == [2024, 2025] and p["change_year_to_year"][0]["change"] < 0.02
    s = ae.similar(lon, lat, threshold=0.9)
    assert abs(s["largest_similar_areas"][0]["area_ha"] - 1.0) < 0.05
    c = ae.change(lon, lat)
    top = c["largest_changed_areas"][0]
    assert abs(top["area_ha"] - 0.36) < 0.05 and c["at_the_place"]["change"] < 0.02


def test_sam3_gpu_check_estimate_and_background_job(tmp_path, monkeypatch):
    """SAM 3 runs only on a GPU that takes the load (benchmark-based estimate);
    the job runs true colour first, then the composites, and merges them."""
    import json as _json
    import stat

    from geovision import sam3

    listing = (
        "Platform 0: X\n  0:0  Some GPU  [igpu: GPU sharing host memory; 96 compute units, 14.1 GiB, max buffer 4.0 GiB, fp16]\n"
        "Platform 1: Y\n  1:0  cpu-thing  [cpu: CPU device; 8 compute units, 13.4 GiB, max buffer 4.0 GiB]\n"
    )
    devs = sam3.parse_devices(listing)
    assert [d["profile"] for d in devs] == ["igpu", "cpu"] and devs[0]["fp16"] and not devs[1]["fp16"]
    assert sam3.pick_gpu(devs)["spec"] == "0:0" and sam3.pick_gpu(devs[1:]) is None
    # A fake sam3cl: lists the devices, and finds a "car" at a fixed box in every image.
    fake = tmp_path / "sam3cl"
    fake.write_text(
        "#!/bin/bash\n"
        f'if [ "$1" = "--list-devices" ]; then printf "{listing}"; exit 0; fi\n'
        'if [ "$1" = "-V" ]; then echo fake 1; exit 0; fi\n'
        'while [ $# -gt 1 ]; do [ "$1" = "-o" ] && out=$2; shift; done\n'
        'echo \'{"objects":[{"prompt":"car","score":0.8,"box":[10,10,30,20],"area_m2":4.0}]}\' > "$out"\n'
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("GEOVISION_SAM3CL", str(fake))
    monkeypatch.setattr(sam3, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("METAMONITOR_SPOOL", str(tmp_path / "spool"))
    cap = sam3.capability(68, 13)
    assert cap["heavy"] and cap["device_spec"] == "0:0" and cap["estimate_full_s"] > 0
    monkeypatch.setattr(sam3, "HEAVY_MAX_S", 1e-6)
    assert not sam3.capability(68, 13)["heavy"]
    monkeypatch.setattr(sam3, "HEAVY_MAX_S", 3600.0)
    # The job worker, run in-process on a small RGB image.
    img = tmp_path / "x.png"
    from PIL import Image

    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)
    d = sam3.root() / "jobs" / "t1"
    d.mkdir(parents=True)
    (d / "job.json").write_text(
        _json.dumps({"path": str(img), "overhead": True, "prompts": ["car"], "cube": False, "device": "0:0"})
    )
    res = sam3.run_job(d)
    assert res["state"] == "done" and res["objects"][0]["cls"] == "car" and res["objects"][0]["area_m2"] == 4.0
    assert sam3.status("t1")["state"] == "done" and sam3.status("nope")["state"] == "unknown"


def test_classified_lidar_grids(tmp_path, monkeypatch):
    """Terrain from ground, water and virtual points; height 0 over water;
    one tree top and one building found."""
    import laspy

    from geovision import lidar

    monkeypatch.setattr("geovision.util.CACHE_DIR", tmp_path / "cache")
    rng = np.random.default_rng(3)
    n = 60000
    x, y = rng.uniform(0, 40, n), rng.uniform(0, 40, n)
    z = 100 + 0.05 * x  # Gentle slope.
    c = np.full(n, 2, np.uint8)
    pond = (x > 25) & (y < 12)
    c[pond] = 66  # IGN virtual points: no real returns over water.
    tree = (x - 10) ** 2 + (y - 30) ** 2 < 4
    z = np.where(tree, z + 8 - ((x - 10) ** 2 + (y - 30) ** 2), z)
    c[tree] = 5
    bld = (x > 20) & (x < 26) & (y > 25) & (y < 31)
    z = np.where(bld, z + 6, z)
    c[bld] = 6
    gx, gy = rng.uniform(0, 40, 20000), rng.uniform(0, 40, 20000)  # Ground under everything.
    keep = ~((gx > 25) & (gy < 12))
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.scales = [0.01, 0.01, 0.01]
    hdr.offsets = [0, 0, 0]
    hdr.add_crs(__import__("pyproj").CRS.from_epsg(2154))
    las = laspy.LasData(hdr)
    las.x = np.r_[x, gx[keep]]
    las.y = np.r_[y, gy[keep]]
    las.z = np.r_[z, 100 + 0.05 * gx[keep]]
    las.classification = np.r_[c, np.full(keep.sum(), 2, np.uint8)]
    f = tmp_path / "t.las"
    las.write(str(f))
    out = lidar.classified_grids(f, (0, 0, 40, 40), 0.5)
    assert out["height_above_ground"]["max_over_water_m"] == 0.0
    assert 140 < out["water_m2"] < 220
    assert out["trees"]["count"] >= 1 and abs(out["trees"]["tallest"][0]["height_m"] - 8) < 1.5
    t = out["trees"]["tallest"][0]
    assert abs(t["x"] - 10) < 1.5 and abs(t["y"] - 30) < 1.5
    b = out["buildings"]["largest"][0]
    assert out["buildings"]["count"] == 1 and 25 < b["area_m2"] < 45 and abs(b["height_m"] - 6) < 0.5
    assert __import__("pathlib").Path(out["raster"]).exists()


def test_locate_reports_offset_of_a_georeferenced_query(tmp_path):
    """SIFT pins a chip cut from a reference; a chip whose own georeferencing
    is shifted by 3 m reports that offset."""
    from osgeo import gdal, osr
    from scipy.ndimage import gaussian_filter

    from geovision.match import locate

    rng = np.random.default_rng(5)
    base = gaussian_filter(rng.random((800, 800)), 2)
    img = (255 * (base - base.min()) / np.ptp(base)).astype(np.uint8)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32631)

    def save(p, a, x0, y0):
        ds = gdal.GetDriverByName("GTiff").Create(str(p), a.shape[1], a.shape[0], 1, gdal.GDT_Byte)
        ds.SetGeoTransform((x0, 0.5, 0, y0, 0, -0.5))
        ds.SetProjection(srs.ExportToWkt())
        ds.GetRasterBand(1).WriteArray(a)
        ds = None

    save(tmp_path / "ref.tif", img, 722000, 4825000)
    chip = img[300:500, 250:450]
    save(tmp_path / "q.tif", chip, 722000 + 250 * 0.5 + 3.0, 4825000 - 300 * 0.5)  # 3 m east of the truth.
    r = locate(tmp_path / "q.tif", tmp_path / "ref.tif", max_px=800, method="sift")
    assert r["status"] == "ok" and r["matcher"] == "sift" and r["inliers"] > 50
    assert abs(r["own_georef_offset_m"] - 3.0) < 0.6


def test_no_pytorch_at_run_time():
    """PyTorch and its model libraries are blocked for the whole suite
    (conftest.py), and no geovision path may import them any more (item 19
    is done: every model runs through a packaged OpenCL tool); any new
    import of torch, transformers, ultralytics, kornia, romatch or geoclip
    in geovision fails here."""
    import ast
    import importlib.util
    import sys
    from pathlib import Path

    from conftest import BLOCKED, TORCH_PATHS

    for name in BLOCKED:
        assert sys.modules.get(name) is None, f"{name} was imported during the tests"
        assert importlib.util.find_spec(name) is None

    found = set()
    src = Path(__file__).resolve().parents[1] / "src" / "geovision"
    for py in sorted(src.glob("*.py")):
        tree = ast.parse(py.read_text())
        stack = []

        def visit(node, stack=stack, mod=py.stem):
            named = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            if named:
                stack.append(node.name)
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots = [node.module.split(".")[0]]
            else:
                roots = []
            if any(r in BLOCKED for r in roots):
                found.add(".".join([mod, *stack]))
            for child in ast.iter_child_nodes(node):
                visit(child)
            if named:
                stack.pop()

        visit(tree)
    assert found <= TORCH_PATHS, f"new PyTorch imports: {sorted(found - TORCH_PATHS)}"
    assert found == TORCH_PATHS, f"PyTorch paths gone, drop them from conftest.TORCH_PATHS: {sorted(TORCH_PATHS - found)}"


def test_no_pytorch_yolo_fallback(tmp_path, monkeypatch):
    """Without yolocl there is no Ultralytics fallback: the answer names the
    packages to install, and nothing imports ultralytics."""
    import sys

    from geovision import describe, models

    monkeypatch.setattr(describe, "_yolocl_exe", lambda: None)
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # Any import would raise.
    det = describe.detect(tmp_path / "x.png", overhead=True)
    assert det["detector"] is None and "yolocl-export" in det["note"]
    out = models.yolo_detect(tmp_path / "x.png", overhead=False)
    assert out["status"] == "unavailable" and "yolocl" in out["enable"]
    assert "yolo" not in models.status() and "moondream2" not in models.status()


def test_known_weights_point_at_opencl_tools():
    """Every advisory entry names an OpenCL tool, none a PyTorch source."""
    from geovision.models import KNOWN_WEIGHTS

    for key, (_role, tool) in KNOWN_WEIGHTS.items():
        assert "opencl" in tool.lower() or tool.split()[0].endswith("cl"), key
        for torch_src in ("segment-geospatial", "kornia", "transformers", "MarianMT", "~/dev/RoMa", "~/dev/MAESTRO"):
            assert torch_src not in tool, (key, torch_src)


FAKE_DELINEATECL = r'''#!{python}
"""Fake delineatecl: parses the real options, writes the real GeoPackage layout."""
import sys
from pathlib import Path

from osgeo import ogr, osr

args = sys.argv[1:]
log = Path(__file__).with_suffix(".calls")
log.write_text(log.read_text() + " ".join(args) + "\n" if log.exists() else " ".join(args) + "\n")
if args[:2] == ["info", "--json"]:  # Lists the models found on DELINEATECL_MODEL_PATH, as the real one does.
    import json, os
    found = {n: str(Path(d) / f"{stem}.yolocl") for n, stem in (("small", "DelineateAnything-S"), ("large", "DelineateAnything"), ("large_v2", "DelineateAnythingv2"))
             for d in os.environ.get("DELINEATECL_MODEL_PATH", "").split(":") if d and (Path(d) / f"{stem}.yolocl").is_file()}
    print(json.dumps({"version": "0.2.0", "abi": 0, "models": found}))
    sys.exit(0)
if "--fail" in Path(args[-1]).name:
    sys.exit("delineatecl: cannot open model")
out = args[args.index("-o") + 1]
assert "-q" in args and "--overwrite" in args and args[args.index("-m") + 1] == "large_v2"
srs = osr.SpatialReference()
srs.ImportFromEPSG(2154)
for path, n in ((out, 3), (out[:-5] + ".simp.gpkg", 3)):
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    lyr = ds.CreateLayer("fields", srs, ogr.wkbPolygon)
    for name, kind in (("id", ogr.OFTInteger), ("bg", ogr.OFTInteger), ("area", ogr.OFTReal)):
        lyr.CreateField(ogr.FieldDefn(name, kind))
    for i, area in enumerate((10000.0, 25000.0, 5000.0)[:n]):
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetField("id", i)
        f.SetField("bg", 1 if i == 2 else 0)
        f.SetField("area", area)
        f.SetGeometry(ogr.CreateGeometryFromWkt("POLYGON((0 0,100 0,100 100,0 100,0 0))"))
        lyr.CreateFeature(f)
    ds = None
'''


def test_delineate_fields_through_fake_delineatecl(tmp_path, monkeypatch):
    """Delineate Anything runs only through delineatecl: missing tool or
    models, an ungeoreferenced input, a run summarised from the GeoPackage,
    the cache, and a failing run."""
    import os
    import sys

    from geovision import delineate, models

    monkeypatch.setitem(sys.modules, "ultralytics", None)  # Any import would raise.
    monkeypatch.setattr(delineate, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.setenv("DELINEATECL_MODEL_PATH", str(tmp_path / "models"))
    monkeypatch.delenv("GEOVISION_DELINEATECL", raising=False)
    monkeypatch.setattr(delineate, "which", lambda name: None)

    img = tmp_path / "field.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(img), 64, 64, 3, gdal.GDT_Byte)
    ds.SetGeoTransform((600000, 2, 0, 6400000, 0, -2))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(2154)
    ds.SetProjection(srs.ExportToWkt())
    ds = None

    out = models.delineate_fields(img)
    assert out["status"] == "unavailable" and out["reason"] == "delineatecl not found"
    assert "delineatecl-fetch" in out["enable"]

    fake = tmp_path / "bin" / "delineatecl"
    fake.parent.mkdir()
    fake.write_text(FAKE_DELINEATECL.replace("{python}", sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("GEOVISION_DELINEATECL", str(fake))
    assert models.delineate_fields(img)["reason"] == "no delineatecl model installed"

    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "DelineateAnythingv2.yolocl").write_bytes(b"")
    assert models.status()["delineate_anything"] == {
        "ready": True,
        "command": str(fake),
        "models": ["large_v2"],
        "enable": delineate.ENABLE,
    }

    plain = tmp_path / "plain.tif"
    gdal.GetDriverByName("GTiff").Create(str(plain), 8, 8, 3, gdal.GDT_Byte)
    assert "no georeferencing" in models.delineate_fields(plain)["reason"]

    out = models.delineate_fields(img)
    assert out["status"] == "ok" and out["detector"] == "delineatecl (large_v2)"
    assert out["field_instances"] == 3 and out["on_background_class"] == 1
    assert out["area_ha"] == {"total": 4.0, "median": 1.0, "min": 0.5, "max": 2.5}
    assert out["fields_gpkg"].endswith("fields.gpkg") and out["simplified_gpkg"].endswith("fields.simp.gpkg")
    assert out["cached"] is False
    again = models.delineate_fields(img)
    assert again["cached"] is True and again["field_instances"] == 3
    runs = [c for c in fake.with_suffix(".calls").read_text().splitlines() if not c.startswith("info")]
    assert len(runs) == 1  # Second answer from the cache.

    bad = tmp_path / "x--fail.tif"
    os.link(img, bad)
    err = models.delineate_fields(bad)
    assert err["status"] == "error" and "cannot open model" in err["error"]


FAKE_FLAIRHUBCL = r'''#!{python}
"""Fake flairhubcl: the real info --json and run interfaces, a toy classifier."""
import json
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
args = sys.argv[1:]
log = Path(__file__).with_suffix(".calls")
log.write_text((log.read_text() if log.exists() else "") + " ".join(args) + "\n")
CLASSES = ["building", "greenhouse", "swimming pool", "impervious surface", "pervious surface", "bare soil",
           "water", "snow", "herbaceous vegetation"]
if args[:1] == ["info"]:
    print(json.dumps({"version": "0.1.0", "device": "Fake GPU", "profile": "igpu", "models_dir": "/x",
                      "models": [{"repo": "FLAIR-HUB_LC-A_IR_swintiny-upernet", "supported": True, "weights": True},
                                 {"repo": "FLAIR-HUB_LC-A_RGB_swinbase-upernet", "supported": True, "weights": True},
                                 {"repo": "FLAIR-HUB_LC-G_utae", "supported": False, "weights": False}]}))
    sys.exit(0)
opt = {k: args[args.index(k) + 1] for k in ("-i", "-m", "-o", "-n", "--tile", "--margin")}
assert "--no-download" in args and "--json" in args
src = gdal.Open(opt["-i"])
# flairhubcl 0.1.0 writes class 0 everywhere when the image is smaller than the tile.
assert int(opt["--tile"]) <= min(src.RasterXSize, src.RasterYSize) and int(opt["--tile"]) % 32 == 0
assert min(src.RasterXSize, src.RasterYSize) >= (416 if "swinbase" in opt["-m"] else 256)
if src.RasterCount < 4 and "_IR_" in opt["-m"]:
    sys.exit("ERROR: Channel 4 does not exist")
a = src.GetRasterBand(1).ReadAsArray()
assert a.dtype == np.uint8 and abs(src.GetGeoTransform()[1] - 0.2) < 1e-9
cls = np.where(a < 128, 6, 8).astype(np.uint8)  # Dark: water; bright: grass.
out = Path(opt["-o"]) / f"{opt['-n']}_AERIAL_LABEL-COSIA_argmax_COG.tif"
d = gdal.GetDriverByName("GTiff").Create(str(out), src.RasterXSize, src.RasterYSize, 1, gdal.GDT_Byte)
d.SetGeoTransform(src.GetGeoTransform())
d.SetProjection(src.GetProjection())
d.GetRasterBand(1).WriteArray(cls)
d = None
print(json.dumps({"model": opt["-m"], "device": "Fake GPU", "profile": "igpu", "power": "mains", "seconds": 0.1,
                  "outputs": [{"task": "AERIAL_LABEL-COSIA", "path": str(out), "output_type": "argmax",
                               "classes": CLASSES}]}))
'''


def test_land_cover_through_fake_flairhubcl(tmp_path, monkeypatch):
    """FLAIR-HUB runs only through flairhubcl: missing tool, model choice by
    band count, the 0.2 m / 8-bit preparation, class shares, the cache, and
    a model that does not fit."""
    import sys

    import numpy as np

    from geovision import flairhub, models

    monkeypatch.setitem(sys.modules, "torch", None)  # Any import would raise.
    monkeypatch.setattr(flairhub, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("GEOVISION_FLAIRHUBCL", raising=False)
    monkeypatch.setattr(flairhub, "which", lambda name: None)
    flairhub._info.cache_clear()

    # Reflectance at 0.05 m: left half dark (water), right half bright.
    img = tmp_path / "refl.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(img), 80, 40, 4, gdal.GDT_Float32)
    ds.SetGeoTransform((722755.0, 0.05, 0, 4824903.0, 0, -0.05))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32631)
    ds.SetProjection(srs.ExportToWkt())
    a = np.full((40, 80), 0.4, np.float32)
    a[:, :40] = 0.02
    for b in range(4):
        ds.GetRasterBand(b + 1).WriteArray(a)
    ds = None

    out = models.land_cover(img)
    assert out["status"] == "unavailable" and out["reason"] == "flairhubcl not found"
    assert "flairhubcl fetch" in out["enable"]

    fake = tmp_path / "bin" / "flairhubcl"
    fake.parent.mkdir()
    fake.write_text(FAKE_FLAIRHUBCL.replace("{python}", sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("GEOVISION_FLAIRHUBCL", str(fake))
    st = models.status()["flairhub"]
    assert st["ready"] and st["models"] == ["FLAIR-HUB_LC-A_IR_swintiny-upernet", "FLAIR-HUB_LC-A_RGB_swinbase-upernet"]

    out = models.land_cover(img)
    assert out["status"] == "ok" and out["model"] == "FLAIR-HUB_LC-A_IR_swintiny-upernet"
    assert any("0.05 m to 0.2 m" in s for s in out["preparation"]) and any("8 bits" in s for s in out["preparation"])
    assert any("mirrored from 20 x 10" in s for s in out["preparation"])  # Padded to 256 px, cropped back.
    assert gdal.Open(out["tasks"][0]["map"]).RasterXSize == 20
    shares = {c["class"]: c["percent"] for c in out["tasks"][0]["classes"]}
    assert shares == {"water": 50.0, "herbaceous vegetation": 50.0}
    assert out["cached"] is False
    again = models.land_cover(img)
    assert again["cached"] is True and again["tasks"] == out["tasks"]
    runs = [c for c in fake.with_suffix(".calls").read_text().splitlines() if not c.startswith("info")]
    assert len(runs) == 1  # The second answer came from the cache.

    rgb = models.land_cover(img, bands=[1, 2, 3])
    assert rgb["status"] == "ok" and rgb["model"] == "FLAIR-HUB_LC-A_RGB_swinbase-upernet"
    bad = models.land_cover(img, model="LC-A_IR_swintiny-upernet", bands=[1, 2, 3])
    assert bad["status"] == "unavailable" and "needs R, G, B, NIR" in bad["reason"]
    assert models.land_cover(img, model="LC-A_IR_swinlarge-upernet")["reason"].endswith("not downloaded")


FAKE_HSCL = r'''#!{python}
"""Fake hscl 0.1.0: info --json with weights from FAKE_HSCL_WEIGHTS, and
features/cluster/probe/denoise echoing their arguments (a file cube's
products go to <OUTDIR>/<cube stem><suffix>, as the real CLI does)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from osgeo import gdal

gdal.UseExceptions()
args = sys.argv[1:]
with Path(__file__).with_suffix(".calls").open("a") as f:
    f.write(" ".join(args) + "\n")
if args[:2] == ["info", "--json"]:
    w = json.loads(os.environ.get(
        "FAKE_HSCL_WEIGHTS",
        '{"spat": "present", "spec": "present", "denoise-gaussian": "present", "denoise-complex": "present"}'))
    print(json.dumps({"version": "0.1.0", "models_dir": "/x",
                      "device": {"name": "Fake GPU", "platform": "Fake", "profile": "igpu", "reason": "test"},
                      "weights": w}))
    sys.exit(0)
cmd = args[0]
assert "--quiet" in args and "--json" in args, "geovision must ask for quiet JSON"
cube = args[1]
if "fail" in cube:
    sys.exit(f"hscl: {cmd}: the cube could not be read")
opt = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("--") and not args[i + 1].startswith("--")}
ds = gdal.Open(cube)
win = args[args.index("--win") + 1 : args.index("--win") + 5] if "--win" in args else None
w_px, h_px = (int(win[2]), int(win[3])) if win else (ds.RasterXSize, ds.RasterYSize)
ntiles = max(1, (w_px // 64) * (h_px // 64))
bands = (100 if opt["--bands"].startswith("window") else 191) if "--bands" in opt else ds.RasterCount
out = args[-1]  # OUTDIR for features/cluster/probe, the file for denoise.
if cmd == "denoise":
    d = gdal.GetDriverByName("GTiff").Create(str(out), w_px, h_px, 1, gdal.GDT_Float32)
    d.GetRasterBand(1).WriteArray(np.zeros((h_px, w_px), np.float32))
    d = None
    print(json.dumps({"source": "fake:" + cube, "out": str(out), "width": w_px, "height": h_px, "bands": bands,
                      "approximate": False, "device": "Fake GPU", "elapsed_s": 0.1}))
    sys.exit(0)
stem = Path(cube).stem
prods = []
if cmd == "features":
    for name, shape in ((".spat_tokens.npy", (ntiles, 4, 8)), (".spec_tokens.npy", (ntiles, 4, 8)),
                        (".fused.npy", (ntiles, 8))):
        p = Path(out) / f"{stem}{name}"
        np.save(p, np.zeros(shape, np.float32))
        prods.append(str(p))
    p = Path(out) / f"{stem}.dense.tif"
    gdal.GetDriverByName("GTiff").Create(str(p), 8, 8, 1, gdal.GDT_Float32)
    prods.append(str(p))
    p = Path(out) / f"{stem}.index.json"
    p.write_text("{}")
    prods.append(str(p))
    print(json.dumps({"source": "fake:" + cube, "width": w_px, "height": h_px, "bands": bands, "ntiles": ntiles,
                      "tile": 64, "overlap": 0, "dim": 8, "dense_dim": 8, "pca_k": int(opt.get("--pca", 0)),
                      "device": "Fake GPU", "elapsed_s": 0.1, "products": prods}))
elif cmd == "cluster":
    k = int(opt["--k"])
    counts = [ntiles // k + (1 if i < ntiles % k else 0) for i in range(k)]
    p = Path(out) / f"{stem}.labels.npy"
    np.save(p, np.zeros(ntiles, np.int8))
    prods.append(str(p))
    p = Path(out) / f"{stem}.cluster_map.tif"
    gdal.GetDriverByName("GTiff").Create(str(p), 8, 8, 1, gdal.GDT_Byte)
    prods.append(str(p))
    # hscl 0.1.0 printed the product paths before the JSON document.
    print(f"labels: {prods[0]}")
    print(f"map: {prods[1]}")
    print(json.dumps({"source": "fake:" + cube, "k": k, "ntiles": ntiles, "iters": 1, "inertia": 0.0, "counts": counts,
                      "device": "Fake GPU", "elapsed_s": 0.1}))
else:  # probe
    p = Path(out) / f"{stem}.probe_labels.npy"
    np.save(p, np.zeros(ntiles, np.int8))
    prods.append(str(p))
    p = Path(out) / f"{stem}.probe_map.tif"
    gdal.GetDriverByName("GTiff").Create(str(p), 8, 8, 1, gdal.GDT_Byte)
    prods.append(str(p))
    print(f"labels: {prods[0]}")
    print(f"map: {prods[1]}")
    doc = {"source": "fake:" + cube, "method": opt["--method"], "ntiles": ntiles, "nfit": ntiles,
           "nclass": 2, "agreement": 1.0,
           "per_class": [{"cls": 1, "n": ntiles, "correct": ntiles, "pred": ntiles, "agree": 1.0}],
           "device": "Fake GPU", "elapsed_s": 0.1, "products": prods}
    if "--old" in cube:  # The hscl 0.1.0 packages had no per-class agreement.
        del doc["per_class"]
    print(json.dumps(doc))
'''


def test_hyper_features_probe_denoise_through_fake_hscl(tmp_path, monkeypatch):
    """HyperSIGMA runs only through hscl: missing tool, missing weights (the
    enable line names 'hscl fetch'), the features/cluster/probe/denoise runs
    and products, the cache, the label-grid check, and a failing cube."""
    import os
    import sys
    from pathlib import Path

    import numpy as np

    from geovision import hypersigma, models

    monkeypatch.setattr(hypersigma, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("GEOVISION_HSCL", raising=False)
    monkeypatch.setattr(hypersigma, "which", lambda name: None)
    hypersigma._info.cache_clear()

    cube = tmp_path / "hyspec.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(cube), 128, 128, 4, gdal.GDT_Float32)
    ds.SetGeoTransform((600000.0, 0.03, 0, 6400000.0, 0, -0.03))
    ds = None
    labels = tmp_path / "cls.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(labels), 128, 128, 1, gdal.GDT_Byte)
    ds.SetGeoTransform((600000.0, 0.03, 0, 6400000.0, 0, -0.03))
    ds.GetRasterBand(1).WriteArray(np.full((128, 128), 1, np.uint8))
    ds = None

    out = models.hyper_probe(cube, labels)
    assert out["status"] == "unavailable" and out["reason"] == "hscl not found"
    assert "hscl fetch" in out["enable"]

    fake = tmp_path / "bin" / "hscl"
    fake.parent.mkdir()
    fake.write_text(FAKE_HSCL.replace("{python}", sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("GEOVISION_HSCL", str(fake))
    hypersigma._info.cache_clear()
    st = models.status()["hypersigma"]
    assert st["ready"] and st["device"]["name"] == "Fake GPU"

    # Missing weights: the reason names them, the enable line the fetcher.
    monkeypatch.setenv(
        "FAKE_HSCL_WEIGHTS",
        '{"spat": "missing", "spec": "missing", "denoise-gaussian": "missing", "denoise-complex": "present"}',
    )
    hypersigma._info.cache_clear()
    miss = hypersigma.features(cube)
    assert miss["status"] == "unavailable" and miss["reason"] == "hscl weights missing: spat, spec"
    assert "hscl fetch" in miss["enable"]
    dn = hypersigma.denoise(cube, bands="select:191")
    assert dn["status"] == "unavailable" and "denoise-gaussian" in dn["reason"]
    monkeypatch.delenv("FAKE_HSCL_WEIGHTS")
    hypersigma._info.cache_clear()

    f = hypersigma.features(cube, bands="window:400-1390")
    assert f["status"] == "ok" and f["ntiles"] == 4 and f["bands"] == 100
    assert all(Path(p).is_file() for p in f["products"]) and any(p.endswith(".dense.tif") for p in f["products"])
    assert hypersigma.features(cube, bands="window:400-1390")["cached"] is True
    runs = [c for c in fake.with_suffix(".calls").read_text().splitlines() if not c.startswith("info")]
    assert len(runs) == 1  # The second answer came from the cache.

    c = hypersigma.cluster(cube, k=4, bands="window:400-1390")
    assert c["status"] == "ok" and c["counts"] == [1, 1, 1, 1] and all(Path(p).is_file() for p in c["products"])
    assert hypersigma.cluster(cube, k=1)["error"].startswith("k must be")

    fc = hypersigma.features_clusters(cube, k=4, bands="window:400-1390")
    assert fc["status"] == "ok" and fc["tiles"] == 4 and fc["bands"] == 100
    assert fc["dense_map"].endswith(".dense.tif") and fc["clusters"]["counts"] == [1, 1, 1, 1]

    p = hypersigma.probe(cube, labels, bands="window:400-1390")
    assert p["status"] == "ok" and p["agreement"] == 1.0 and p["per_class"][0]["cls"] == 1
    assert hypersigma.probe(cube, labels, bands="window:400-1390")["cached"] is True
    assert hypersigma.probe(cube, labels, method="bogus")["status"] == "error"

    # A window: the labels are cropped to it before the run (same grid here).
    pw = hypersigma.probe(cube, labels, window=[32, 32, 64, 64])
    assert pw["status"] == "ok" and pw["ntiles"] == 1
    assert "--win 32 32 64 64" in fake.with_suffix(".calls").read_text().splitlines()[-1]
    assert "labels_win.tif" in fake.with_suffix(".calls").read_text().splitlines()[-1]

    # Labels off the cube's grid: refused, labels are read pixel-for-pixel.
    small = tmp_path / "cls64.tif"
    gdal.GetDriverByName("GTiff").Create(str(small), 64, 64, 1, gdal.GDT_Byte)
    perr = hypersigma.probe(cube, small)
    assert perr["status"] == "error" and "pixel-for-pixel" in perr["error"]

    d = hypersigma.denoise(cube, bands="select:191")
    assert d["status"] == "ok" and d["bands"] == 191 and Path(d["out"]).is_file()
    assert hypersigma.denoise(cube, bands="select:191")["cached"] is True
    assert hypersigma.denoise(cube, model="bogus")["status"] == "error"

    old = tmp_path / "x--old.tif"
    os.link(cube, old)
    po = hypersigma.probe(old, labels)
    assert po["status"] == "ok" and "per_class" not in po and "rebuild" in po["note"]
    assert "note" not in p

    bad = tmp_path / "x--fail.tif"
    os.link(cube, bad)
    e = hypersigma.features(bad)
    assert e["status"] == "error" and "could not be read" in e["error"]


def test_hyper_background_job(tmp_path, monkeypatch):
    """The features + clusters job: launching gives a job id and does not run
    twice, the worker body fills status.json, a cube hscl cannot read fails
    the job with hscl's message."""
    import os
    import sys

    from geovision import hypersigma

    monkeypatch.setattr(hypersigma, "CACHE_DIR", tmp_path / "cache")
    fake = tmp_path / "bin" / "hscl"
    fake.parent.mkdir()
    fake.write_text(FAKE_HSCL.replace("{python}", sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("GEOVISION_HSCL", str(fake))
    hypersigma._info.cache_clear()
    cube = tmp_path / "hyspec.tif"
    gdal.GetDriverByName("GTiff").Create(str(cube), 128, 128, 4, gdal.GDT_Float32)

    # launch_features spawns a detached worker; stub Popen to inspect it
    # (only around the launch: subprocess.run calls Popen too, and the worker
    # below must really run the fake hscl). The info cache is warmed first so
    # the launch itself reaches no subprocess call but the one it stubs.
    assert hypersigma.status()["ready"]
    spawned = []

    class _Popen:
        pid = os.getpid()  # Alive: the job stays "queued".

        def __init__(self, cmd, **kw):
            spawned.append(cmd)

    with monkeypatch.context() as mp:
        mp.setattr(hypersigma.subprocess, "Popen", _Popen)
        r = hypersigma.launch_features(str(cube), k=4, bands="window:400-1390")
        assert r["state"] == "queued" and r["job"]
        assert spawned and spawned[0][:3] == [sys.executable, "-m", "geovision.hypersigma"]
        assert hypersigma.status_job(r["job"])["state"] == "queued"
        r2 = hypersigma.launch_features(str(cube), k=4, bands="window:400-1390")
        assert r2["job"] == r["job"] and len(spawned) == 1  # Not launched twice.
    assert hypersigma.status_job("nope")["state"] == "unknown"

    # The worker body, in-process (as the detached one runs it).
    res = hypersigma.run_job(hypersigma.root() / "jobs" / r["job"])
    assert res["status"] == "ok" and res["tiles"] == 4 and res["clusters"]["counts"] == [1, 1, 1, 1]
    s = hypersigma.status_job(r["job"])
    assert s["state"] == "done" and s["result"]["tiles"] == 4

    bad = tmp_path / "x--fail.tif"
    os.link(cube, bad)
    with monkeypatch.context() as mp:
        mp.setattr(hypersigma.subprocess, "Popen", _Popen)
        r3 = hypersigma.launch_features(str(bad), k=4)
    hypersigma.run_job(hypersigma.root() / "jobs" / r3["job"])
    s3 = hypersigma.status_job(r3["job"])
    assert s3["state"] == "failed" and "could not be read" in s3["reason"]


FAKE_EDCL = r'''#!{python}
"""Fake edcl 0.1.0: info --json, and a JSON answer that echoes its arguments."""
import json, os, sys
from pathlib import Path

args = sys.argv[1:]
with open(Path(sys.argv[0]).with_suffix(".calls"), "a") as f:
    f.write(" ".join(args) + " offline=" + os.environ.get("EDCL_OFFLINE", "") + "\n")
if args[:1] == ["info"]:
    w = json.loads(os.environ.get("FAKE_EDCL_WEIGHTS", "{}"))
    print(json.dumps({"version": "0.1.0", "abi": 0, "models_dir": "/x", "weights": w}))
    sys.exit(0)
if "--no-download" not in args:
    sys.exit("edcl: refusing to run without --no-download in this test")
opt = {args[i]: args[i + 1] for i in range(len(args) - 1) if args[i].startswith("-")}
images = [args[i + 1] for i, a in enumerate(args) if a == "-i"]
if any("--fail" in p for p in images):
    sys.exit("edcl: kernel build failed on the selected device")
boxes = []
if opt["-t"] == "refer":
    boxes = [{"label": opt["-q"], "box": [10, 20, 30, 40], "oriented": False, "angle": 0, "image": 0,
              "pixels": [[6.4, 12.8], [19.2, 12.8], [19.2, 25.6], [6.4, 25.6]],
              "map": [[0, 0]] * 4, "lonlat": [[2.1, 48.8], [2.2, 48.8], [2.2, 48.7], [2.1, 48.7]]}]
answer = {"answer": f"{opt['-m']} {opt['-t']} {opt.get('-b', '-')} {opt.get('--norm', '-')} {len(images)}",
          "tokens": [1, 2], "prompt_tokens": 300, "reused_tokens": 0,
          "timings": {"vit": 1.0, "prefill": 2.0, "decode": 3.0, "tokens_per_s": 0.67},
          "device": "fake GPU", "profile": "igpu", "tiles": [7] * len(images), "boxes": boxes}
print(json.dumps(answer))
'''


def test_earthdial_through_fake_edcl(tmp_path, monkeypatch):
    """EarthDial runs only through edcl, always offline: missing tool or
    weights, variant choice from the normalisation, default RGB bands,
    boxes, change pairs, argument checks, the cache, and a failing run."""
    import json
    import os
    import sys

    from geovision import earthdial, models

    monkeypatch.setitem(sys.modules, "torch", None)  # Any import would raise.
    monkeypatch.setattr(earthdial, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv("GEOVISION_EDCL", raising=False)
    monkeypatch.setattr(earthdial, "which", lambda name: None)

    img = tmp_path / "scene.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(img), 64, 64, 4, gdal.GDT_Byte)
    ds.SetGeoTransform((600000, 2, 0, 6400000, 0, -2))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(2154)
    ds.SetProjection(srs.ExportToWkt())
    ds = None
    later = tmp_path / "later.tif"
    gdal.GetDriverByName("GTiff").CreateCopy(str(later), gdal.Open(str(img)))

    out = models.earthdial_ask(img)
    assert out["status"] == "unavailable" and out["reason"] == "edcl not found"

    fake = tmp_path / "bin" / "edcl"
    fake.parent.mkdir()
    fake.write_text(FAKE_EDCL.replace("{python}", sys.executable))
    fake.chmod(0o755)
    monkeypatch.setenv("GEOVISION_EDCL", str(fake))
    monkeypatch.setenv("FAKE_EDCL_WEIGHTS", json.dumps({"RGB-q8": "unconverted", "MS-q8": "missing"}))
    assert models.earthdial_ask(img)["reason"] == "no EarthDial weights converted"

    weights = {"RGB-q8": "present", "RGB-bf16": "present", "MS-q8": "missing", "Methane_UHI-q8": "missing"}
    monkeypatch.setenv("FAKE_EDCL_WEIGHTS", json.dumps(weights))
    st = models.status()["earthdial"]
    assert st["ready"] and st["version"] == "0.1.0" and st["variants"] == {"RGB": ["q8", "bf16"]}

    out = models.earthdial_ask(img)
    assert out["status"] == "ok" and out["model"] == "EarthDial RGB (q8, edcl 0.1.0)"
    assert out["answer"] == "RGB caption 1,2,3 - 1"  # Four bands: the first three as R, G, B.
    assert out["profile"] == "igpu" and out["cached"] is False and "boxes" not in out
    assert models.earthdial_ask(img)["cached"] is True
    calls = [c for c in fake.with_suffix(".calls").read_text().splitlines() if not c.startswith("info")]
    assert len(calls) == 1 and all(c.endswith("offline=1") for c in calls)

    found = models.earthdial_ask(img, task="refer", question="the airplane", bands=[3, 2, 1])
    assert found["answer"].startswith("RGB refer 3,2,1")
    assert found["boxes"][0]["label"] == "the airplane" and found["boxes"][0]["lonlat"][0] == [2.1, 48.8]

    pair = models.earthdial_ask(img, after=later, question="Which disaster occurred? Options: flood, none")
    assert pair["task"] == "changedet" and pair["answer"].endswith(" 2")
    assert "two images" in models.earthdial_ask(img, task="changedet", question="Which disaster?")["error"]
    nq = models.earthdial_ask(img, after=later)
    assert "needs a question" in nq["error"] and "closed question" in nq["hint"]
    assert "needs a question" in models.earthdial_ask(img, task="classify")["error"]
    assert "needs a question" in models.earthdial_ask(img, task="vqa")["error"]
    assert "unknown task" in models.earthdial_ask(img, task="poem")["error"]
    ms = models.earthdial_ask(img, norm="s2_l2a", bands=[1, 2, 3, 4])
    assert ms["status"] == "unavailable" and ms["reason"] == "EarthDial MS weights not converted"

    # Sensor token from the pixel size: 2 m keeps edcl's [hr_rgb_0.5], 10 m is Sentinel-2.
    assert earthdial.pixel_size_m(img) == 2.0 and earthdial.rgb_sensor(img, "caption") is None
    s2 = tmp_path / "s2.tif"
    ds = gdal.GetDriverByName("GTiff").CreateCopy(str(s2), gdal.Open(str(img)))
    ds.SetGeoTransform((600000, 10, 0, 6400000, 0, -10))
    ds = None
    assert models.earthdial_ask(s2)["sensor"] == "s2_rgb_10"
    assert "-s s2_rgb_10" in fake.with_suffix(".calls").read_text().splitlines()[-1]
    assert earthdial.rgb_sensor(s2, "changedet") is None  # Change pairs keep [hr_rgb_temp_0.5].

    bad = tmp_path / "x--fail.tif"
    os.link(img, bad)
    err = models.earthdial_ask(bad)
    assert err["status"] == "error" and "kernel build failed" in err["error"]


def test_geoclip_predict_through_fake_clipcl(tmp_path, monkeypatch):
    """GeoCLIP runs through python3-clipcl: a fake module answers the
    geolocation, the output keeps its shape, and the model is cached per
    process. torch and transformers stay blocked for the whole suite."""
    import sys
    import types

    from PIL import Image

    from geovision import models

    monkeypatch.setattr(models, "_CLIPCL_CACHE", {})

    calls = {}
    built = []

    class FakeModel:
        def __init__(self):
            built.append(1)

        def geolocate(self, img, top_k=5):
            calls["shape"] = tuple(img.shape)
            calls["top_k"] = top_k
            golden = [  # The Kauai goldens of tests/ref/golden, rounded.
                (22.197973251342773, -159.6219024658203, 0.07313380390405655),
                (22.178503036499023, -159.65005493164062, 0.07040779292583466),
                (22.175880432128906, -159.6542205810547, 0.0679362490773201),
            ]
            return golden[:top_k]

    fake = types.ModuleType("clipcl")
    fake.version = lambda: "0.0.0-fake"
    fake.models_present = lambda kind: (5, 0)
    fake.Context = types.SimpleNamespace
    fake.Model = lambda ctx, kind: FakeModel()
    monkeypatch.setitem(sys.modules, "clipcl", fake)

    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    r = models.geoclip_predict(img, top_k=2)
    assert r["status"] == "ok" and r["model"] == "GeoCLIP"
    assert r["candidates"][0] == {"lat": 22.19797, "lon": -159.6219, "p": 0.0731}
    assert len(r["candidates"]) == 2
    assert "GPS gallery" in r["caveat"]
    assert calls == {"shape": (48, 64, 3), "top_k": 2}

    r2 = models.geoclip_predict(img, top_k=1)  # The (Context, Model) is cached.
    assert len(r2["candidates"]) == 1 and len(built) == 1 and calls["top_k"] == 1


def test_streetclip_rank_through_fake_clipcl(tmp_path, monkeypatch):
    """StreetCLIP runs through python3-clipcl too: the labels come back
    ranked, the top 10 only, probabilities rounded to the fourth."""
    import sys
    import types

    from PIL import Image

    from geovision import models

    monkeypatch.setattr(models, "_CLIPCL_CACHE", {})

    class FakeModel:
        def rank(self, img, labels):
            return [(lab, 0.9 - 0.05 * i) for i, lab in enumerate(labels)]

    fake = types.ModuleType("clipcl")
    fake.version = lambda: "0.0.0-fake"
    fake.models_present = lambda kind: (3, 0)
    fake.Context = types.SimpleNamespace
    fake.Model = lambda ctx, kind: FakeModel()
    monkeypatch.setitem(sys.modules, "clipcl", fake)

    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    r = models.streetclip_rank(img, [f"label{i}" for i in range(15)])
    assert r["status"] == "ok" and r["model"] == "StreetCLIP"
    assert len(r["ranking"]) == 10
    assert r["ranking"][0] == {"label": "label0", "p": 0.9}
    assert r["ranking"][-1] == {"label": "label9", "p": 0.45}


def test_geolocate_prior_tool_ranks_labels_with_streetclip(tmp_path, monkeypatch):
    """The MCP tool reaches StreetCLIP: with labels it adds their ranking to
    GeoCLIP's guesses; without labels it calls GeoCLIP only."""
    import json
    import sys
    import types

    from PIL import Image

    from geovision import mcp_server, models

    monkeypatch.setattr(models, "_CLIPCL_CACHE", {})
    calls = []

    class FakeModel:
        def __init__(self, kind):
            self.kind = kind

        def geolocate(self, img, top_k):
            calls.append(self.kind)
            return [(43.5, 5.8, 0.4)][:top_k]

        def rank(self, img, labels):
            calls.append(self.kind)
            return [(lab, 0.5) for lab in labels]

    fake = types.ModuleType("clipcl")
    fake.version = lambda: "0.0.0-fake"
    fake.models_present = lambda kind: (3, 0)
    fake.Context = types.SimpleNamespace
    fake.Model = lambda ctx, kind: FakeModel(kind)
    monkeypatch.setitem(sys.modules, "clipcl", fake)

    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    r = json.loads(mcp_server.geolocate_prior(str(img), 1))
    assert r["status"] == "ok" and "streetclip" not in r and calls == ["geoclip"]
    r = json.loads(mcp_server.geolocate_prior(str(img), 1, ["France", "Spain"]))
    assert r["streetclip"]["model"] == "StreetCLIP"
    assert [x["label"] for x in r["streetclip"]["ranking"]] == ["France", "Spain"]
    assert calls == ["geoclip", "geoclip", "streetclip"]


def _fake_clip_ranker(monkeypatch, missing=0):
    """A fake clipcl whose models rank labels in the order given; returns the
    list of the kinds loaded."""
    import sys
    import types

    from geovision import models

    monkeypatch.setattr(models, "_CLIPCL_CACHE", {})
    loaded = []

    class FakeModel:
        def __init__(self, ctx, kind):
            loaded.append(kind)

        def rank(self, img, labels):
            assert img.shape == (48, 64, 3)
            return [(lab, 0.912345 - 0.05 * i) for i, lab in enumerate(labels)]

    fake = types.ModuleType("clipcl")
    fake.version = lambda: "0.0.0-fake"
    fake.models_present = lambda kind: (3 - missing, missing)
    fake.Context = types.SimpleNamespace
    fake.Model = FakeModel
    monkeypatch.setitem(sys.modules, "clipcl", fake)
    return loaded


def test_clip_rank_through_fake_clipcl(tmp_path, monkeypatch):
    """Plain CLIP ranks any descriptions: the top 10 only, probabilities
    rounded to the fourth, the model loaded once."""
    from PIL import Image

    from geovision import models

    loaded = _fake_clip_ranker(monkeypatch)
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    assert models.status()["clip"]["ready"] is True
    r = models.clip_rank(img, [f"label{i}" for i in range(15)])
    assert r["status"] == "ok" and r["model"] == "CLIP"
    assert [x["label"] for x in r["ranking"]] == [f"label{i}" for i in range(10)]
    assert r["ranking"][0] == {"label": "label0", "p": 0.9123}
    models.clip_rank(img, ["forest", "none of these"])
    assert loaded == ["clip"]


def test_rank_labels_tool_switches_model(tmp_path, monkeypatch):
    """rank_labels asks CLIP by default and StreetCLIP on request, and its
    schema tells the LLM the models, the label limit and the softmax rule."""
    import asyncio
    import json

    from PIL import Image

    from geovision import mcp_server

    loaded = _fake_clip_ranker(monkeypatch)
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    r = json.loads(mcp_server.rank_labels(str(img), ["harbour", "none of these"]))
    assert r["model"] == "CLIP" and r["ranking"][0]["label"] == "harbour" and loaded == ["clip"]
    r = json.loads(mcp_server.rank_labels(str(img), ["France", "Spain"], model="streetclip"))
    assert r["model"] == "StreetCLIP" and loaded == ["clip", "streetclip"]

    tool = next(t for t in asyncio.run(mcp_server.server.list_tools()) if t.name == "rank_labels")
    dumped = tool.model_dump(by_alias=True)
    props = dumped["inputSchema"]["properties"]
    assert props["model"]["enum"] == ["clip", "streetclip"] and props["model"]["default"] == "clip"
    assert props["labels"]["maxItems"] == 64
    assert "sum to 1" in tool.description and "none of these" in tool.description
    assert dumped["annotations"]["readOnlyHint"] is True


def test_clip_rank_unavailable(tmp_path, monkeypatch):
    """Without the weights, or without the module, the answer says what to
    run and no model loads."""
    import json
    import sys

    from PIL import Image

    from geovision import mcp_server, models

    loaded = _fake_clip_ranker(monkeypatch, missing=2)
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    r = models.clip_rank(img, ["a", "b"])
    assert r == {"status": "unavailable", "enable": models.status()["clip"]["enable"]}
    assert "clipcl fetch" in r["enable"]
    assert json.loads(mcp_server.rank_labels(str(img), ["a", "b"])) == r

    monkeypatch.setitem(sys.modules, "clipcl", None)  # Any import would raise.
    assert models.clip_rank(img, ["a", "b"])["status"] == "unavailable"
    assert loaded == []


def test_clipcl_functions_check_only_their_own_status(tmp_path, monkeypatch):
    """A clipcl call never pays for the checks of the other tools."""
    from PIL import Image

    from geovision import models

    _fake_clip_ranker(monkeypatch, missing=1)
    monkeypatch.setattr(models, "status", lambda: pytest.fail("status() probes every tool"))
    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48)).save(img)
    for r in (models.geoclip_predict(img), models.streetclip_rank(img, ["a"]), models.clip_rank(img, ["a"])):
        assert r["status"] == "unavailable" and "clipcl fetch" in r["enable"]


def test_photo_search_through_fake_clipcl(tmp_path, monkeypatch):
    """Photos are embedded once and found by text or by example; tiles are
    and blank files skipped, broken files counted, changes followed, vectors never returned."""
    import json
    import os
    import sys

    import numpy as np
    from PIL import Image

    from geovision import mcp_server, photosearch

    _fake_clip_ranker(monkeypatch)
    embedded = []

    class FakeModel:
        def __init__(self, ctx, kind):
            assert kind == "clip"

        def image_embed(self, img):
            embedded.append(1)
            v = np.zeros(768, np.float32)
            v[:3] = img[0, 0] / 10.0  # Not unit length, on purpose.
            return v

        def text_embed(self, texts):
            v = np.zeros((len(texts), 768), np.float32)
            for i, t in enumerate(texts):
                v[i, ["red", "green", "blue"].index(t)] = 7
            return v

    monkeypatch.setattr(sys.modules["clipcl"], "Model", FakeModel)
    monkeypatch.setattr(photosearch, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(photosearch, "_slot", lambda *a: None)
    root = tmp_path / "photos"
    monkeypatch.setenv("GEOVISION_PHOTO_ROOTS", str(root))
    (root / "z18").mkdir(parents=True)
    for name, colour in {"r.png": (250, 10, 0), "r2.png": (200, 60, 0), "g.png": (0, 250, 0), "z18/t.png": (255, 0, 0)}.items():
        Image.new("RGB", (8, 8), colour).save(root / name)
    (root / "broken.jpg").write_bytes(b"not a photo")
    (root / "empty.jpg").write_bytes(b"")
    (root / "zeros.jpg").write_bytes(bytes(5000))

    assert photosearch.search("red")["status"] == "empty"
    assert photosearch.build(max_seconds=-1)["status"] == "partial" and not embedded
    r = json.loads(mcp_server.photo_index_build())
    assert (r["status"], r["photos_total"], r["indexed"], r["unreadable"]) == ("complete", 4, 3, 1)
    assert r["blank_files_skipped"] == 2
    assert photosearch.build()["indexed"] == 0 and len(embedded) == 3  # Nothing changed.

    r = json.loads(mcp_server.find_photos(text="red", top_k=2))
    assert [os.path.basename(h["path"]) for h in r["hits"]] == ["r.png", "r2.png"]
    assert r["hits"][0]["cosine"] == pytest.approx(0.9992, abs=1e-4) and set(r["hits"][0]) == {"path", "cosine"}
    r = json.loads(mcp_server.find_photos(like=str(root / "r.png")))
    assert [os.path.basename(h["path"]) for h in r["hits"]] == ["r2.png", "g.png"]  # Not the example itself.
    with pytest.raises(ValueError):
        photosearch.search("red", root / "r.png")

    (root / "r.png").unlink()  # Deleted: not returned, then forgotten.
    assert photosearch.search("red")["hits"][0]["path"].endswith("r2.png")
    Image.new("RGB", (9, 9), (0, 0, 250)).save(root / "g.png")  # Changed: embedded again.
    assert photosearch.build()["indexed"] == 1
    r = photosearch.search("blue")
    assert r["photos_searched"] == 2 and r["hits"][0]["path"].endswith("g.png")

    monkeypatch.setattr(sys.modules["clipcl"], "models_present", lambda kind: (1, 2))
    assert photosearch.search("red")["status"] == photosearch.build()["status"] == "unavailable"


def test_geoclip_unavailable_without_clipcl(tmp_path, monkeypatch):
    """Without the weights (or without the module at all), the answer names
    the package to install and no model loads."""
    import sys
    import types

    from PIL import Image

    from geovision import models

    monkeypatch.setattr(models, "_CLIPCL_CACHE", {})

    fake = types.ModuleType("clipcl")
    fake.version = lambda: "0.0.0-fake"
    fake.models_present = lambda kind: (2, 3)  # Weights missing.
    fake.Context = types.SimpleNamespace
    fake.Model = lambda ctx, kind: pytest.fail("no model may load without weights")
    monkeypatch.setitem(sys.modules, "clipcl", fake)

    img = tmp_path / "photo.png"
    Image.new("RGB", (64, 48), (90, 120, 60)).save(img)

    st = models.status()["geoclip"]
    assert st["ready"] is False and "clipcl" in st["enable"]
    r = models.geoclip_predict(img)
    assert r["status"] == "unavailable" and r["enable"] == st["enable"]

    monkeypatch.setitem(sys.modules, "clipcl", None)  # Any import would raise.
    r = models.geoclip_predict(img)
    assert r["status"] == "unavailable" and "clipcl" in r["enable"]


def _chip_pair(tmp_path):
    """A 200x200 region of a textured scene, georeferenced at the truth, and
    the same region again with its own georeferencing 3 m east of it. Query and
    reference cover the same footprint (matchcl matches same sizes cell for
    cell), so the offset lives in the query's own georeferencing; a chip inside
    a larger scene is test_locate_roma_search_recovers_position."""
    from osgeo import gdal, osr
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(5)
    base = gaussian_filter(rng.random((800, 800)), 2)
    img = (255 * (base - base.min()) / np.ptp(base)).astype(np.uint8)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32631)
    chip = img[300:500, 250:450]

    def save(p, a, x0, y0):
        ds = gdal.GetDriverByName("GTiff").Create(str(p), a.shape[1], a.shape[0], 1, gdal.GDT_Byte)
        ds.SetGeoTransform((x0, 0.5, 0, y0, 0, -0.5))
        ds.SetProjection(srs.ExportToWkt())
        ds.GetRasterBand(1).WriteArray(a)
        ds = None

    save(tmp_path / "ref.tif", chip, 722000 + 250 * 0.5, 4825000 - 300 * 0.5)  # the truth.
    save(tmp_path / "q.tif", chip, 722000 + 250 * 0.5 + 3.0, 4825000 - 300 * 0.5)  # 3 m east of it.
    return tmp_path / "q.tif", tmp_path / "ref.tif"


def test_roma_pairs_through_fake_matchcl(tmp_path, monkeypatch):
    """RoMa matches come from matchcl on the OpenCL device: a fake module
    answers the match, the pairs keep their (n, 1, 2) float32 shape, the
    model loads once per process and the result caches by image content."""
    import sys
    import types

    from geovision import match, util

    monkeypatch.setattr(match, "_MATCHCL_CACHE", {})
    monkeypatch.setattr(util, "CACHE_DIR", tmp_path / "cache")

    calls = {"load": 0, "match": 0}

    class FakeMatches:
        def __init__(self, xa, ya, xb, yb):
            self.n = len(xa)
            self.xa, self.ya, self.xb, self.yb = xa, ya, xb, yb

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    class FakeMatcher:
        def match(self, a, b, num=0):
            calls["match"] += 1
            assert a.dtype == np.uint8 and a.ndim == 2 and b.ndim == 2
            assert num == 7
            k = np.arange(7, dtype=np.float64)
            return FakeMatches(k, k * 2, k + 0.5, k * 2 - 1)

    class FakeContext:
        def __init__(self, **kw):
            assert kw.get("verbose") == 0  # silent inside the server process

        def load(self, name):
            calls["load"] += 1
            assert name == "roma"
            return FakeMatcher()

    fake = types.ModuleType("matchcl")
    fake.Error = type("Error", (Exception,), {})
    fake.Context = FakeContext
    fake.weights_status = lambda matcher: [types.SimpleNamespace(state="present", path=f"~/models/{matcher}/w.bin")]
    monkeypatch.setitem(sys.modules, "matchcl", fake)

    q = np.random.default_rng(0).integers(0, 256, (48, 64), dtype=np.uint8)
    r = np.random.default_rng(1).integers(0, 256, (48, 64), dtype=np.uint8)

    src, dst, n = match._roma_pairs(q, r, n=7)
    assert n == 7 and src.shape == (7, 1, 2) and dst.shape == (7, 1, 2)
    assert src.dtype == np.float32 and dst.dtype == np.float32
    np.testing.assert_array_equal(src[:, 0, 0], np.arange(7, dtype=np.float32))
    np.testing.assert_array_equal(dst[:, 0, 1], (np.arange(7) * 2 - 1).astype(np.float32))

    src2, dst2, n2 = match._roma_pairs(q, r, n=7)  # Content cache hit: no new run.
    assert n2 == 7 and calls == {"load": 1, "match": 1}
    np.testing.assert_array_equal(src, src2)


def _stub_matchcl(monkeypatch, tmp_path, calls, pin_run=0):
    """A matchcl stub whose matcher answers match() and search() with nine
    shifted points, counting loads and runs in calls. pin_run makes the nth run
    fail the way matchcl does when the cached matcher's geometry is the wrong
    one ('load the matcher again'), so the reload path can be watched."""
    import sys
    import types

    from geovision import match, util

    monkeypatch.setattr(match, "_MATCHCL_CACHE", {})
    monkeypatch.setattr(util, "CACHE_DIR", tmp_path / "cache")
    error = type("Error", (Exception,), {})

    class Result:
        def __init__(self):
            k = np.arange(9, dtype=np.float64)
            self.n = 9
            self.xa, self.ya, self.xb, self.yb = k, k * 2, k + 3, k * 2 + 1
            self.cost = ((8 - k) / 8).astype(np.float32)  # The last point is the best.

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Model:
        def match(self, a, b, num=0):
            calls["match"] += 1
            return self._run(num)

        def search(self, a, b, num=0):
            calls["search"] += 1
            return self._run(num)

        def _run(self, num):
            assert num == 5
            if calls["match"] + calls["search"] == pin_run:
                raise error(
                    -8,
                    "matcher <roma> runs at 512 x 512 cells, fixed by its first run; "
                    "this run needs 256 x 256: load the matcher again to change the tile size",
                )
            return Result()

    class Context:
        def __init__(self, **kw):
            assert kw.get("verbose") == 0

        def load(self, name):
            calls["load"] += 1
            assert name == "roma"
            return Model()

    fake = types.ModuleType("matchcl")
    fake.Error = error
    fake.Context = Context
    fake.weights_status = lambda matcher: [types.SimpleNamespace(state="present", path=f"~/models/{matcher}/w.bin")]
    monkeypatch.setitem(sys.modules, "matchcl", fake)


def test_roma_pairs_searches_a_smaller_query(tmp_path, monkeypatch):
    """A query smaller than the reference goes through matchcl's global search
    instead of failing, and the merged matches of all the windows are thinned to
    the n best by cost. The content cache answers the second call."""
    from geovision import match

    calls = {"load": 0, "match": 0, "search": 0}
    _stub_matchcl(monkeypatch, tmp_path, calls)
    q = np.random.default_rng(0).integers(0, 256, (48, 64), dtype=np.uint8)
    r = np.random.default_rng(1).integers(0, 256, (96, 128), dtype=np.uint8)

    src, dst, n = match._roma_pairs(q, r, n=5)
    assert calls == {"load": 1, "match": 0, "search": 1}  # search, not match.
    assert n == 5 and src.shape == (5, 1, 2) and src.dtype == np.float32
    best = np.arange(8, 3, -1, dtype=np.float32)  # cost (8 - k) / 8: points 8 down to 4.
    np.testing.assert_array_equal(src[:, 0, 0], best)
    np.testing.assert_array_equal(dst[:, 0, 0], best + 3)
    np.testing.assert_array_equal(dst[:, 0, 1], best * 2 + 1)

    src2, _, n2 = match._roma_pairs(q, r, n=5)  # Content cache hit: no new run.
    assert n2 == 5 and calls == {"load": 1, "match": 0, "search": 1}
    np.testing.assert_array_equal(src, src2)


def test_roma_cache_says_so_and_can_be_turned_off(tmp_path, monkeypatch):
    """A cached pair answers without touching the device, and the caller is told:
    hit['from_cache'], which locate() copies into its result. GEOVISION_ROMA_CACHE=0
    runs the matcher again and leaves the cache alone - what bench/search_golden.py
    --fresh now uses to time a run instead of a disk read."""
    from geovision import match

    calls = {"load": 0, "match": 0, "search": 0}
    _stub_matchcl(monkeypatch, tmp_path, calls)
    q = np.random.default_rng(0).integers(0, 256, (48, 64), dtype=np.uint8)
    r = np.random.default_rng(1).integers(0, 256, (48, 64), dtype=np.uint8)

    hit: dict = {}
    match._roma_pairs(q, r, n=5, hit=hit)
    assert hit == {"from_cache": False} and calls["match"] == 1
    match._roma_pairs(q, r, n=5, hit=hit)
    assert hit == {"from_cache": True} and calls == {"load": 1, "match": 1, "search": 0}

    monkeypatch.setenv("GEOVISION_ROMA_CACHE", "0")
    match._roma_pairs(q, r, n=5, hit=hit)
    assert hit == {"from_cache": False} and calls["match"] == 2
    assert len(list((tmp_path / "cache" / "roma").glob("*.npz"))) == 1  # Wrote nothing.


def test_roma_pairs_refuses_an_impossible_search(tmp_path, monkeypatch):
    """The search needs the reference to cover the query and pays one run per
    window: a query bigger than the reference, and a reference needing more
    windows than the budget, both answer with the narrowing advice, before any
    model loads."""
    from geovision import match

    calls = {"load": 0, "match": 0, "search": 0}
    _stub_matchcl(monkeypatch, tmp_path, calls)
    q = np.zeros((48, 64), np.uint8)  # 48 rows, 64 columns.

    with pytest.raises(RuntimeError, match="must cover the query"):
        match._roma_pairs(np.zeros((96, 128), np.uint8), q, n=5)
    wide = np.zeros((48 * 9, 64 * 4), np.uint8)  # 4 window columns, 9 rows: 36 of them.
    with pytest.raises(RuntimeError, match="ref_window_lonlat"):
        match._roma_pairs(q, wide, n=5)
    assert calls == {"load": 0, "match": 0, "search": 0}


def test_roma_pairs_reloads_the_matcher_for_another_size(tmp_path, monkeypatch):
    """A matcher keeps the geometry its first run fixed, so a process that
    locates queries of several sizes must drop the cached matcher when the
    library asks to load it again: here it does, once, and the retry answers."""
    from geovision import match

    calls = {"load": 0, "match": 0, "search": 0}
    _stub_matchcl(monkeypatch, tmp_path, calls, pin_run=2)
    a = np.random.default_rng(0).integers(0, 256, (48, 64), dtype=np.uint8)
    b = np.random.default_rng(1).integers(0, 256, (48, 64), dtype=np.uint8)
    c = np.random.default_rng(2).integers(0, 256, (96, 128), dtype=np.uint8)

    assert match._roma_pairs(a, b, n=5)[2] == 5  # Same size: a plain match.
    assert match._roma_pairs(a, c, n=5)[2] == 5  # Search: the pin, then the reload.
    assert calls == {"load": 2, "match": 1, "search": 2}


def _need_matchcl():
    """Skip unless the matchcl module, its library and the RoMa weights are
    there: geovision never fetches them."""
    import importlib.util

    if importlib.util.find_spec("matchcl") is None:
        pytest.skip("python3-matchcl not installed")
    try:
        import matchcl
    except Exception:  # The module needs its shared library.
        pytest.skip("matchcl library unavailable")
    if any(w.state != "present" for w in matchcl.weights_status("roma")):
        pytest.skip("roma weights missing")


def test_locate_roma_unavailable_is_reported(tmp_path, monkeypatch):
    """Without the matchcl weights, or without the module, method='roma'
    reports the failure and the advice instead of raising."""
    import sys
    import types

    from geovision import match

    monkeypatch.setattr(match, "_MATCHCL_CACHE", {})
    q, ref = _chip_pair(tmp_path)

    fake = types.ModuleType("matchcl")
    fake.Error = type("Error", (Exception,), {})
    fake.weights_status = lambda matcher: [types.SimpleNamespace(state="missing", path="~/models/roma/roma_outdoor.pth")]
    fake.Context = lambda **kw: pytest.fail("no context may load without the weights")
    monkeypatch.setitem(sys.modules, "matchcl", fake)

    r = match.locate(q, ref, max_px=200, method="roma")
    assert r["status"] == "failed" and r["matcher"] == "roma"
    assert "weights missing" in r["reason"] and "matchcl fetch roma" in r["reason"]

    monkeypatch.setitem(sys.modules, "matchcl", None)  # Any import would raise.
    r = match.locate(q, ref, max_px=200, method="roma")
    assert r["status"] == "failed" and r["matcher"] == "roma"
    assert "matchcl" in r["enable"]  # Install advice for the absent module.


def test_locate_roma_recovers_offset(tmp_path, monkeypatch):
    """A region matched with itself at two geolocations, through RoMa and
    matchcl: the homography pins it, and the query's own georeferencing 3 m
    east of the truth is reported. Skips without the matchcl module or its
    weights."""
    from geovision import match, util

    _need_matchcl()
    monkeypatch.setattr(match, "_MATCHCL_CACHE", {})
    monkeypatch.setattr(util, "CACHE_DIR", tmp_path / "cache")
    q, ref = _chip_pair(tmp_path)

    r = match.locate(q, ref, max_px=800, method="roma")
    assert r["status"] == "ok", r
    assert r["matcher"] == "roma" and r["inliers"] > 12
    assert abs(r["own_georef_offset_m"] - 3.0) < 0.6
    assert r["from_cache"] is False  # The device really ran.

    again = match.locate(q, ref, max_px=800, method="roma")
    assert again["from_cache"] is True and again["inliers"] == r["inliers"]


def test_locate_roma_search_recovers_position(tmp_path, monkeypatch):
    """The chip's own georeferencing is the truth and the reference covers more
    than the chip: matchcl searches the chip inside the scene, the homography
    pins it and the reported footprint sits where the truth says. The scene is
    as tall as the chip and wider, so the plan is two windows: about 20 s of
    RoMa. A two-axis plan, the shift-back and the dedup radius are the
    library's own tests (matching_opencl tests/search_check.c)."""
    from scipy.ndimage import gaussian_filter

    from geovision import match, util
    from geovision.raster import open_raster, pixel_to_lonlat
    from geovision.util import haversine_m

    _need_matchcl()
    monkeypatch.setattr(match, "_MATCHCL_CACHE", {})
    monkeypatch.setattr(util, "CACHE_DIR", tmp_path / "cache")

    rng = np.random.default_rng(5)
    base = gaussian_filter(rng.random((800, 800)), 2)
    img = (255 * (base - base.min()) / np.ptp(base)).astype(np.uint8)
    # Both files on one grid: image column c at 722000 + 0.5 c, row r at
    # 4825000 - 0.5 r. The chip sits at columns 50..250 of the scene.
    scene = img[300:500, 200:460]  # 200 x 260: wider than the chip, as tall.
    chip = img[300:500, 250:450]  # 200 x 200.
    ref = _geotiff(tmp_path / "scene.tif", scene[None], origin=(722100.0, 4824850.0), px=0.5, dtype=gdal.GDT_Byte)
    q = _geotiff(tmp_path / "chip.tif", chip[None], origin=(722125.0, 4824850.0), px=0.5, dtype=gdal.GDT_Byte)

    truth = pixel_to_lonlat(open_raster(ref), 150, 100)  # The chip's centre in the scene.
    r = match.locate(q, ref, method="roma")
    assert r["status"] == "ok", r
    assert r["matcher"] == "roma" and r["inliers"] > 12
    got = tuple(r["centre_lonlat"])
    assert haversine_m(truth[1], truth[0], got[1], got[0]) < 2.0, (truth, got)
    assert r["own_georef_offset_m"] < 2.0 and r["plausible"] is True
