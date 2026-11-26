"""Test setup: mock model, throwaway database, no network.

Run from the project folder:  python -m pytest -q
"""
import io
import os
import sys
import tempfile
import urllib.error

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

_TMP = tempfile.mkdtemp(prefix="triage-tests-")
os.environ.update({
    "TRIAGE_MODE": "mock",                  # scripted model + offline hashing embedder
    "DB_PATH": os.path.join(_TMP, "test.db"),
    "AWS_EC2_METADATA_DISABLED": "true",
    "AWS_ACCESS_KEY_ID": "test", "AWS_SECRET_ACCESS_KEY": "test", "AWS_DEFAULT_REGION": "us-east-1",
})
os.environ.pop("S3_BUCKET", None)

from PIL import Image  # noqa: E402

import db  # noqa: E402
import tools  # noqa: E402

db.init_db()


# --------------------------------------------------------------------------
# Fake external APIs for check_flood_risk
# --------------------------------------------------------------------------
POSTCODES = {
    "LS61AA": {"postcode": "LS6 1AA", "country": "England", "admin_district": "Leeds", "latitude": 53.8, "longitude": -1.5},
    "BD133SD": {"postcode": "BD13 3SD", "country": "England", "admin_district": "Bradford", "latitude": 53.7, "longitude": -1.8},
    "EH11YZ": {"postcode": "EH1 1YZ", "country": "Scotland", "admin_district": "Edinburgh", "latitude": 55.9, "longitude": -3.1},
}
FLOOD_AREAS = {  # by latitude
    53.8: [{"fwdCode": "122FWF100", "label": "River Aire at Kirkstall"}, {"fwdCode": "123WAF961", "label": "Aire catchment"}],
    53.7: [],
}


def fake_get_json(url):
    if "postcodes.io" in url:
        key = url.rsplit("/", 1)[-1].upper()
        if key not in POSTCODES:
            raise urllib.error.HTTPError(url, 404, "Not found", None, None)
        return {"result": POSTCODES[key]}
    if "floodAreas" in url:
        lat = float(url.split("lat=")[1].split("&")[0])
        return {"items": FLOOD_AREAS.get(lat, [])}
    if "/floods" in url:
        return {"items": []}
    raise AssertionError(f"unexpected URL in test: {url}")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(tools, "_get_json", fake_get_json)


# --------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------
def make_image(fmt="JPEG", size=(800, 600), mode="RGB", exif=None):
    img = Image.new(mode, size, (120, 140, 160) if mode == "RGB" else (120, 140, 160, 128))
    buf = io.BytesIO()
    kwargs = {"exif": exif} if exif is not None else {}
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


@pytest.fixture
def jpeg_bytes():
    return make_image()
