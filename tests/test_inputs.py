"""Input validation: form fields and uploaded photos."""
import io

import pytest
from PIL import Image
from pydantic import ValidationError
from werkzeug.datastructures import FileStorage

from conftest import make_image
from photos import MAX_EDGE, PhotoError, process_upload, process_uploads
from schemas import MAX_PHOTOS, SubmissionInput

DESC = "Two-bed terraced house with a gas combi boiler and a small yard."


def fs(data, name="p.jpg"):
    return FileStorage(stream=io.BytesIO(data), filename=name)


# ---- form fields ---------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [("ls61aa", "LS6 1AA"), (" sw1a  1aa ", "SW1A 1AA"), ("M1 1AE", "M1 1AE"), ("", None), (None, None)])
def test_postcode_is_normalised(raw, expected):
    assert SubmissionInput(address="1 High St", postcode=raw, description=DESC).postcode == expected


@pytest.mark.parametrize("bad", ["NOPE", "12345", "SW1A", "ZZZZ ZZZ"])
def test_invalid_postcode_rejected(bad):
    with pytest.raises(ValidationError):
        SubmissionInput(address="1 High St", postcode=bad, description=DESC)


def test_description_too_short_rejected():
    with pytest.raises(ValidationError) as exc:
        SubmissionInput(address="1 High St", description="short")
    assert exc.value.errors()[0]["loc"] == ("description",)


def test_whitespace_only_fields_rejected():
    with pytest.raises(ValidationError):
        SubmissionInput(address="   ", description=" " * 50)


# ---- photos --------------------------------------------------------------
def test_jpeg_accepted_and_reencoded(jpeg_bytes):
    out = process_upload(fs(jpeg_bytes), 1)
    assert out["content_type"] == "image/jpeg" and out["width"] == 800


def test_exif_including_gps_is_stripped():
    exif = Image.Exif()
    exif[0x010F] = "PhoneMaker"          # Make
    exif[0x8825] = {2: (51, 30, 0)}      # GPS IFD
    out = process_upload(fs(make_image(exif=exif.tobytes())), 1)
    assert not Image.open(io.BytesIO(out["data"])).getexif()


def test_large_image_downscaled():
    out = process_upload(fs(make_image(size=(4000, 3000))), 1)
    assert max(out["width"], out["height"]) == MAX_EDGE


def test_png_with_transparency_converted():
    out = process_upload(fs(make_image("PNG", mode="RGBA"), "a.png"), 1)
    assert Image.open(io.BytesIO(out["data"])).mode == "RGB"


def test_non_image_rejected_even_with_jpg_name():
    with pytest.raises(PhotoError, match="not a readable image"):
        process_upload(fs(b"MZ\x90\x00 this is not an image" * 20, "virus.jpg"), 1)


def test_tiny_image_rejected():
    with pytest.raises(PhotoError, match="too small"):
        process_upload(fs(make_image(size=(100, 100))), 1)


def test_unsupported_format_rejected():
    with pytest.raises(PhotoError, match="not supported"):
        process_upload(fs(make_image("BMP"), "a.bmp"), 1)


def test_empty_file_rejected():
    with pytest.raises(PhotoError, match="empty"):
        process_upload(fs(b""), 1)


def test_too_many_photos_rejected(jpeg_bytes):
    with pytest.raises(PhotoError, match="At most"):
        process_uploads([fs(jpeg_bytes, f"{i}.jpg") for i in range(MAX_PHOTOS + 1)])
