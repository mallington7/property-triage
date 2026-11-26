"""Validate and normalise uploaded photos.

Every upload is decoded with Pillow (so a renamed .exe or a truncated file is rejected, whatever
its extension or Content-Type claims), re-encoded as JPEG (which drops EXIF, including GPS
location), and downscaled so the long edge is at most MAX_EDGE px - larger images cost more
tokens without helping the model.
"""
import io

from PIL import Image, ImageOps, UnidentifiedImageError

from schemas import ALLOWED_IMAGE_FORMATS, MAX_PHOTO_BYTES, MAX_PHOTOS

MAX_EDGE = 1568
MIN_EDGE = 200
Image.MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard


class PhotoError(ValueError):
    pass


def process_upload(file_storage, idx):
    name = (file_storage.filename or f"photo-{idx}")[:120]
    raw = file_storage.read(MAX_PHOTO_BYTES + 1)
    if not raw:
        raise PhotoError(f"{name}: the file is empty.")
    if len(raw) > MAX_PHOTO_BYTES:
        raise PhotoError(f"{name}: larger than {MAX_PHOTO_BYTES // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(raw))
        fmt = img.format
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise PhotoError(f"{name}: not a readable image.") from None
    if fmt not in ALLOWED_IMAGE_FORMATS:
        raise PhotoError(f"{name}: {fmt or 'unknown'} images are not supported (use JPEG, PNG or WebP).")
    if min(img.size) < MIN_EDGE:
        raise PhotoError(f"{name}: too small ({img.width}x{img.height}); at least {MIN_EDGE}px per side.")

    img = ImageOps.exif_transpose(img)  # honour camera rotation before EXIF is dropped
    if img.mode not in ("RGB", "L"):
        background = Image.new("RGB", img.size, "white")
        background.paste(img.convert("RGBA"), mask=img.convert("RGBA").split()[-1])
        img = background
    img.thumbnail((MAX_EDGE, MAX_EDGE))
    out = io.BytesIO()
    img.convert("RGB").save(out, "JPEG", quality=85, optimize=True)
    data = out.getvalue()
    return {
        "idx": idx,
        "data": data,
        "content_type": "image/jpeg",
        "width": img.width,
        "height": img.height,
        "bytes": len(data),
        "original_name": name,
    }


def process_uploads(files):
    files = [f for f in files if f and f.filename]
    if len(files) > MAX_PHOTOS:
        raise PhotoError(f"At most {MAX_PHOTOS} photos per submission.")
    return [process_upload(f, i) for i, f in enumerate(files, start=1)]
