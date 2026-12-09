"""
tests/test_grayscale_photos.py — a grayscale photo must be indexed.

`_vips_to_pil()` converted a non-3-band image with
`extract_band(0, n=3)`. That call only works when the image HAS three
bands to extract from. On a 1-band (grayscale) JPEG it raises
"bad extract band", which propagated out of the thumbnail step and
aborted the photo: the point was never upserted, so the photo was
silently MISSING from the collection — no error the operator would
notice, just a smaller index.

Measured on the oracle's Open Images corpus: 4 of the first 400
photos are 1-band, so ~1% of the corpus — roughly 2,520 of 252,029
photos — would have been dropped.

The conversion for grayscale is to DUPLICATE the single band into
three (R, G and B carry the same values), not to extract three bands
that do not exist.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from indexer.thumbnails import _use_pyvips, _vips_to_pil

pyvips = pytest.importorskip("pyvips", reason="the libvips path is what carries the bug")

pytestmark = pytest.mark.skipif(
    not _use_pyvips(),
    reason="the unit suite forces the PIL path; the libvips path carries the bug",
)


def _write_jpeg(path: Path, mode: str, color) -> Path:
    img = Image.new(mode, (128, 96), color=color)
    img.save(path, "JPEG")
    return path


class TestGrayscaleConversion:
    """The libvips -> PIL conversion handles every band count."""

    def test_single_band_image_converts_to_rgb(self):
        """A 1-band image becomes a 3-band RGB image."""
        src = pyvips.Image.black(64, 64).copy()
        src = src + [128]  # a mid-grey, non-zero value
        assert src.bands == 1

        out = _vips_to_pil(src)

        assert out.mode == "RGB"
        assert out.size == (64, 64)

    def test_single_band_preserves_the_pixel_values(self):
        """Duplicating the band keeps the luminance — not a black frame."""
        src = (pyvips.Image.black(16, 16) + [200]).cast("uchar")

        out = _vips_to_pil(src)

        r, g, b = out.getpixel((0, 0))
        assert r == g == b == 200

    def test_the_conversion_does_not_raise(self):
        """The old code raised here; the regression is the raise itself."""
        src = (pyvips.Image.black(32, 32) + [64]).cast("uchar")

        # No exception. `extract_band(0, n=3)` on this image raised
        # "unable to call extract_band: bad extract band".
        _vips_to_pil(src)

    def test_three_band_image_still_works(self):
        """The normal RGB path is unchanged."""
        r = (pyvips.Image.black(32, 32) + [10]).cast("uchar")
        g = (pyvips.Image.black(32, 32) + [20]).cast("uchar")
        b = (pyvips.Image.black(32, 32) + [30]).cast("uchar")
        src = r.bandjoin([g, b])
        assert src.bands == 3

        out = _vips_to_pil(src)

        assert out.mode == "RGB"
        assert out.getpixel((0, 0)) == (10, 20, 30)


class TestGrayscalePhotoEndToEnd:
    """The real path: a grayscale JPEG on disk must produce a thumbnail."""

    def test_a_real_grayscale_jpeg_decodes(self, tmp_path):
        """A mode-'L' JPEG is the 1-band case that used to abort."""
        path = _write_jpeg(tmp_path / "grey.jpg", "L", 128)

        src = pyvips.Image.new_from_file(str(path))
        assert src.bands == 1, "the fixture must actually be grayscale"

        # This is the call that raised "bad extract band".
        out = _vips_to_pil(src)
        assert out.mode == "RGB"
        assert out.size == (128, 96)

    def test_a_real_rgb_jpeg_is_unaffected(self, tmp_path):
        """The 3-band case still converts normally."""
        path = _write_jpeg(tmp_path / "colour.jpg", "RGB", (10, 20, 30))

        src = pyvips.Image.new_from_file(str(path))
        assert src.bands == 3

        out = _vips_to_pil(src)
        assert out.mode == "RGB"
