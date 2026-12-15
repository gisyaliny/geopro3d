"""Self-check for panorama rendering in geopro3d.photos. Run: python tests/test_photos.py"""
import math

import numpy as np
from PIL import Image

from geopro3d.photos import Facade, Photo, pano_view


def test_pano_view_aims_at_the_wall():
    # synthetic equirectangular panorama whose pixels encode their own direction:
    # R = image column (azimuth), G = image row (elevation); heading of the centre column = 100 deg
    W, H = 3600, 1800
    col = np.tile(np.arange(W) * 255 // (W - 1), (H, 1))
    row = np.tile((np.arange(H) * 255 // (H - 1))[:, None], (1, W))
    img = Image.fromarray(np.stack([col, row, np.zeros_like(col)], -1).astype("uint8"))
    ph = Photo("p", 0.0, 0.0, 100.0, 360.0, False, "", 3.0, "", "", "", pano=True)
    # wall 10 m north-east of the camera, 8 m wide, perpendicular to the 45 deg bearing
    c, t = np.array([7.071, 7.071]), np.array([0.7071, -0.7071])
    f = Facade("f", "l", c - 4 * t, c + 4 * t, base_z=0.0, eave_z=9.0, floors=3)
    out, info = pano_view(img, ph, f, max_side=400)
    assert abs(info["yaw"] - 45.0) < 0.5, info
    a = np.asarray(out).astype(float)
    h, w, _ = a.shape
    centre_az = a[h // 2, w // 2, 0] / 255 * 360 - 180 + 100        # column -> azimuth
    assert abs(centre_az - 45.0) < 1.0, centre_az
    centre_el = 90 - a[h // 2, w // 2, 1] / 255 * 180               # row -> elevation
    assert abs(centre_el - info["pitch"]) < 1.0, (centre_el, info)
    top_el = 90 - a[0, w // 2, 1] / 255 * 180                       # top edge sees above the roof edge
    roof_el = math.degrees(math.atan2(9.0 + 1.5 - 2.5, 10.0))
    assert top_el > roof_el, (top_el, roof_el)


if __name__ == "__main__":
    test_pano_view_aims_at_the_wall()
    print("ok test_pano_view_aims_at_the_wall")
