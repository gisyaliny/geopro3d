"""Self-check for panorama pose recovery from the skyline. Run: python tests/test_pano_pose.py"""
import numpy as np
from PIL import Image
from rasterio.transform import from_origin

from geopro3d.photos import Photo, _predict, align_pano, dsm_skyline, image_skyline

# a street canyon running north-south: 6 m wide street, 14 m walls on the west, 9 m on the east,
# one 25 m tower on the east side; ground at 0
RES = 0.5
dsm = np.zeros((400, 400), np.float32)            # 200 x 200 m, origin top-left at (0, 200)
dsm[:, :194] = 14.0                               # x < 97
dsm[:, 206:] = 9.0                                # x > 103
dsm[180:220, 206:240] = 25.0                      # tower, y 90..110, x 103..120
T = from_origin(0.0, 200.0, RES, RES)
ground = lambda xy: np.zeros(len(xy))


def _render(true_heading, A, a0, cam_h, x=100.0, y=95.0, w=1440):
    """Equirectangular image: blue above the true skyline, grey below."""
    world = dsm_skyline(dsm, T, x, y, cam_h)
    sky_el = _predict(world, true_heading, A, a0, w)
    rows = np.arange(w // 2)
    el = 90.0 - (rows + 0.5) * 180.0 / (w // 2)
    img = np.where((el[:, None] > sky_el[None, :])[..., None], [90, 140, 220], [120, 115, 110]).astype(np.uint8)
    return Image.fromarray(img)


def test_level_panorama_heading_is_recovered():
    img = _render(true_heading=40.0, A=0.0, a0=0.0, cam_h=2.2)
    ph = Photo("t", 100.0, 95.0, 40.0 - 25.0, 360, False, "", None, "", "", "", pano=True)   # 25 deg compass error
    pose = align_pano(img, ph, dsm, T, ground)
    assert pose["ok"], pose
    assert abs(((ph.azimuth - 40.0 + 180) % 360) - 180) <= 1.0, pose
    assert pose["tilt_deg"] <= 2.0, pose


def test_tilted_panorama_is_recovered():
    img = _render(true_heading=200.0, A=12.0, a0=60.0, cam_h=1.7)
    ph = Photo("t", 100.0, 95.0, 200.0 + 40.0, 360, False, "", None, "", "", "", pano=True)
    pose = align_pano(img, ph, dsm, T, ground)
    assert pose["ok"], pose
    assert abs(((ph.azimuth - 200.0 + 180) % 360) - 180) <= 1.5, pose
    assert abs(pose["tilt_deg"] - 12.0) <= 2.5, pose
    # camera height is not identifiable from the skyline (see align_pano); not asserted


def test_bare_tree_in_lidar_is_tolerated_with_a_vegetation_free_surface():
    # LiDAR (leaf-on) has a 20 m crown across the east wall that the (winter) photo does not show
    leafy = dsm.copy()
    leafy[150:200, 206:260] = 20.0                     # y 100..125, x 103..130
    img = _render(true_heading=40.0, A=0.0, a0=0.0, cam_h=2.0)
    ph = Photo("t", 100.0, 95.0, 40.0 - 10.0, 360, False, "", None, "", "", "", pano=True)
    pose = align_pano(img, ph, leafy, T, ground, dsm_low=dsm)
    assert pose["ok"] and pose["residual_p75"] < 1.5, pose
    assert abs(((ph.azimuth - 40.0 + 180) % 360) - 180) <= 1.5, pose


def test_all_tree_skyline_cannot_confirm_a_pose():
    # every wall is a tree crown in the LiDAR and absent without vegetation: any heading "fits" the band
    trees, bare = np.where(dsm > 0, 18.0, 0.0).astype(np.float32), np.zeros_like(dsm)
    img = _render(true_heading=40.0, A=0.0, a0=0.0, cam_h=2.0)
    ph = Photo("t", 100.0, 95.0, 0.0, 360, False, "", None, "", "", "", pano=True)
    pose = align_pano(img, ph, trees, T, ground, dsm_low=bare)
    assert not pose["ok"] and pose["firm_cols"] < 0.3 and ph.azimuth == 0.0, pose


def test_wrong_place_is_rejected():
    img = _render(true_heading=0.0, A=0.0, a0=0.0, cam_h=2.2, w=1440)
    flat = Image.fromarray(np.where((np.arange(720) < 300)[:, None, None], [90, 140, 220], [120, 115, 110]).astype(np.uint8)
                           .repeat(1440, axis=1))     # a skyline that no position in the canyon produces
    ph = Photo("t", 100.0, 95.0, 0.0, 360, False, "", None, "", "", "", pano=True)
    pose = align_pano(flat, ph, dsm, T, ground)
    assert not pose["ok"] and ph.azimuth == 0.0, pose
    assert np.isfinite(image_skyline(img)).mean() > 0.9


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
