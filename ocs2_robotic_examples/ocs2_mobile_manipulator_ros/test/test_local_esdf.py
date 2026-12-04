import sys
from pathlib import Path

import numpy as np
import pytest
from sensor_msgs.msg import PointCloud2, PointField

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from local_esdf_mapper import LocalGrid, unpack_xyz


def grid(mode="snapshot"):
    return LocalGrid([0.0, 0.0, 0.0], [16, 16, 16], 0.1, mode)


def test_signed_distance_replacement_and_stamp():
    g = grid()
    origin = np.array([0.05, 0.05, 0.05])
    cells = np.array([[i, j, k] for i in range(3, 6) for j in range(3, 6) for k in range(3, 6)])
    f, _ = g.update(g.centers(cells), origin, 1)
    assert f[4, 4, 4] == pytest.approx(-0.15)
    assert f[7, 5, 5] == pytest.approx(0.15)
    assert f[6, 6, 5] == pytest.approx((np.sqrt(2) - 0.5) * 0.1)
    with pytest.raises(ValueError, match="out-of-order"):
        g.update(np.empty((0, 3)), origin, 1)
    assert g.occupied[4, 4, 4]
    f, _ = g.update(np.empty((0, 3)), origin, 2)
    assert f.min() > 0 and not g.occupied.any()


def test_raycast_clears_measured_free_space_and_preserves_occlusion():
    g = grid("raycast")
    origin = g.centers([0, 2, 2])
    g.update(g.centers([[7, 2, 2], [4, 7, 2]]), origin, 1)
    g.update(g.centers([[4, 2, 2]]), origin, 2)
    assert g.occupied[7, 2, 2] and g.occupied[4, 7, 2]
    g.update(g.centers([[20, 2, 2]]), origin, 3)
    assert not g.occupied[7, 2, 2] and not g.occupied[4, 2, 2] and g.occupied[4, 7, 2]
    g.update(np.empty((0, 3)), origin, 4)
    assert g.occupied[4, 7, 2]


def test_velocity_in_world_meters_per_second():
    g = grid()
    origin = np.zeros(3)
    cells = np.array([[3, 3, 3], [3, 4, 3], [3, 5, 3]])
    _, tracks = g.update(g.centers(cells), origin, 1000000000)
    assert not tracks
    _, tracks = g.update(g.centers(cells + [1, 0, 0]), origin, 1250000000)
    assert len(tracks) == 1
    np.testing.assert_allclose(tracks[0][2], [0.4, 0, 0], atol=1.0e-10)
    _, tracks = g.update(g.centers(cells + [1, 0, 0]), origin, 1500000000)
    assert not tracks


def test_big_endian_organized_cloud_and_invalid_layout():
    fields = [
        PointField(name=n, offset=offset, datatype=PointField.FLOAT32, count=1)
        for n, offset in [("y", 0), ("x", 4), ("z", 8)]
    ]
    row = np.array([2.0, 1.0, 3.0], dtype=">f4").tobytes() + bytes(8)
    msg = PointCloud2(
        height=2, width=1, point_step=16, row_step=20, fields=fields, is_bigendian=True, data=row * 2
    )
    np.testing.assert_array_equal(unpack_xyz(msg), [[1, 2, 3], [1, 2, 3]])
    msg.row_step = 8
    with pytest.raises(ValueError, match="layout"):
        unpack_xyz(msg)


def test_static_kitchen_survives_a_replaced_cart_snapshot():
    from kitchen_geometry import static_voxels

    g = LocalGrid([-2.0, -2.0, -0.5], [80, 80, 52], 0.05, "snapshot")
    g.static = static_voxels(g)
    cart = np.array([[0.925, 0.525, 0.425]])
    old = tuple(np.floor((cart[0] - g.minimum) / g.resolution).astype(int))
    furniture = tuple(np.floor(([-1.49, -0.72, 1.4] - g.minimum) / g.resolution).astype(int))
    first, _ = g.update(cart, np.zeros(3), 1)
    cleared, tracks = g.update(np.empty((0, 3)), np.zeros(3), 2)
    assert first[old] < 0 < cleared[old]
    assert first[furniture] == cleared[furniture] < 0
    assert not tracks and not g.occupied.any()


def test_furniture_has_solid_supports_and_open_working_space():
    from kitchen_geometry import kitchen, static_voxels

    parts = kitchen()
    g = LocalGrid([-2, -2, -0.5], [80, 80, 52], 0.05, "snapshot")
    g.static = static_voxels(g)
    field, _ = g.update(np.empty((0, 3)), np.zeros(3), 1)

    def distance(point):
        return field[tuple(np.floor((np.array(point) - g.minimum) / g.resolution).astype(int))]

    for name, count in (("table_top", 1), ("table_leg", 4), ("rack_shelf", 3), ("rack_upright", 4)):
        group = [part for part in parts if part.name == name]
        assert len(group) == count
        assert all(part.collision and distance(part.center) < 0 for part in group)
    for point in [(0.12, 1.45, 0.40), (-1.50, 1.42, 0.52), (-1.50, 1.42, 1.08)]:
        assert distance(point) > 0.10


def test_cart_stops_at_table_leg_and_can_reverse_or_go_around():
    from kitchen_geometry import cart, cart_drag_obstacles, kitchen, limit_cart_drag

    blocked = cart_drag_obstacles(kitchen(), cart())
    start, end = np.array([-0.80, 1.20]), np.array([1.45, 1.20])
    stopped = limit_cart_drag(start, end, blocked)
    assert stopped[0] == pytest.approx(-0.6525, abs=2e-5) and stopped[1] == start[1]
    np.testing.assert_allclose(limit_cart_drag(stopped, start, blocked), start)
    before, after = start - [0, 0.5], end - [0, 0.5]
    np.testing.assert_allclose(limit_cart_drag(before, after, blocked), after)
