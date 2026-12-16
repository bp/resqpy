# test point in polygon functions

import os

# import math as maths
import numpy as np

import resqpy.olio.point_inclusion as pip

# from numpy.testing import assert_array_almost_equal


def test_pip_cn_and_wn():
    # unit square polygon
    poly = np.array([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)])
    p_in = np.array([(0.00001, 0.00001), (0.00001, 0.99999), (0.99999, 0.00001), (0.99999, 0.99999)])
    p_out = np.array([(1.1, 0.1), (-0.1, 0.2), (0.5, 1.00001), (0.4, -0.0001), (1.00001, 1.00001), (1.00001, -0.00001)])
    for pip_fn in [pip.pip_cn, pip.pip_wn]:
        assert pip_fn((0.5, 0.5), poly)
        for p in p_in:
            assert pip_fn(p, poly)
        for p in p_out:
            assert not pip_fn(p, poly)
    assert np.all(pip.pip_array_cn(p_in, poly))
    assert not np.any(pip.pip_array_cn(p_out, poly))


def test_figure_of_eight():
    fig_8 = np.array([(-100.0, -200.0), (100.0, 200.0), (-100.0, 200.0), (100.0, -200.0)])
    p_in = np.array([(-99.0, -199.0), (0.0, -1.0), (99.0, 199.0), (0.0, 1.0), (49.9, -100.0)])
    p_out = np.array([(1000.0, -23.0), (1.0, 0.0), (-0.001, 0.0), (-50.1, 100.0)])
    for pip_fn in (pip.pip_cn, pip.pip_wn):
        for p in p_in:
            assert pip_fn(p, fig_8)
        for p in p_out:
            assert not pip_fn(p, fig_8)
    assert np.all(pip.pip_array_cn(p_in, fig_8))
    assert not np.any(pip.pip_array_cn(p_out, fig_8))


def test_points_in_polygon(tmp_path):
    # create an ascii file holding vertices of a polygon
    poly_file = os.path.join(tmp_path, 'diamond.txt')
    diamond = np.array([(0.0, 3.0, 0.0), (3.0, 6.0, -1.3), (6.0, 3.0, 12.5), (3.0, 0.0, 0.0)])
    with open(poly_file, 'w') as fp:
        for xyz in diamond:
            fp.write(f'{xyz[0]} {xyz[1]} {xyz[2]}\n')
        fp.write('999.0 999.0 999.0\n')
    # test some points with no multiplier applied to polygon geometry
    p_in = np.array([(3.0, 3.0), (0.1, 3.0), (1.55, 1.55), (4.49, 4.49), (5.99, 3.0), (3.1, 0.11)])
    p_out = np.array([(-3.0, -3.0), (2.0, 0.99), (4.51, 4.51), (6.01, 3.0)])
    assert np.all(pip.points_in_polygon(p_in[:, 0], p_in[:, 1], poly_file))
    assert not np.any(pip.points_in_polygon(p_out[:, 0], p_out[:, 1], poly_file))
    # test some points with multiplier applied to polygon geometry
    multiplier = 2.0 / 3.0
    p_in *= multiplier
    p_out *= multiplier
    assert np.all(pip.points_in_polygon(p_in[:, 0], p_in[:, 1], poly_file, poly_unit_multiplier = multiplier))
    assert not np.any(pip.points_in_polygon(p_out[:, 0], p_out[:, 1], poly_file, poly_unit_multiplier = multiplier))


def test_scan():
    kite = np.array([(0.1, 3.0, 0.0), (3.0, 4.9, 0.0), (5.9, 3.0, 0.0), (3.0, 0.1, 0.0)])
    origin = (-1.0, 0.0)
    ncol = 8
    nrow = 6
    expected = np.array([(0, 0, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0, 0, 0), (0, 0, 0, 1, 1, 1, 0, 0),
                         (0, 0, 1, 1, 1, 1, 1, 0), (0, 0, 0, 1, 1, 1, 0, 0), (0, 0, 0, 0, 0, 0, 0, 0)],
                        dtype = bool)
    assert np.all(pip.scan(origin, ncol, nrow, 1.0, 1.0, kite) == expected)


# tests of the numba (y band bucketed) implementation used by pip_array_cn() for large problems; the results must
# be identical to those of the numpy implementation, including for points lying exactly on vertices and edges


def _staircase_diamond(half_steps, step):
    # closed polygon tracing a diamond with axis aligned steps, as generated from grid cell boundaries
    corners = []
    x, y = 0.0, -half_steps * step
    for dx, dy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        for _ in range(half_steps):
            corners.append((x, y))
            x += dx * step
            corners.append((x, y))
            y += dy * step
    return np.array(corners, dtype = float)


def _star_polygon(rng, n, r_min = 0.3, r_max = 1.0):
    theta = np.sort(rng.random(n)) * 2.0 * np.pi
    r = r_min + (r_max - r_min) * rng.random(n)
    return np.stack((r * np.cos(theta), r * np.sin(theta)), axis = -1)


def _awkward_points(rng, poly, n_random):
    # random points plus points exactly on vertices, edge midpoints, and on lines through vertices
    lo = np.nanmin(poly[:, :2], axis = 0) - 0.1 * np.ptp(poly[:, :2], axis = 0)
    hi = np.nanmax(poly[:, :2], axis = 0) + 0.1 * np.ptp(poly[:, :2], axis = 0)
    random_p = lo + rng.random((n_random, 2)) * (hi - lo)
    v = poly[:, :2]
    mid = 0.5 * (v + np.roll(v, 1, axis = 0))
    same_y = np.stack((random_p[:len(v), 0], v[:, 1]), axis = -1) if n_random >= len(v) else v
    same_x = np.stack((v[:, 0], random_p[:len(v), 1]), axis = -1) if n_random >= len(v) else v
    return np.concatenate((random_p, v, mid, same_y, same_x), axis = 0)


def _assert_banded_matches_numpy(p, poly):
    expected = pip._pip_array_cn_numpy(p, poly)
    banded = pip._pip_array_cn_banded(np.ascontiguousarray(p[:, :2]), np.ascontiguousarray(poly[:, :2]))
    assert banded.dtype == bool and banded.shape == expected.shape
    assert np.array_equal(banded, expected)
    return expected


def test_banded_pip_matches_numpy_star_polygons():
    rng = np.random.default_rng(1234)
    for n in (3, 4, 17, 250):
        poly = _star_polygon(rng, n)
        inside = _assert_banded_matches_numpy(_awkward_points(rng, poly, 5000), poly)
        assert np.any(inside) and not np.all(inside)


def test_banded_pip_matches_numpy_staircase():
    rng = np.random.default_rng(99)
    poly = _staircase_diamond(half_steps = 60, step = 50.0)
    # lattice whose nodes coincide with the staircase vertices, plus offset lattice and random points
    g = np.arange(-3100.0, 3101.0, 25.0)
    lattice = np.stack(np.meshgrid(g, g), axis = -1).reshape((-1, 2))
    p = np.concatenate((lattice, lattice + 12.5, _awkward_points(rng, poly, 5000)), axis = 0)
    inside = _assert_banded_matches_numpy(p, poly)
    assert 0 < np.count_nonzero(inside) < len(p)


def test_banded_pip_matches_numpy_awkward_polygons():
    rng = np.random.default_rng(7)
    fig_8 = np.array([(-100.0, -200.0), (100.0, 200.0), (-100.0, 200.0), (100.0, -200.0)])
    closed_square = np.array([(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])  # repeated first vertex
    # zig-zag with every edge spanning the full y range, forcing reduction in the number of bands
    zig_x = np.linspace(0.0, 10.0, 400)
    zig_zag = np.concatenate((np.stack((zig_x, np.where(np.arange(400) % 2, 5.0, -5.0)), axis = -1),
                              np.array([(10.0, -6.0), (0.0, -6.0)])),
                             axis = 0)
    for poly in (fig_8, closed_square, zig_zag):
        _assert_banded_matches_numpy(_awkward_points(rng, poly, 5000), poly)


def test_banded_pip_nans_and_degenerate_polygons():
    rng = np.random.default_rng(3)
    poly = _star_polygon(rng, 30)
    p = _awkward_points(rng, poly, 2000)
    p[::7, 0] = np.nan
    p[::11, 1] = np.nan
    _assert_banded_matches_numpy(p, poly)
    poly_with_nan = poly.copy()
    poly_with_nan[5] = np.nan
    _assert_banded_matches_numpy(p, poly_with_nan)
    flat = np.array([(0.0, 1.0), (1.0, 1.0), (2.0, 1.0)])  # all edges horizontal: nothing can be inside
    assert not np.any(_assert_banded_matches_numpy(p, flat))


def test_pip_array_cn_uses_banded_path_with_same_results(monkeypatch):
    rng = np.random.default_rng(42)
    poly = np.concatenate((_star_polygon(rng, 60), np.zeros((60, 1))), axis = -1)  # xyz polygon
    p = _awkward_points(rng, poly, 3000)
    p = np.concatenate((p, np.ones((len(p), 1))), axis = -1)[:3000].reshape((50, 60, 3))  # extra axis and z
    expected = pip.pip_array_cn(p, poly)  # below threshold: numpy path
    assert expected.shape == (50, 60)
    calls = []
    original_banded = pip._pip_array_cn_banded

    def spy(*args):
        calls.append(1)
        return original_banded(*args)

    monkeypatch.setattr(pip, '_PIP_ARRAY_CN_NUMBA_THRESHOLD', 0)
    monkeypatch.setattr(pip, '_pip_array_cn_banded', spy)
    assert np.array_equal(pip.pip_array_cn(p, poly), expected)
    assert calls
    # non float64 inputs always use the numpy path
    calls.clear()
    assert np.array_equal(pip.pip_array_cn(p.astype(np.float32), poly), pip._pip_array_cn_numpy(
        p.astype(np.float32).reshape((-1, 3)), poly).reshape((50, 60)))
    assert np.array_equal(pip.pip_array_cn(p, [tuple(v) for v in poly]), expected)
    assert not calls
