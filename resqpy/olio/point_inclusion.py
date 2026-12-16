"""point_inclusion.py: functions to test whether a point is within a polygon; also line intersection with planes."""

import logging

log = logging.getLogger(__name__)

import os
import math as maths
import numpy as np

import resqpy.olio.simple_lines as sl
from resqpy.olio.numba_compat import njit


def pip_cn(p, poly):
    """2D point inclusion: returns True if point is inside polygon (uses crossing number algorithm).

    arguments:
       p (numpy array, tuple or list of at least 2 floats): xy point to test for inclusion in polygon
       poly (2D numpy array, tuple or list of tuples or lists of at least 2 floats): the xy points
          defining a polygon

    returns:
       boolean: True if point is within the polygon

    note:
       if the polygon is represented by a closed resqpy Polyline, pass Polyline.coordinates as poly
    """

    # p should be a tuple-like object with first two elements x, y
    # poly should be a numpy array with first axis being the different vertices
    #    and the second starting x, y

    crossings = 0

    for edge in range(len(poly)):
        v1 = poly[edge - 1]
        v2 = poly[edge]
        if ((v1[0] > p[0] or v2[0] > p[0]) and ((v1[1] <= p[1] and v2[1] > p[1]) or (v1[1] > p[1] and v2[1] <= p[1]))):
            if v1[0] > p[0] and v2[0] > p[0]:
                crossings += 1
            elif p[0] < v1[0] + (v2[0] - v1[0]) * (p[1] - v1[1]) / (v2[1] - v1[1]):
                crossings += 1

    return bool(crossings & 1)


def pip_wn(p, poly):
    """2D point inclusion: returns True if point is inside polygon (uses winding number algorithm).

    arguments:
       p (numpy array, tuple or list of at least 2 floats): xy point to test for inclusion in polygon
       poly (2D numpy array, tuple or list of tuples or lists of at least 2 floats): the xy points
          defining a polygon

    returns:
       boolean: True if point is within the polygon

    note:
       if the polygon is represented by a closed resqpy Polyline, pass Polyline.coordinates as poly
    """

    winding = 0

    for edge in range(len(poly)):
        v1 = poly[edge - 1]
        v2 = poly[edge]
        if v1[0] <= p[0] and v2[0] <= p[0]:
            continue
        if v1[1] <= p[1] and v2[1] > p[1]:
            if v1[0] > p[0] and v2[0] > p[0]:
                winding += 1
            elif p[0] < v1[0] + (v2[0] - v1[0]) * (p[1] - v1[1]) / (v2[1] - v1[1]):
                winding += 1
        elif v1[1] > p[1] and v2[1] <= p[1]:
            if v1[0] > p[0] and v2[0] > p[0]:
                winding -= 1
            elif p[0] < v1[0] + (v2[0] - v1[0]) * (p[1] - v1[1]) / (v2[1] - v1[1]):
                winding -= 1

    return bool(winding)


def pip_array_cn(p_a, poly):
    """Return bool array of 2D points inclusion, True where point is inside polygon.
    
    Uses crossing number algorithm.

    arguments:
       p_a (2D numpy float array): set of xy points to test for inclusion in polygon
       poly (2D numpy array, tuple or list of tuples or lists of at least 2 floats): the xy points
          defining a polygon

    returns:
       numpy boolean vector: True where corresponding point in p_a is within the polygon

    note:
       if the polygon is represented by a closed resqpy Polyline, pass Polyline.coordinates as poly;
       for large problems with float64 points and polygon arrays, a numba implementation is used which
       only tests each point against edges spanning its y value; it applies exactly the same crossing
       test as the numpy implementation, so the results are identical
    """

    # p_array should be a numpy array of 2 or more axes; the final axis has extent at least 2, being x, y, ...
    # returned boolean array has shape of p_array less the final axis

    elements = np.prod(list(p_a.shape)[:-1], dtype = int)
    if elements == 0:
        return np.zeros((0,), dtype = bool)
    p = p_a.reshape((elements, -1))

    # the numba path is restricted to float64 arrays so that arithmetic precision matches the numpy path exactly
    if (elements * len(poly) >= _PIP_ARRAY_CN_NUMBA_THRESHOLD and p.dtype == np.float64 and
            isinstance(poly, np.ndarray) and poly.dtype == np.float64 and poly.ndim == 2 and poly.shape[1] >= 2):
        inside = _pip_array_cn_banded(np.ascontiguousarray(p[:, :2]), np.ascontiguousarray(poly[:, :2]))
    else:
        inside = _pip_array_cn_numpy(p, poly)

    return inside.reshape(list(p_a.shape)[:-1])


# minimum number of point-edge pairs for which the numba implementation of pip_array_cn() is used
_PIP_ARRAY_CN_NUMBA_THRESHOLD = 10_000_000

# limit on number of y bands, and on total band-edge entries as a multiple of the number of edges
_PIP_MAX_BANDS = 1024
_PIP_MAX_BAND_ENTRIES_FACTOR = 16


def _pip_array_cn_numpy(p, poly):
    """Return bool vector of 2D points inclusion using crossing number algorithm vectorised over points.

    arguments:
       p (numpy float array of shape (N, >=2)): xy points to test for inclusion in polygon
       poly (2D numpy array, tuple or list of tuples or lists of at least 2 floats): the polygon vertices

    returns:
       numpy bool array of shape (N,)
    """
    elements = len(p)
    crossings = np.zeros((elements,), dtype = int)

    np_err_dict = np.geterr()
    np.seterr(divide = 'ignore', invalid = 'ignore')
    for edge in range(len(poly)):
        v1 = poly[edge - 1]
        v2 = poly[edge]
        crossings += np.where(
            np.logical_and(
                np.logical_and(
                    np.logical_or(v1[0] > p[:, 0], v2[0] > p[:, 0]),
                    np.logical_or(np.logical_and(v1[1] <= p[:, 1], v2[1] > p[:, 1]),
                                  np.logical_and(v1[1] > p[:, 1], v2[1] <= p[:, 1]))),
                np.logical_or(np.logical_and(v1[0] > p[:, 0], v2[0] > p[:, 0]),
                              (p[:, 0] < (v1[0] + (v2[0] - v1[0]) * (p[:, 1] - v1[1]) / (v2[1] - v1[1]))))), 1, 0)
    if 'divide' in np_err_dict:
        np.seterr(divide = np_err_dict['divide'])
    if 'invalid' in np_err_dict:
        np.seterr(invalid = np_err_dict['invalid'])

    return np.array(np.bitwise_and(crossings, 1), dtype = bool)


@njit
def _pip_band(y, y_lo, inv_h, n_bands):  # pragma: no cover
    b = int((y - y_lo) * inv_h)
    if b < 0:
        return 0
    if b >= n_bands:
        return n_bands - 1
    return b


@njit
def _pip_array_cn_banded(p, poly):  # pragma: no cover
    """Crossing number point inclusion, with polygon edges bucketed into y bands.

    arguments:
       p (numpy float64 array of shape (N, 2)): xy points to test for inclusion in polygon
       poly (numpy float64 array of shape (M, 2)): xy polygon vertices; edge e joins vertex e - 1 to vertex e

    returns:
       numpy bool array of shape (N,)

    notes:
       an edge can only be crossed by the ray from a point if the edge's y range satisfies ymin <= y < ymax,
       and an edge's x range must extend beyond the point's x; edges are bucketed into y bands so that each
       point is only tested against edges whose y range overlaps its band; horizontal edges and edges with
       any NaN coordinate can never satisfy the crossing test and are omitted; the crossing test itself is
       the same, in the same arithmetic order, as in _pip_array_cn_numpy()
    """
    n_p = p.shape[0]
    n_e = poly.shape[0]
    inside = np.zeros(n_p, dtype = np.bool_)

    # usable edges, with their y ranges, and overall bounds
    usable = np.empty(n_e, dtype = np.int64)
    e_y_min = np.empty(n_e, dtype = np.float64)
    e_y_max = np.empty(n_e, dtype = np.float64)
    n_usable = 0
    y_lo = np.inf
    y_hi = -np.inf
    x_hi = -np.inf
    for e in range(n_e):
        prev = e - 1 if e > 0 else n_e - 1
        x1 = poly[prev, 0]
        y1 = poly[prev, 1]
        x2 = poly[e, 0]
        y2 = poly[e, 1]
        if np.isnan(x1) or np.isnan(y1) or np.isnan(x2) or np.isnan(y2):
            continue
        ya = min(y1, y2)
        yb = max(y1, y2)
        if not ya < yb:
            continue
        usable[n_usable] = e
        e_y_min[n_usable] = ya
        e_y_max[n_usable] = yb
        n_usable += 1
        y_lo = min(y_lo, ya)
        y_hi = max(y_hi, yb)
        x_hi = max(x_hi, max(x1, x2))
    if n_usable == 0:
        return inside

    # choose number of bands, reducing it if long edges would make the band lists too large
    n_bands = min(n_usable, _PIP_MAX_BANDS)
    max_entries = _PIP_MAX_BAND_ENTRIES_FACTOR * n_usable
    while True:
        inv_h = float(n_bands) / (y_hi - y_lo)
        total = 0
        for k in range(n_usable):
            total += _pip_band(e_y_max[k], y_lo, inv_h, n_bands) - _pip_band(e_y_min[k], y_lo, inv_h, n_bands) + 1
        if total <= max_entries or n_bands == 1:
            break
        n_bands = max(1, n_bands // 2)

    # compressed band to edge lists; band of y is monotonic in y so an edge spans bands band(ymin) to band(ymax)
    band_start = np.zeros(n_bands + 1, dtype = np.int64)
    for k in range(n_usable):
        for b in range(_pip_band(e_y_min[k], y_lo, inv_h, n_bands),
                       _pip_band(e_y_max[k], y_lo, inv_h, n_bands) + 1):
            band_start[b + 1] += 1
    for b in range(n_bands):
        band_start[b + 1] += band_start[b]
    band_edges = np.empty(band_start[n_bands], dtype = np.int64)
    fill = band_start[:-1].copy()
    for k in range(n_usable):
        for b in range(_pip_band(e_y_min[k], y_lo, inv_h, n_bands),
                       _pip_band(e_y_max[k], y_lo, inv_h, n_bands) + 1):
            band_edges[fill[b]] = usable[k]
            fill[b] += 1

    for i in range(n_p):
        x = p[i, 0]
        y = p[i, 1]
        # these comparisons are False for NaN, which can never be inside
        if not (y >= y_lo and y < y_hi and x < x_hi):
            continue
        b = _pip_band(y, y_lo, inv_h, n_bands)
        crossings = 0
        for k in range(band_start[b], band_start[b + 1]):
            e = band_edges[k]
            prev = e - 1 if e > 0 else n_e - 1
            x1 = poly[prev, 0]
            y1 = poly[prev, 1]
            x2 = poly[e, 0]
            y2 = poly[e, 1]
            if not (x1 > x or x2 > x):
                continue
            if (y1 <= y and y2 > y) or (y1 > y and y2 <= y):
                if (x1 > x and x2 > x) or (x < (x1 + (x2 - x1) * (y - y1) / (y2 - y1))):
                    crossings += 1
        inside[i] = (crossings & 1) == 1

    return inside


def points_in_polygon(x, y, polygon_file, poly_unit_multiplier = None):
    """Takes a pair of numpy arrays x, y defining points to be tested against polygon specified in polygon_file."""

    assert x.shape == y.shape, 'x and y arrays have differing shapes or are not numpy arrays'
    assert polygon_file and os.path.exists(polygon_file), 'polygon file is missing'
    if poly_unit_multiplier is not None:
        assert poly_unit_multiplier != 0.0, 'zero multiplier for polygon units not allowed'

    try:
        polygon_list = sl.read_lines(polygon_file)
        assert len(polygon_list) > 0, 'unable to read polygon from file ' + polygon_file
        assert len(polygon_list) == 1, 'more than one polygon in file ' + polygon_file
        polygon = polygon_list[0]
        if poly_unit_multiplier is not None:
            polygon[:] *= poly_unit_multiplier
        points = np.stack((x, y), axis = -1)
        return pip_array_cn(points, polygon)
    except Exception:
        log.exception('failed to determine points in polygon')

    return None


def scan(origin, ncol, nrow, dx, dy, poly):
    """Scans lines of pixels returning 2D boolean array of points within convex polygon."""

    inside = np.zeros((nrow, ncol), dtype = bool)
    ix = np.empty((2))

    for row in range(nrow):
        ix[:] = 0.0
        y = origin[1] + dy * row
        ic = 0
        for edge in range(len(poly)):
            v1 = poly[edge - 1]
            v2 = poly[edge]
            if (v1[1] > y and v2[1] > y) or (v1[1] <= y and v2[1] <= y):
                continue
            ix[ic] = v1[0] + (v2[0] - v1[0]) * (y - v1[1]) / (v2[1] - v1[1])
            ic += 1
            if ic == 2:
                break
        if ic < 2:
            continue
        if ix[1] < ix[0]:
            sx, ex = ix[1], ix[0]
        else:
            sx, ex = ix[0], ix[1]
        scol = maths.ceil((sx - origin[0]) / dx)
        ecol = int((ex - origin[0]) / dx)
        inside[row, scol:ecol + 1] = True

    return inside
