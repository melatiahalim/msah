import numpy as np


def fit_line_parametric(points, indices):
    if len(points) < 2:
        return None

    points = np.array(points)
    indices = np.array(indices)

    mean = np.mean(points, axis=0)
    centered = points - mean

    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    direction = Vt[0]

    if direction[1] < 0:
        direction = -direction

    t_values = np.dot(centered, direction)

    A = np.column_stack([indices, np.ones(len(indices))])
    result = np.linalg.lstsq(A, t_values, rcond=None)
    slope, intercept = result[0]

    return {
        'mean': mean,
        'direction': direction,
        'slope': slope,
        'intercept': intercept,
    }


def get_point_on_line(line_params, index):
    if line_params is None:
        return None
    t = line_params['slope'] * index + line_params['intercept']
    return line_params['mean'] + t * line_params['direction']


def line_intersection(line1, idx1, line2, idx2):
    if line1 is None and line2 is None:
        return None
    if line1 is None:
        return get_point_on_line(line2, idx2)
    if line2 is None:
        return get_point_on_line(line1, idx1)

    p1 = get_point_on_line(line1, idx1)
    p2 = get_point_on_line(line2, idx2)
    d1 = line1['direction']
    d2 = line2['direction']

    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-10:
        return (p1 + p2) / 2

    A = np.array([[d1[0], -d2[0]], [d1[1], -d2[1]]])
    b = p2 - p1

    try:
        params = np.linalg.solve(A, b)
        return p1 + params[0] * d1
    except:
        return (p1 + p2) / 2