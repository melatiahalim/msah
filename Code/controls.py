import numpy as np
from itertools import combinations


def get_darkest_n(blobs, n):
    return sorted(blobs, key=lambda b: b['intensity'])[:min(n, len(blobs))]


def is_2x2_grid(points, tolerance=0.35):
    if len(points) != 4:
        return False, float('inf')

    points = np.array(points)

    y_sorted_idx = np.argsort(points[:, 1])
    top_pair = points[y_sorted_idx[:2]]
    bot_pair = points[y_sorted_idx[2:]]

    top_pair = top_pair[np.argsort(top_pair[:, 0])]
    bot_pair = bot_pair[np.argsort(bot_pair[:, 0])]

    TL, TR = top_pair[0], top_pair[1]
    BL, BR = bot_pair[0], bot_pair[1]

    top_width = TR[0] - TL[0]
    bot_width = BR[0] - BL[0]
    left_height = BL[1] - TL[1]
    right_height = BR[1] - TR[1]

    if min(top_width, bot_width) < 10 or min(left_height, right_height) < 10:
        return False, float('inf')

    top_y_diff = abs(TR[1] - TL[1])
    bot_y_diff = abs(BR[1] - BL[1])

    avg_width = (top_width + bot_width) / 2
    avg_height = (left_height + right_height) / 2

    top_align = top_y_diff / avg_height
    bot_align = bot_y_diff / avg_height

    if top_align > tolerance or bot_align > tolerance:
        return False, float('inf')

    left_x_diff = abs(BL[0] - TL[0])
    right_x_diff = abs(BR[0] - TR[0])

    left_align = left_x_diff / avg_width
    right_align = right_x_diff / avg_width

    if left_align > tolerance or right_align > tolerance:
        return False, float('inf')

    width_cv = abs(top_width - bot_width) / avg_width
    if width_cv > tolerance:
        return False, float('inf')

    height_cv = abs(left_height - right_height) / avg_height
    if height_cv > tolerance:
        return False, float('inf')

    score = (top_align + bot_align + left_align + right_align +
             width_cv + height_cv)

    return True, score


def is_horizontal_pair(points, tolerance=0.4):
    if len(points) != 2:
        return False, float('inf')

    dx = abs(points[1][0] - points[0][0])
    dy = abs(points[1][1] - points[0][1])

    if dx < 10:
        return False, float('inf')

    horiz_score = dy / dx

    if horiz_score < tolerance:
        return True, horiz_score
    return False, float('inf')


def is_vertical_pair(points, tolerance=0.4):
    if len(points) != 2:
        return False, float('inf')

    dx = abs(points[1][0] - points[0][0])
    dy = abs(points[1][1] - points[0][1])

    if dy < 10:
        return False, float('inf')

    vert_score = dx / dy

    if vert_score < tolerance:
        return True, vert_score
    return False, float('inf')


def find_controls(blobs, expected_pair_type=None, expected_distance=None, distance_tolerance=0.3):
    if len(blobs) < 6:
        return None, None, None

    centers_all = np.array([b['center'] for b in blobs])

    y_min = np.percentile(centers_all[:, 1], 5)
    y_max = np.percentile(centers_all[:, 1], 95)
    x_min = np.percentile(centers_all[:, 0], 5)
    x_max = np.percentile(centers_all[:, 0], 95)
    membrane_height = y_max - y_min
    membrane_width = x_max - x_min

    if membrane_height < 1 or membrane_width < 1:
        return None, None, None

    global_best_result = None
    global_best_score = float('inf')
    global_best_pair_type = None

    for n_candidates in [6, 8, 10, 12, min(16, len(blobs))]:
        darkest = get_darkest_n(blobs, n_candidates)
        centers = np.array([b['center'] for b in darkest])

        for grid_idx in combinations(range(len(darkest)), 4):
            grid_pts = centers[list(grid_idx)]
            is_grid, grid_score = is_2x2_grid(grid_pts)
            if not is_grid:
                continue

            grid_center = grid_pts.mean(axis=0)
            grid_y_relative = (grid_center[1] - y_min) / membrane_height
            if grid_y_relative > 0.40:
                continue

            grid_x_relative = (grid_center[0] - x_min) / membrane_width
            grid_on_right = grid_x_relative > 0.55
            grid_on_left = grid_x_relative < 0.45
            if not (grid_on_right or grid_on_left):
                continue

            remaining = [i for i in range(len(darkest)) if i not in grid_idx]

            for pair_idx in combinations(remaining, 2):
                pair_pts = centers[list(pair_idx)]
                pair_center = pair_pts.mean(axis=0)

                if expected_pair_type == 'horizontal':
                    is_h_pair, h_score = is_horizontal_pair(pair_pts)
                    if not is_h_pair:
                        continue
                    pair_score, pair_type = h_score, 'horizontal'

                elif expected_pair_type == 'vertical':
                    is_v_pair, v_score = is_vertical_pair(pair_pts)
                    if not is_v_pair:
                        continue
                    pair_score, pair_type = v_score, 'vertical'

                else:
                    is_h_pair, h_score = is_horizontal_pair(pair_pts)
                    is_v_pair, v_score = is_vertical_pair(pair_pts)

                    if not is_h_pair and not is_v_pair:
                        continue

                    if is_h_pair and (not is_v_pair or h_score <= v_score):
                        pair_score, pair_type = h_score, 'horizontal'
                    else:
                        pair_score, pair_type = v_score, 'vertical'

                pair_y_relative = (pair_center[1] - y_min) / membrane_height
                if pair_y_relative < 0.60:
                    continue

                pair_x_relative = (pair_center[0] - x_min) / membrane_width
                if grid_on_right and pair_x_relative > 0.55:
                    continue
                if grid_on_left and pair_x_relative < 0.45:
                    continue

                if grid_center[1] >= pair_center[1]:
                    continue

                gp_dist = np.linalg.norm(grid_center - pair_center)
                if expected_distance:
                    dist_err = abs(gp_dist - expected_distance) / expected_distance
                    if dist_err > distance_tolerance:
                        continue
                    dist_score = dist_err
                else:
                    dist_score = 0

                total_score = grid_score + pair_score + dist_score + grid_y_relative * 0.5

                if total_score < global_best_score:
                    global_best_score = total_score
                    global_best_pair_type = pair_type
                    global_best_result = (
                        [darkest[i] for i in grid_idx],
                        [darkest[i] for i in pair_idx],
                    )

        if global_best_result:
            return global_best_result[0], global_best_result[1], global_best_pair_type

    return None, None, None


def order_grid_2x2(grid_blobs):
    pts = np.array([b['center'] for b in grid_blobs])

    y_sorted_idx = np.argsort(pts[:, 1])
    top_idx = y_sorted_idx[:2]
    bot_idx = y_sorted_idx[2:]

    top_sorted = top_idx[np.argsort(pts[top_idx, 0])]
    bot_sorted = bot_idx[np.argsort(pts[bot_idx, 0])]

    order = [top_sorted[0], top_sorted[1], bot_sorted[0], bot_sorted[1]]

    ordered_blobs = [grid_blobs[i] for i in order]
    ordered_pts = pts[order]

    return ordered_blobs, ordered_pts


def order_pair(pair_blobs):
    pts = np.array([b['center'] for b in pair_blobs])
    order = np.argsort(pts[:, 0])

    ordered_blobs = [pair_blobs[order[0]], pair_blobs[order[1]]]
    ordered_pts = pts[order]

    return ordered_blobs, ordered_pts


def order_vertical_pair(pair_blobs):
    pts = np.array([b['center'] for b in pair_blobs])
    order = np.argsort(pts[:, 1])

    ordered_blobs = [pair_blobs[order[0]], pair_blobs[order[1]]]
    ordered_pts = pts[order]

    return ordered_blobs, ordered_pts


def check_orientation(grid_pts, pair_pts, pair_type):
    grid_center = np.mean(grid_pts, axis=0)
    pair_center = np.mean(pair_pts, axis=0)

    grid_above = grid_center[1] < pair_center[1]

    if pair_type == 'horizontal':
        return grid_above and grid_center[0] > pair_center[0]
    else:
        return grid_above and grid_center[0] < pair_center[0]   