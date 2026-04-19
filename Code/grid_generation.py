import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from controls import order_grid_2x2, order_pair, order_vertical_pair, check_orientation
from line_fitting import fit_line_parametric, line_intersection



def generate_grid_with_row_col_fitting(blobs, grid_blobs, pair_blobs, pair_type, n_rows, n_cols, match_factor=0.45):
    """Generate grid positions. Handles both 4x8 and 6x8 layouts."""
    
    grid_ordered, grid_pts = order_grid_2x2(grid_blobs)
    
    if pair_type == 'horizontal':
        pair_ordered, pair_pts = order_pair(pair_blobs)
    else:
        pair_ordered, pair_pts = order_vertical_pair(pair_blobs)
    
    needs_flip = not check_orientation(grid_pts, pair_pts, pair_type)
    if needs_flip:
        all_pts = np.vstack([grid_pts, pair_pts])
        center = all_pts.mean(axis=0)
        grid_pts = 2 * center - grid_pts
        pair_pts = 2 * center - pair_pts
        
        y_sorted_idx = np.argsort(grid_pts[:, 1])
        top_idx = y_sorted_idx[:2]
        bot_idx = y_sorted_idx[2:]
        top_sorted = top_idx[np.argsort(grid_pts[top_idx, 0])]
        bot_sorted = bot_idx[np.argsort(grid_pts[bot_idx, 0])]
        order = [top_sorted[0], top_sorted[1], bot_sorted[0], bot_sorted[1]]
        grid_pts = grid_pts[order]
        grid_ordered = [grid_ordered[i] for i in order]
        
        if pair_type == 'horizontal':
            pair_pts = pair_pts[np.argsort(pair_pts[:, 0])]
            pair_ordered = [pair_ordered[np.argsort([p['center'][0] for p in pair_ordered])[i]] for i in range(2)]
        else:
            pair_pts = pair_pts[np.argsort(pair_pts[:, 1])]
            pair_ordered = [pair_ordered[np.argsort([p['center'][1] for p in pair_ordered])[i]] for i in range(2)]
    
    # ── Compute spacing ──
    dx_row0 = grid_pts[1][0] - grid_pts[0][0]
    dx_row1 = grid_pts[3][0] - grid_pts[2][0]
    
    if pair_type == 'horizontal':
        # 4x8: horizontal pair gives X spacing too
        dx_row_last = pair_pts[1][0] - pair_pts[0][0]
        spacing_x = np.mean([dx_row0, dx_row1, dx_row_last])
        
        row0_y = np.mean([grid_pts[0][1], grid_pts[1][1]])
        row_last_y = np.mean([pair_pts[0][1], pair_pts[1][1]])
        spacing_y = (row_last_y - row0_y) / (n_rows - 1)
        
        angle_row0 = np.arctan2(grid_pts[1][1] - grid_pts[0][1], grid_pts[1][0] - grid_pts[0][0])
        angle_row1 = np.arctan2(grid_pts[3][1] - grid_pts[2][1], grid_pts[3][0] - grid_pts[2][0])
        angle_row_last = np.arctan2(pair_pts[1][1] - pair_pts[0][1], pair_pts[1][0] - pair_pts[0][0])
        angle = np.mean([angle_row0, angle_row1, angle_row_last])
    else:
        # 6x8: grid top-left (cols 0-1), vertical pair bottom-right (col n_cols-1)
        
        # X spacing: from grid (1 col apart) + from grid-to-pair (full width)
        spacing_x_from_grid = np.mean([dx_row0, dx_row1])
        
        grid_center_x = np.mean(grid_pts[:, 0])
        pair_x = np.mean(pair_pts[:, 0])
        # Grid center at col 0.5, pair at col (n_cols-1)
        spacing_x_from_pair = (pair_x - grid_center_x) / (n_cols - 1 - 0.5)
        
        spacing_x = np.mean([spacing_x_from_grid, spacing_x_from_pair])
        
        # Y spacing: from pair (1 row apart) + from grid-to-pair (full height)
        dy_pair = pair_pts[1][1] - pair_pts[0][1]
        
        grid_center_y = np.mean(grid_pts[:, 1])
        pair_center_y = np.mean(pair_pts[:, 1])
        # Grid center at row 0.5, pair center at row (n_rows-1.5)
        spacing_y_from_distance = (pair_center_y - grid_center_y) / (n_rows - 2)
        
        spacing_y = np.mean([spacing_y_from_distance, dy_pair])
        
        angle_row0 = np.arctan2(grid_pts[1][1] - grid_pts[0][1], grid_pts[1][0] - grid_pts[0][0])
        angle_row1 = np.arctan2(grid_pts[3][1] - grid_pts[2][1], grid_pts[3][0] - grid_pts[2][0])
        angle = np.mean([angle_row0, angle_row1])
    
    u_col = np.array([np.cos(angle), np.sin(angle)])
    u_row = np.array([-np.sin(angle), np.cos(angle)])
    
    # ── Control map depends on layout ──
    if pair_type == 'horizontal':
        # 4x8: grid top-right, horizontal pair bottom-left
        origin = grid_pts[0] - (n_cols - 2) * spacing_x * u_col
        
        control_map = {
            (0, n_cols-2): {'blob': grid_ordered[0], 'center': grid_pts[0], 'type': '2x2_grid'},
            (0, n_cols-1): {'blob': grid_ordered[1], 'center': grid_pts[1], 'type': '2x2_grid'},
            (1, n_cols-2): {'blob': grid_ordered[2], 'center': grid_pts[2], 'type': '2x2_grid'},
            (1, n_cols-1): {'blob': grid_ordered[3], 'center': grid_pts[3], 'type': '2x2_grid'},
            (n_rows-1, 0): {'blob': pair_ordered[0], 'center': pair_pts[0], 'type': 'pair'},
            (n_rows-1, 1): {'blob': pair_ordered[1], 'center': pair_pts[1], 'type': 'pair'},
        }
    else:
        # 6x8: grid top-left (rows 0-1, cols 0-1), vertical pair bottom-right (rows n-2/n-1, col n-1)
        origin = grid_pts[0].copy()
        
        control_map = {
            (0, 0): {'blob': grid_ordered[0], 'center': grid_pts[0], 'type': '2x2_grid'},
            (0, 1): {'blob': grid_ordered[1], 'center': grid_pts[1], 'type': '2x2_grid'},
            (1, 0): {'blob': grid_ordered[2], 'center': grid_pts[2], 'type': '2x2_grid'},
            (1, 1): {'blob': grid_ordered[3], 'center': grid_pts[3], 'type': '2x2_grid'},
            (n_rows-2, n_cols-1): {'blob': pair_ordered[0], 'center': pair_pts[0], 'type': 'pair'},
            (n_rows-1, n_cols-1): {'blob': pair_ordered[1], 'center': pair_pts[1], 'type': 'pair'},
        }
    
    max_dist = min(spacing_x, spacing_y) * match_factor
    
    control_blob_ids = set(id(b) for b in grid_ordered + pair_ordered)
    other_blobs = [b for b in blobs if id(b) not in control_blob_ids]
    
    # ── Keep only blobs INSIDE the control bounding box ──
    all_control_pts = np.vstack([grid_pts, pair_pts])
    margin = max(spacing_x, spacing_y) * 0.6
    
    other_blobs = [b for b in other_blobs
                   if (all_control_pts[:, 0].min() - margin <= b['center'][0] <= all_control_pts[:, 0].max() + margin and
                       all_control_pts[:, 1].min() - margin <= b['center'][1] <= all_control_pts[:, 1].max() + margin)]
    
    expected_dict = {}
    for row in range(n_rows):
        for col in range(n_cols):
            if (row, col) not in control_map:
                pos = origin + col * spacing_x * u_col + row * spacing_y * u_row
                expected_dict[(row, col)] = pos
    
    matched_blobs = {}
    if other_blobs and expected_dict:
        blob_centers = np.array([b['center'] for b in other_blobs])
        expected_coords = np.array(list(expected_dict.values()))
        expected_keys = list(expected_dict.keys())
        
        dist_matrix = cdist(blob_centers, expected_coords)
        row_ind, col_ind = linear_sum_assignment(dist_matrix)
        
        for blob_idx, pos_idx in zip(row_ind, col_ind):
            dist = dist_matrix[blob_idx, pos_idx]
            if dist <= max_dist:
                key = expected_keys[pos_idx]
                matched_blobs[key] = {
                    'blob': other_blobs[blob_idx],
                    'distance': dist
                }
    
    all_detected = {}
    for (row, col), ctrl in control_map.items():
        all_detected[(row, col)] = ctrl['center']
    for (row, col), match in matched_blobs.items():
        all_detected[(row, col)] = match['blob']['center']
    
    column_spots = {col: [] for col in range(n_cols)}
    row_spots = {row: [] for row in range(n_rows)}
    for (row, col), center in all_detected.items():
        column_spots[col].append({'row': row, 'center': center})
        row_spots[row].append({'col': col, 'center': center})
    
    column_lines = {}
    for col in range(n_cols):
        spots = column_spots[col]
        if len(spots) >= 2:
            points = [s['center'] for s in spots]
            indices = [s['row'] for s in spots]
            column_lines[col] = fit_line_parametric(points, indices)
        else:
            column_lines[col] = None
    
    row_lines = {}
    for row in range(n_rows):
        spots = row_spots[row]
        if len(spots) >= 2:
            points = [s['center'] for s in spots]
            indices = [s['col'] for s in spots]
            line = fit_line_parametric(points, indices)
            if line is not None and line['direction'][0] < 0:
                line['direction'] = -line['direction']
                line['slope'] = -line['slope']
                line['intercept'] = -line['intercept']
            row_lines[row] = line
        else:
            row_lines[row] = None
    
    for col in range(n_cols):
        if column_lines[col] is None:
            neighbors = []
            if col > 0 and column_lines[col-1] is not None:
                neighbors.append((col-1, column_lines[col-1]))
            if col < n_cols-1 and column_lines[col+1] is not None:
                neighbors.append((col+1, column_lines[col+1]))
            if neighbors:
                ref_col, ref_line = neighbors[0]
                offset = (col - ref_col) * spacing_x * u_col
                column_lines[col] = {
                    'mean': ref_line['mean'] + offset,
                    'direction': ref_line['direction'].copy(),
                    'slope': ref_line['slope'],
                    'intercept': ref_line['intercept'],
                }
            else:
                mid_row = (n_rows - 1) / 2.0
                mean = origin + col * spacing_x * u_col + mid_row * spacing_y * u_row
                column_lines[col] = {
                    'mean': mean,
                    'direction': u_row / np.linalg.norm(u_row),
                    'slope': spacing_y,
                    'intercept': -mid_row * spacing_y,
                }
    
    for row in range(n_rows):
        if row_lines[row] is None:
            neighbors = []
            if row > 0 and row_lines[row-1] is not None:
                neighbors.append((row-1, row_lines[row-1]))
            if row < n_rows-1 and row_lines[row+1] is not None:
                neighbors.append((row+1, row_lines[row+1]))
            if neighbors:
                ref_row, ref_line = neighbors[0]
                offset = (row - ref_row) * spacing_y * u_row
                row_lines[row] = {
                    'mean': ref_line['mean'] + offset,
                    'direction': ref_line['direction'].copy(),
                    'slope': ref_line['slope'],
                    'intercept': ref_line['intercept'],
                }
            else:
                mid_col = (n_cols - 1) / 2.0
                mean = origin + mid_col * spacing_x * u_col + row * spacing_y * u_row
                row_lines[row] = {
                    'mean': mean,
                    'direction': u_col / np.linalg.norm(u_col),
                    'slope': spacing_x,
                    'intercept': -mid_col * spacing_x,
                }
    
    positions = []
    
    for row in range(n_rows):
        for col in range(n_cols):
            grid_idx = row * n_cols + col
            key = (row, col)
            
            col_line = column_lines[col]
            row_line = row_lines[row]
            fitted_pos = line_intersection(col_line, row, row_line, col)
            
            if fitted_pos is None:
                fitted_pos = origin + col * spacing_x * u_col + row * spacing_y * u_row
            
            if key in control_map:
                ctrl = control_map[key]
                positions.append({
                    'row': row, 'col': col,
                    'coordinate': '',
                    'grid_idx': grid_idx,
                    'center': ctrl['center'].copy(),
                    'fitted_center': fitted_pos.copy(),
                    'is_control': True,
                    'control_type': ctrl['type'],
                    'is_negative_control': False,
                    'matched_spot': ctrl['blob'],
                    'match_distance': 0.0,
                })
            elif key in matched_blobs:
                match = matched_blobs[key]
                positions.append({
                    'row': row, 'col': col,
                    'coordinate': '',
                    'grid_idx': grid_idx,
                    'center': match['blob']['center'].copy(),
                    'fitted_center': fitted_pos.copy(),
                    'is_control': False,
                    'control_type': None,
                    'is_negative_control': False,
                    'matched_spot': match['blob'],
                    'match_distance': match['distance'],
                })
            else:
                positions.append({
                    'row': row, 'col': col,
                    'coordinate': '',
                    'grid_idx': grid_idx,
                    'center': fitted_pos.copy(),
                    'fitted_center': fitted_pos.copy(),
                    'is_control': False,
                    'control_type': None,
                    'is_negative_control': False,
                    'matched_spot': None,
                    'match_distance': None,
                })
    
    return {
        'positions': positions,
        'spacing_x': spacing_x,
        'spacing_y': spacing_y,
        'angle_deg': np.degrees(angle),
        'column_lines': column_lines,
        'row_lines': row_lines,
        'needs_flip': needs_flip,
        'pair_type': pair_type,
    }

