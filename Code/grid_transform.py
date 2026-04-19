def transform_to_output_grid(positions, detect_rows, detect_cols, output_rows, output_cols,
                              needs_rotation, row_col_to_coordinate_fn, is_negative_control_fn):
    """Now receives needs_rotation and helper functions as arguments."""
    transformed = []

    for pos in positions:
        old_row = pos['row']
        old_col = pos['col']

        if needs_rotation:
            new_row = (detect_cols - 1) - old_col
            new_col = old_row
        else:
            new_row = old_row
            new_col = old_col

        new_coordinate = row_col_to_coordinate_fn(new_row, new_col)

        new_pos = pos.copy()
        new_pos['row'] = new_row
        new_pos['col'] = new_col
        new_pos['coordinate'] = new_coordinate
        new_pos['grid_idx'] = new_row * output_cols + new_col
        new_pos['is_negative_control'] = is_negative_control_fn(new_coordinate)

        transformed.append(new_pos)

    transformed.sort(key=lambda p: p['grid_idx'])
    return transformed