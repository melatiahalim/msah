import os
import csv


def row_col_to_coordinate(row, col):
    col_letter = chr(ord('A') + col)
    row_number = row + 1
    return f"{col_letter}{row_number}"


def export_all_intensities_to_csv(all_results, output_folder, grid_rows, grid_cols, array_name):

    header = ['Membrane']
    for col in range(grid_cols):
        col_letter = chr(ord('A') + col)
        header.append(f'{col_letter}_Sum')
    header.append('')
    header.append('Control_Area_Mean_px')

    rows = []

    for membrane_idx in sorted(all_results.keys()):
        positions = all_results[membrane_idx]['positions']
        mean_area = all_results[membrane_idx]['mean_area']

        sum_map = {p['coordinate']: p['roi_total'] for p in positions}

        for row_idx in range(grid_rows):
            row_data = [membrane_idx]

            for col_idx in range(grid_cols):
                coord = row_col_to_coordinate(row_idx, col_idx)
                sum_val = sum_map.get(coord, None)
                row_data.append(f'{sum_val:.2f}' if sum_val is not None else '')

            row_data.append('')

            if row_idx == 0:
                row_data.append(f'{mean_area:.2f}')
            else:
                row_data.append('')

            rows.append(row_data)

        rows.append([])

    csv_path = os.path.join(output_folder, f'{array_name}_all_intensities.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"    Saved: {csv_path}")
    return csv_path