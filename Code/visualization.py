import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


def create_image_with_circles(image, positions, radius):
    # (paste exactly as before — no settings needed, everything in positions dict)
    gray = image
    if gray.dtype != np.uint8:
        display_img = ((gray - gray.min()) /
                      (gray.max() - gray.min() + 1e-10) * 255).astype(np.uint8)
    else:
        display_img = gray.copy()
    img_with_circles = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)

    COLOR_CONTROL_GRID = (0, 0, 255)
    COLOR_CONTROL_PAIR = (255, 0, 0)
    COLOR_MATCHED = (0, 255, 0)
    COLOR_UNMATCHED = (0, 165, 255)
    COLOR_NEGATIVE = (255, 0, 255)
    COLOR_CENTER = (0, 255, 255)

    radius_int = int(round(radius))

    for pos in positions:
        cx = int(round(pos['center_cropped'][0]))
        cy = int(round(pos['center_cropped'][1]))

        if pos['is_control']:
            if pos['control_type'] == '2x2_grid':
                color = COLOR_CONTROL_GRID
                thickness = 3
            else:
                color = COLOR_CONTROL_PAIR
                thickness = 3
        elif pos['is_negative_control']:
            color = COLOR_NEGATIVE
            thickness = 3
        elif pos['matched_spot'] is not None:
            color = COLOR_MATCHED
            thickness = 2
        else:
            color = COLOR_UNMATCHED
            thickness = 2

        cv2.circle(img_with_circles, (cx, cy), radius_int, color, thickness)

        cross_size = 4
        cv2.line(img_with_circles, (cx - cross_size, cy), (cx + cross_size, cy), COLOR_CENTER, 1)
        cv2.line(img_with_circles, (cx, cy - cross_size), (cx, cy + cross_size), COLOR_CENTER, 1)

    return img_with_circles


def visualize_detection(image, blobs, grid_controls, pair_controls, output_folder, suffix="", show=True):
    # (paste exactly as before)
    vis = image.copy()
    if len(vis.shape) == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    if vis.dtype != np.uint8:
        vis = (vis / vis.max() * 255).astype(np.uint8)
        if len(vis.shape) == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    for b in blobs:
        cx, cy = int(b['center'][0]), int(b['center'][1])
        is_grid = grid_controls and any(np.allclose(b['center'], g['center'], atol=2) for g in grid_controls)
        is_pair = pair_controls and any(np.allclose(b['center'], p['center'], atol=2) for p in pair_controls)

        if is_grid:
            cv2.circle(vis, (cx, cy), 14, (0, 0, 255), 3)
        elif is_pair:
            cv2.rectangle(vis, (cx-12, cy-12), (cx+12, cy+12), (255, 0, 0), 3)
        else:
            cv2.circle(vis, (cx, cy), 4, (0, 255, 0), -1)

    plt.figure(figsize=(8, 12))
    plt.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    plt.title(f"Detection{suffix}: {len(blobs)} blobs\n"
              f"Red ○ = 2×2 grid controls | Blue □ = pair controls", fontsize=12)
    plt.axis('off')
    plt.savefig(os.path.join(output_folder, f'01_detection{suffix}.png'), dpi=150, bbox_inches='tight')
    if show:
        plt.show(block=False)
    else:
        plt.close()


def visualize_result(image, positions, radius, output_folder, suffix="", show=True):
    img_circles = create_image_with_circles(image, positions, radius)

    n_matched = sum(1 for p in positions if p['matched_spot'] is not None)
    n_total = len(positions)

    plt.figure(figsize=(8, 12))
    plt.imshow(cv2.cvtColor(img_circles, cv2.COLOR_BGR2RGB))
    plt.title(f"Grid Overlay{suffix} | Matched: {n_matched}/{n_total}\n"
              f"Red=2×2 grid | Blue=pair | Magenta=neg ctrl | Green=matched | Orange=fitted",
              fontsize=11)
    plt.axis('off')
    plt.savefig(os.path.join(output_folder, f'02_grid_overlay{suffix}.png'), dpi=150, bbox_inches='tight')
    if show:
        plt.show(block=False)
    else:
        plt.close()

def visualize_heatmap(positions, n_rows, n_cols, output_folder, suffix="",
                       needs_rotation=False, negative_control_coords=None, show=True):
    """Now receives settings as arguments."""
    intensity_grid = np.full((n_rows, n_cols), np.nan)
    for pos in positions:
        if pos['roi_intensity'] is not None:
            intensity_grid[pos['row'], pos['col']] = pos['roi_intensity']

    fig_width = max(8, n_cols * 1.2)
    fig_height = max(4, n_rows * 0.8)

    plt.figure(figsize=(fig_width, fig_height))
    im = plt.imshow(intensity_grid, cmap='hot', aspect='auto')
    plt.colorbar(im, fraction=0.046, label='Inverted Intensity')

    for pos in positions:
        r, c = pos['row'], pos['col']
        if pos['is_control']:
            clr = 'cyan' if pos['control_type'] == '2x2_grid' else 'blue'
            plt.scatter(c, r, s=200, marker='s', facecolors='none', edgecolors=clr, linewidths=2)
        elif pos['is_negative_control']:
            plt.scatter(c, r, s=200, marker='s', facecolors='none', edgecolors='magenta', linewidths=2)
        elif pos['matched_spot'] is not None:
            plt.scatter(c, r, s=60, marker='o', facecolors='none', edgecolors='white', linewidths=1)
        else:
            plt.scatter(c, r, s=40, marker='x', c='gray', alpha=0.6)

    plt.xticks(range(n_cols), [chr(ord('A') + c) for c in range(n_cols)])
    plt.yticks(range(n_rows), [str(r+1) for r in range(n_rows)])

    layout_str = f"{n_rows}×{n_cols}"
    if needs_rotation:
        layout_str += " (rotated)"

    neg_str = ", ".join(negative_control_coords) if negative_control_coords else "none"

    plt.title(f'Intensity Heatmap{suffix} ({layout_str})\n'
              f'Neg Controls: {neg_str} (magenta)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, f'03_heatmap{suffix}.png'), dpi=150, bbox_inches='tight')
    if show:
        plt.show(block=False)
    else:
        plt.close()

def print_coordinate_map(n_rows, n_cols, needs_rotation, membrane_size,
                          detect_rows, detect_cols, n_spots, negative_control_coords):
    """Now receives all settings as arguments."""

    def _row_col_to_coord(row, col):
        return f"{chr(ord('A') + col)}{row + 1}"

    def _is_neg(coord):
        return coord in negative_control_coords

    layout = "ROTATED" if needs_rotation else "DIRECT"
    print(f"\n    Coordinate Map ({layout} {n_rows}×{n_cols} Layout):")
    print("    " + "─" * (n_cols * 5 + 3))
    header = "      "
    for col in range(n_cols):
        header += f"  {chr(ord('A') + col)}  "
    print(header)
    print("    " + "─" * (n_cols * 5 + 3))
    for row in range(n_rows):
        row_number = row + 1
        row_str = f"    {row_number:>2} │"
        for col in range(n_cols):
            coord = _row_col_to_coord(row, col)
            if _is_neg(coord):
                row_str += f"[{coord}]"
            else:
                row_str += f" {coord} "
        row_str += "│"
        print(row_str)
    print("    " + "─" * (n_cols * 5 + 3))
    print(f"    [{negative_control_coords[0]}], [{negative_control_coords[1]}] = Negative Controls")
    print(f"    Membrane: {membrane_size} | Detect: {detect_rows}×{detect_cols} | Output: {n_rows}×{n_cols} | Spots: {n_spots}")