import cv2
from matplotlib import image
import numpy as np
import os
import json

from detection import detect_all_blobs
from controls import find_controls
from grid_generation import generate_grid_with_row_col_fitting
from grid_transform import transform_to_output_grid
from measurement import measure_intensities
from visualization import (create_image_with_circles, visualize_detection,
                           visualize_result, visualize_heatmap)


def area_to_radius(area):
    return np.sqrt(area / np.pi)


def process_single_membrane(image_file, output_folder, suffix,
                             membrane_size, detect_rows, detect_cols,
                             grid_rows, grid_cols, needs_rotation,
                             negative_control_coords, match_threshold_factor,
                             fixed_circle_area, show_plots, save_output,
                             row_col_to_coordinate_fn, is_negative_control_fn):

    print(f"\n{'#'*70}")
    print(f"# PROCESSING: {os.path.basename(image_file)}  (suffix: {suffix})")
    print(f"{'#'*70}")

    image = cv2.imread(image_file, cv2.IMREAD_UNCHANGED)
    if image is None:
        print(f"\n❌ Could not read: {image_file}")
        return None

    print(f"\n  ✓ Loaded: {image.shape[1]}×{image.shape[0]} px, dtype={image.dtype}")
    gray_original = image

    # STEP 1: DETECT
    print("\n" + "=" * 60)
    print("STEP 1: DETECT BLOBS")
    print("=" * 60)

    all_blobs, gray = detect_all_blobs(image)
    print(f"    Found {len(all_blobs)} blobs")

    if all_blobs:
        intensities = [b['intensity'] for b in all_blobs]
        areas = [b['area'] for b in all_blobs]
        print(f"    Intensity: min={min(intensities):.0f}, max={max(intensities):.0f}, "
              f"mean={np.mean(intensities):.0f}")
        print(f"    Area: min={min(areas):.0f}, max={max(areas):.0f}, "
              f"median={np.median(areas):.0f}")

    # STEP 2: FIND CONTROLS
    print("\n" + "=" * 60)
    print("STEP 2: FIND CONTROLS")
    print("=" * 60)

    expected_pair = 'horizontal' if membrane_size == "4x8" else 'vertical'
    grid_controls, pair_controls, pair_type = find_controls(all_blobs, expected_pair_type=expected_pair)

    if grid_controls is None:
        print("\n    ✗ No controls found!")
        visualize_detection(image, all_blobs, None, None, output_folder, suffix, show_plots)
        return None

    print(f"    ✓ Found 2×2 grid + {pair_type} pair controls")

    for i, gc in enumerate(grid_controls):
        print(f"      Grid {i+1}: pos=({gc['center'][0]:.0f},{gc['center'][1]:.0f}) "
              f"intensity={gc['intensity']:.1f} area={gc['area']:.1f}")
    for i, pc in enumerate(pair_controls):
        print(f"      Pair {i+1}: pos=({pc['center'][0]:.0f},{pc['center'][1]:.0f}) "
              f"intensity={pc['intensity']:.1f} area={pc['area']:.1f}")

    control_areas = [b['area'] for b in grid_controls + pair_controls]
    mean_area = np.mean(control_areas)

    if fixed_circle_area is not None:
        radius = area_to_radius(fixed_circle_area)
        print(f"    Control area mean: {mean_area:.1f} px²")
        print(f"    Using FIXED area: {fixed_circle_area} px² → radius: {radius:.2f} px")
    else:
        radius = area_to_radius(mean_area)
        print(f"    Control area mean: {mean_area:.1f} px² → radius: {radius:.2f} px")

    control_ids = set(id(b) for b in grid_controls + pair_controls)

    if all_blobs:
        areas_arr = np.array([b['area'] for b in all_blobs])
        median_area = np.median(areas_arr)
        blobs = [b for b in all_blobs
                 if abs(b['area'] - median_area) / median_area < 1.5
                 or id(b) in control_ids]
        n_removed = len(all_blobs) - len(blobs)
        n_protected = sum(1 for b in all_blobs
                         if abs(b['area'] - median_area) / median_area >= 1.5
                         and id(b) in control_ids)
        print(f"\n    Area filter: {len(all_blobs)} → {len(blobs)} blobs "
              f"(removed {n_removed}, protected {n_protected} controls)")
    else:
        blobs = all_blobs

    grid_center = np.mean([b['center'] for b in grid_controls], axis=0)
    pair_center = np.mean([b['center'] for b in pair_controls], axis=0)
    ctrl_dist = np.linalg.norm(grid_center - pair_center)
    print(f"    Grid-pair distance: {ctrl_dist:.1f} px")
    
    visualize_detection(image, blobs, grid_controls, pair_controls, output_folder, suffix, show_plots)

    # STEP 3: GRID + MEASURE
    print("\n" + "=" * 60)
    print("STEP 3: GENERATE GRID & MEASURE")
    print("=" * 60)

    grid_info = generate_grid_with_row_col_fitting(
        blobs, grid_controls, pair_controls, pair_type,
        detect_rows, detect_cols, match_threshold_factor
    )

    positions = grid_info['positions']
    positions = measure_intensities(gray_original, positions, radius)
    positions = transform_to_output_grid(
        positions, detect_rows, detect_cols, grid_rows, grid_cols,
        needs_rotation, row_col_to_coordinate_fn, is_negative_control_fn
    )

    n_matched = sum(1 for p in positions if p['matched_spot'] is not None)
    n_total = len(positions)

    print(f"\n    Grid: {grid_rows}×{grid_cols} = {n_total} spots")
    print(f"    Matched: {n_matched}/{n_total}")
    print(f"    Spacing: {grid_info['spacing_x']:.1f} × {grid_info['spacing_y']:.1f} px")
    print(f"    Angle: {grid_info['angle_deg']:.2f}°")
    if grid_info['needs_flip']:
        print(f"    ⚠ Orientation was flipped")
    print(f"    Pair type: {grid_info['pair_type']}")
    if needs_rotation:
        print(f"    Rotation: 90° CCW applied")
    else:
        print(f"    Rotation: none")

    controls = [p for p in positions if p['is_control']]
    ctrl_coords = sorted([p['coordinate'] for p in controls])
    print(f"    Controls: {', '.join(ctrl_coords)}")

    neg_controls = [p for p in positions if p['is_negative_control']]
    if neg_controls:
        neg_str = ", ".join([f"{p['coordinate']}={p['roi_intensity']:.1f}"
                             for p in neg_controls if p['roi_intensity'] is not None])
        print(f"    Neg controls: {neg_str}")


        visualize_result(gray_original, positions, radius, output_folder, suffix, show_plots)
        visualize_heatmap(positions, grid_rows, grid_cols, output_folder, suffix,
                      needs_rotation, negative_control_coords, show_plots)

    if save_output:
        img_circles = create_image_with_circles(gray_original, positions, radius)
        cv2.imwrite(os.path.join(output_folder, f'membrane_with_circles{suffix}.png'), img_circles)
        print(f"    Saved: membrane_with_circles{suffix}.png")

        info = {
            'source_image': os.path.basename(image_file),
            'suffix': suffix,
            'membrane_size': membrane_size,
            'needs_rotation': needs_rotation,
            'pair_type': grid_info['pair_type'],
            'grid_rows': grid_rows,
            'grid_cols': grid_cols,
            'circle_radius': float(radius),
            'mean_control_area': float(mean_area),
            'spacing_x': float(grid_info['spacing_x']),
            'spacing_y': float(grid_info['spacing_y']),
            'angle_deg': float(grid_info['angle_deg']),
            'n_matched': n_matched,
            'n_total': n_total,
            'n_blobs_detected': len(all_blobs),
            'n_blobs_after_filter': len(blobs),
            'intensity_mode': 'INVERTED (dark=high, bright=low)',
            'positions': [
                {
                    'coordinate': p['coordinate'],
                    'row': p['row'],
                    'col': p['col'],
                    'center_x': float(p['center_cropped'][0]),
                    'center_y': float(p['center_cropped'][1]),
                    'is_control': p['is_control'],
                    'control_type': p['control_type'],
                    'is_negative_control': p['is_negative_control'],
                    'intensity_mean': p['roi_intensity'],
                    'intensity_total': p['roi_total'],
                    'pixel_count': p['roi_pixels'],
                    'spot_detected': p['matched_spot'] is not None,
                }
                for p in positions
            ],
        }

        with open(os.path.join(output_folder, f'analysis_info{suffix}.json'), 'w') as f:
            json.dump(info, f, indent=2)
        print(f"    Saved: analysis_info{suffix}.json")

    return positions, mean_area