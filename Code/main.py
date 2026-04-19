import numpy as np
import os

# ── Set matplotlib backend BEFORE importing plt ──
SHOW_PLOTS = False    # ← move this ABOVE the import

if not SHOW_PLOTS:
    import matplotlib
    matplotlib.use('Agg')  # non-interactive backend, no windows

import matplotlib.pyplot as plt

from processing import process_single_membrane
from visualization import print_coordinate_map
from export_csv import export_all_intensities_to_csv
from postprocessing import run_postprocessing


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         SETTINGS — CHANGE THESE                             ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# ── !! ONLY CHANGE THIS ──
ARRAY_NUMBER = "2"          # default (used when RUN_ALL = False)            

# ── Auto-set array name ──
ARRAY_NAMES = {
    "1": "NFkB",
    "2": "TGFb",
    "3": "JakStat",
    "4": "MAPK",
    "5": "AKT",
}

ARRAY_NAME = ARRAY_NAMES[ARRAY_NUMBER]
N_IMAGES = 8
ROOT_FOLDER = r"C:\Users\abdul-halim6944\OneDrive\Image Analysis Phospho Array\Cropped"

# ── Detection settings ──
MATCH_THRESHOLD_FACTOR = 0.65
FIXED_CIRCLE_AREA = 188
SAVE_OUTPUT = True


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         SETTINGS — POST-PROCESSING (same for all)           ║
# ╚════════════════════════════════════════════════════════════════════════════╝

RUN_POSTPROCESSING = True

REFERENCE_MAP = {
    1: 1,
    2: 1,
    3: 2,
    4: 2,
    5: 2,
    6: 6,
    7: 7,
    8: 8,
}

MEMBRANE_CONDITIONS = {
    1: "Liver only",
    2: "Liver + HUVEC",
    3: "Liver + HUVEC + PANC-1",
    4: "Liver + HUVEC + MiaPaCa-2",
    5: "Liver + HUVEC + SU.86.86",
    6: "PANC-1 Cancer model",
    7: "MiaPaCa-2 Cancer model",
    8: "SU.86.86 Cancer model",
}

MEMBRANES_TO_PLOT = [1, 2, 3, 4, 5]
USE_SUM = True


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         ARRAY-SPECIFIC GRID MAPS                            ║
# ╚════════════════════════════════════════════════════════════════════════════╝

ARRAY_CONFIGS = {

    # ══════════════════════════════════════════════
    # ARRAY 1: NFkB (4x8)
    # ══════════════════════════════════════════════
    #        A     B     C     D     E     F     G     H
    #   1 │ PC  │ PC  │ NC  │ NC  │ ATM │eIF2a│HDAC2│HDAC4│
    #   2 │ PC  │ PC  │ NC  │ NC  │ ATM │eIF2a│HDAC2│HDAC4│
    #   3 │IkBa│MSK1 │NFkB │ IC  │TAK1 │TBK1 │ZAP70│ PC  │
    #   4 │IkBa│MSK1 │NFkB │ IC  │TAK1 │TBK1 │ZAP70│ PC  │

    "1": {
        'positive_controls': ['A1', 'A2', 'B1', 'B2', 'H3', 'H4'],
        'negative_controls': ['C1', 'C2', 'D1', 'D2'],
        'internal_controls': ['D3', 'D4'],
        'proteins': {
            'ATM':   ['E1', 'E2'],
            'eIF2a': ['F1', 'F2'],
            'HDAC2': ['G1', 'G2'],
            'HDAC4': ['H1', 'H2'],
            'IkBa':  ['A3', 'A4'],
            'MSK1':  ['B3', 'B4'],
            'NFkB':  ['C3', 'C4'],
            'TAK1':  ['E3', 'E4'],
            'TBK1':  ['F3', 'F4'],
            'ZAP70': ['G3', 'G4'],
        },
    },

    # ══════════════════════════════════════════════
    # ARRAY 2: TGFb (4x8)
    # ══════════════════════════════════════════════
    #        A     B     C     D     E     F     G     H
    #   1 │ PC  │ PC  │ NC  │ NC  │ATF2 │C-Fos│C-Jun│SMAD1│
    #   2 │ PC  │ PC  │ NC  │ NC  │ATF2 │C-Fos│C-Jun│SMAD1│
    #   3 │SMAD2│SMAD4│SMAD5│ IC  │ NC  │ NC  │ NC  │ PC  │
    #   4 │SMAD2│SMAD4│SMAD5│ IC  │ NC  │ NC  │ NC  │ PC  │

    "2": {
        'positive_controls': ['A1', 'A2', 'B1', 'B2', 'H3', 'H4'],
        'negative_controls': ['C1', 'C2', 'D1', 'D2', 'E3', 'E4', 'F3', 'F4', 'G3', 'G4'],
        'internal_controls': ['D3', 'D4'],
        'proteins': {
            'ATF2':  ['E1', 'E2'],
            'C-Fos': ['F1', 'F2'],
            'C-Jun': ['G1', 'G2'],
            # 'SMAD1': ['H1', 'H2'],
            'SMAD2': ['A3', 'A4'],
            'SMAD4': ['B3', 'B4'],
            'SMAD5': ['C3', 'C4'],
        },
    },

    # ══════════════════════════════════════════════
    # ARRAY 3: JakStat (4x8)
    # ══════════════════════════════════════════════
    #        A     B     C     D     E     F     G     H
    #   1 │ PC  │ PC  │ NC  │EGFR │JAK1 │JAK2 │SHP1 │SHP2 │
    #   2 │ PC  │ PC  │ NC  │EGFR │JAK1 │JAK2 │SHP1 │SHP2 │
    #   3 │ Src │Stat1│Stat2│Stat3│Stat5│Stat6│TYK2 │ PC  │
    #   4 │ Src │Stat1│Stat2│Stat3│Stat5│Stat6│TYK2 │ PC  │

    "3": {
        'positive_controls': ['A1', 'A2', 'B1', 'B2'], # iremoved H3/H4 as not very consistent
        'negative_controls': ['C1', 'C2'],
        'internal_controls': [],
        'proteins': {
            'EGFR':  ['D1', 'D2'],
            'JAK1':  ['E1', 'E2'],
            'JAK2':  ['F1', 'F2'],
            'SHP1':  ['G1', 'G2'],
            'SHP2':  ['H1', 'H2'],
            'Src':   ['A3', 'A4'],
            'Stat1': ['B3', 'B4'],
            'Stat2': ['C3', 'C4'],
            'Stat3': ['D3', 'D4'],
            'Stat5': ['E3', 'E4'],
            'Stat6': ['F3', 'F4'],
            'TYK2':  ['G3', 'G4'],
        },
    },
    # ══════════════════════════════════════════════
    # ARRAY 4: MAPK (6x8)
    # ══════════════════════════════════════════════
    #        A     B     C     D     E     F     G     H
    #   1 │ PC  │ PC  │ NC  │ NC  │ IC  │CREB │ERK1/2│ IC  │
    #   2 │ PC  │ PC  │ NC  │ NC  │ IC  │CREB │ERK1/2│ IC  │
    #   3 │     │HSP27│ JNK │ MEK │MKK3 │MKK6 │MSK2 │ IC  │
    #   4 │     │HSP27│ JNK │ MEK │MKK3 │MKK6 │MSK2 │ IC  │
    #   5 │ P38 │ P53 │ IC  │RSK1 │RSK2 │ NC  │ NC  │ PC  │
    #   6 │ P38 │ P53 │ IC  │RSK1 │RSK2 │ NC  │ NC  │ PC  │

    "4": {
        'positive_controls': ['A1', 'A2', 'B1', 'B2', 'H5', 'H6'],
        'negative_controls': ['C1', 'C2', 'D1', 'D2', 'F5', 'F6', 'G5', 'G6'],
        'internal_controls': ['H1', 'H2', 'H3', 'H4', 'E1', 'E2', 'C5', 'C6'],
        'proteins': {
            'CREB':   ['F1', 'F2'],
            'ERK1/2': ['G1', 'G2'],
            'HSP27':  ['B3', 'B4'],
            'JNK':    ['C3', 'C4'],
            'MEK':    ['D3', 'D4'],
            'MKK3':   ['E3', 'E4'],
            'MKK6':   ['F3', 'F4'],
            'MSK2':   ['G3', 'G4'],
            'P38':    ['A5', 'A6'],
            'P53':    ['B5', 'B6'],
            'RSK1':   ['D5', 'D6'],
            'RSK2':   ['E5', 'E6'],
        },
    },
    # ══════════════════════════════════════════════
    # ARRAY 5: AKT (6x8)
    # ══════════════════════════════════════════════
    #        A      B     C     D     E     F      G      H
    #   1 │ PC   │ PC  │ NC  │ NC  │ AKT │AMPKa │ BAD  │4E-BP1│
    #   2 │ PC   │ PC  │ NC  │ NC  │ AKT │AMPKa │ BAD  │4E-BP1│
    #   3 │ IC   │GSK3a│GSK3b│mTOR │ p27 │ IC   │P70S6K│ PDL1 │
    #   4 │ IC   │GSK3a│GSK3b│mTOR │ p27 │ IC   │P70S6K│ PDL1 │
    #   5 │PRAS40│PTEN │RAF-1│RPS6 │ IC  │ IC   │ NC   │ PC   │
    #   6 │PRAS40│PTEN │RAF-1│RPS6 │ IC  │ IC   │ NC   │ PC   │

    "5": {
        'positive_controls': ['A1', 'A2', 'B1', 'B2', 'H5', 'H6'],
        'negative_controls': ['C1', 'C2', 'D1', 'D2', 'G5', 'G6'],
        'internal_controls': ['F3', 'F4', 'F5', 'F6', 'E5', 'E6', 'A3', 'A4'],
        'proteins': {
            'AKT':    ['E1', 'E2'],
            'AMPKa':  ['F1', 'F2'],
            'BAD':    ['G1', 'G2'],
            '4E-BP1': ['H1', 'H2'],
            'GSK3a':  ['B3', 'B4'],
            'GSK3b':  ['C3', 'C4'],
            'mTOR':   ['D3', 'D4'],
            'p27':    ['E3', 'E4'],
            'P70S6K': ['G3', 'G4'],
            'PDK1':   ['H3', 'H4'],
            'PRAS40': ['A5', 'A6'],
            'PTEN':   ['B5', 'B6'],
            'RAF-1':  ['C5', 'C6'],
            'RPS6':   ['D5', 'D6'],
        },
    },
}


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         AUTO-CONFIGURED (don't change)                      ║
# ╚════════════════════════════════════════════════════════════════════════════╝

# ── Load array-specific config ──
_config = ARRAY_CONFIGS[ARRAY_NUMBER]
POSITIVE_CONTROLS = _config['positive_controls']
NEGATIVE_CONTROLS = _config['negative_controls']
INTERNAL_CONTROLS = _config['internal_controls']
PROTEINS = _config['proteins']

# ── File paths ──
IMAGE_FOLDER = os.path.join(ROOT_FOLDER, f"{ARRAY_NUMBER}_{ARRAY_NAME}_cropped")
IMAGE_BASE_NAME = f"{ARRAY_NAME}"
IMAGE_EXTENSION = ".tif"

# ── Membrane size ──
if int(ARRAY_NUMBER) <= 3:
    MEMBRANE_SIZE = "4x8"
else:
    MEMBRANE_SIZE = "6x8"

if MEMBRANE_SIZE == "4x8":
    DETECT_ROWS = 8
    DETECT_COLS = 4
    GRID_ROWS = 4
    GRID_COLS = 8
    NEEDS_ROTATION = True
    NEGATIVE_CONTROL_COORDS = ['C1', 'C2']
else:
    DETECT_ROWS = 6
    DETECT_COLS = 8
    GRID_ROWS = 6
    GRID_COLS = 8
    NEEDS_ROTATION = False
    NEGATIVE_CONTROL_COORDS = ['C1', 'C2']

N_SPOTS = GRID_ROWS * GRID_COLS


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         HELPERS                                             ║
# ╚════════════════════════════════════════════════════════════════════════════╝

def row_col_to_coordinate(row, col):
    col_letter = chr(ord('A') + col)
    row_number = row + 1
    return f"{col_letter}{row_number}"


def is_negative_control(coordinate):
    return coordinate in NEGATIVE_CONTROL_COORDS


# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         MAIN                                                ║
# ╚════════════════════════════════════════════════════════════════════════════╝

def main():
    print("=" * 70)
    print("PHOSPHO ARRAY ANALYSIS - BATCH")
    print("=" * 70)
    print()
    print(f"  Array:     {ARRAY_NUMBER} - {ARRAY_NAME}")
    print(f"  Folder:    {IMAGE_FOLDER}")
    print(f"  Images:    {IMAGE_BASE_NAME}-1 to {IMAGE_BASE_NAME}-{N_IMAGES}")
    print(f"  Membrane:  {MEMBRANE_SIZE} → {GRID_ROWS}×{GRID_COLS} = {N_SPOTS} spots")
    print(f"  Rotation:  {'Yes (90° CCW)' if NEEDS_ROTATION else 'No'}")
    print(f"  Neg Ctrl:  {', '.join(NEGATIVE_CONTROL_COORDS)}")
    print()

    # ── Print grid map ──
    print(f"  Grid Map ({ARRAY_NAME}):")
    print(f"  Proteins:  {', '.join(PROTEINS.keys())}")
    print(f"  Pos Ctrl:  {', '.join(POSITIVE_CONTROLS)}")
    print(f"  Neg Ctrl:  {', '.join(NEGATIVE_CONTROLS)}")
    print(f"  Int Ctrl:  {', '.join(INTERNAL_CONTROLS) if INTERNAL_CONTROLS else 'none'}")
    print()

    print_coordinate_map(GRID_ROWS, GRID_COLS, NEEDS_ROTATION, MEMBRANE_SIZE,
                         DETECT_ROWS, DETECT_COLS, N_SPOTS, NEGATIVE_CONTROL_COORDS)

    if not os.path.isdir(IMAGE_FOLDER):
        print(f"\n❌ Folder not found: {IMAGE_FOLDER}")
        return

    output_folder = os.path.join(IMAGE_FOLDER, "output")
    os.makedirs(output_folder, exist_ok=True)
    print(f"\n  Output: {output_folder}")

    # ── STEP 1: Process all membranes ──
    results = {}

    for i in range(1, N_IMAGES + 1):
        suffix = f"-{i}"
        filename = f"{IMAGE_BASE_NAME}-{i}{IMAGE_EXTENSION}"
        image_file = os.path.join(IMAGE_FOLDER, filename)

        if not os.path.isfile(image_file):
            print(f"\n⚠ Not found: {filename}")
            continue

        result = process_single_membrane(
            image_file, output_folder, suffix,
            membrane_size=MEMBRANE_SIZE,
            detect_rows=DETECT_ROWS,
            detect_cols=DETECT_COLS,
            grid_rows=GRID_ROWS,
            grid_cols=GRID_COLS,
            needs_rotation=NEEDS_ROTATION,
            negative_control_coords=NEGATIVE_CONTROL_COORDS,
            match_threshold_factor=MATCH_THRESHOLD_FACTOR,
            fixed_circle_area=FIXED_CIRCLE_AREA,
            show_plots=SHOW_PLOTS,
            save_output=SAVE_OUTPUT,
            row_col_to_coordinate_fn=row_col_to_coordinate,
            is_negative_control_fn=is_negative_control,
        )

        if result is not None:
            positions, mean_area = result
            results[i] = {'positions': positions, 'mean_area': mean_area}

    # ── STEP 2: Export raw intensities ──
    if SAVE_OUTPUT and results:
        print("\n" + "=" * 60)
        print("SAVING COMBINED RESULTS")
        print("=" * 60)
        export_all_intensities_to_csv(results, output_folder,
                                      GRID_ROWS, GRID_COLS, ARRAY_NAME)

    # ── STEP 3: Post-processing ──
    if RUN_POSTPROCESSING and results:
        print("\n" + "=" * 60)
        print("REFERENCE MAP:")
        print("=" * 60)
        for m_idx in sorted(MEMBRANES_TO_PLOT):
            ref_idx = REFERENCE_MAP.get(m_idx, '?')
            ref_cond = MEMBRANE_CONDITIONS.get(ref_idx, '')
            own_cond = MEMBRANE_CONDITIONS.get(m_idx, '')
            print(f"  M{m_idx} ({own_cond})  →  ref: M{ref_idx} ({ref_cond})")

        run_postprocessing(
            all_results=results,
            proteins=PROTEINS,
            positive_controls=POSITIVE_CONTROLS,
            negative_controls=NEGATIVE_CONTROLS,
            internal_controls=INTERNAL_CONTROLS,
            reference_map=REFERENCE_MAP,
            membrane_conditions=MEMBRANE_CONDITIONS,
            membranes_to_plot=MEMBRANES_TO_PLOT,
            output_folder=output_folder,
            array_name=ARRAY_NAME,
            use_sum=USE_SUM,
        )

    # ── Summary ──
    print("\n" + "=" * 70)
    print(f"✓ BATCH COMPLETE: {len(results)}/{N_IMAGES} membranes processed")
    print(f"  Array: {ARRAY_NUMBER} - {ARRAY_NAME}")
    print(f"  Membrane: {MEMBRANE_SIZE} | Output: {GRID_ROWS}×{GRID_COLS} | Spots: {N_SPOTS}")
    print(f"  Proteins: {', '.join(PROTEINS.keys())}")
    if RUN_POSTPROCESSING:
        print(f"  Post-processing: ✓")
        print(f"  Membranes plotted: {MEMBRANES_TO_PLOT}")
    print("=" * 70)

    for i in sorted(results.keys()):
        n_matched = sum(1 for p in results[i]['positions'] if p['matched_spot'] is not None)
        print(f"  {IMAGE_BASE_NAME}-{i}: {n_matched}/{N_SPOTS} matched")




if __name__ == "__main__":
    main()

# ╔════════════════════════════════════════════════════════════════════════════╗
# ║                         RUN                                                  ║
# ╚════════════════════════════════════════════════════════════════════════════╝

def run_single_array(array_number):
    """Run one array with all settings."""
    global ARRAY_NUMBER, ARRAY_NAME, POSITIVE_CONTROLS, NEGATIVE_CONTROLS
    global INTERNAL_CONTROLS, PROTEINS, IMAGE_FOLDER, IMAGE_BASE_NAME
    global IMAGE_EXTENSION, MEMBRANE_SIZE, DETECT_ROWS, DETECT_COLS
    global GRID_ROWS, GRID_COLS, NEEDS_ROTATION, NEGATIVE_CONTROL_COORDS, N_SPOTS

    ARRAY_NUMBER = str(array_number)
    ARRAY_NAME = ARRAY_NAMES[ARRAY_NUMBER]

    _config = ARRAY_CONFIGS[ARRAY_NUMBER]
    POSITIVE_CONTROLS = _config['positive_controls']
    NEGATIVE_CONTROLS = _config['negative_controls']
    INTERNAL_CONTROLS = _config['internal_controls']
    PROTEINS = _config['proteins']

    IMAGE_FOLDER = os.path.join(ROOT_FOLDER, f"{ARRAY_NUMBER}_{ARRAY_NAME}_cropped")
    IMAGE_BASE_NAME = ARRAY_NAME
    IMAGE_EXTENSION = ".tif"

    if int(ARRAY_NUMBER) <= 3:
        MEMBRANE_SIZE = "4x8"
    else:
        MEMBRANE_SIZE = "6x8"

    if MEMBRANE_SIZE == "4x8":
        DETECT_ROWS = 8
        DETECT_COLS = 4
        GRID_ROWS = 4
        GRID_COLS = 8
        NEEDS_ROTATION = True
        NEGATIVE_CONTROL_COORDS = ['C1', 'C2']
    else:
        DETECT_ROWS = 6
        DETECT_COLS = 8
        GRID_ROWS = 6
        GRID_COLS = 8
        NEEDS_ROTATION = False
        NEGATIVE_CONTROL_COORDS = ['C1', 'C2']

    N_SPOTS = GRID_ROWS * GRID_COLS

    main()


if __name__ == "__main__":
    RUN_ALL = False    # ← True = all 5, False = single

    if RUN_ALL:
        for arr_num in [1, 2, 3, 4, 5]:
            print(f"\n{'#'*70}")
            print(f"#  RUNNING ARRAY {arr_num}: {ARRAY_NAMES[str(arr_num)]}")
            print(f"{'#'*70}\n")
            run_single_array(arr_num)

        print(f"\n{'#'*70}")
        print(f"#  ALL 5 ARRAYS COMPLETE")
        print(f"{'#'*70}")
    else:
        main()