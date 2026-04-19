import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
import os
import csv


def get_intensity_at_coord(positions, coord, use_sum=True):
    """Get intensity at a coordinate from positions list."""
    for p in positions:
        if p['coordinate'] == coord:
            return p['roi_total'] if use_sum else p['roi_intensity']
    return None


def get_average_intensity(positions, coords, use_sum=True):
    """Average intensity across multiple coordinates."""
    values = []
    for coord in coords:
        val = get_intensity_at_coord(positions, coord, use_sum)
        if val is not None:
            values.append(val)
    return np.mean(values) if values else None


def analyze_all_membranes(all_results, proteins, positive_controls, negative_controls,
                           internal_controls, use_sum=True):
    """Extract averages for all proteins and controls from each membrane."""
    analyzed = {}

    for membrane_idx, data in all_results.items():
        positions = data['positions']

        result = {
            'pos_ctrl_avg': get_average_intensity(positions, positive_controls, use_sum),
            'neg_ctrl_avg': get_average_intensity(positions, negative_controls, use_sum),
            'int_ctrl_avg': get_average_intensity(positions, internal_controls, use_sum) if internal_controls else None,
            'proteins': {},
        }

        for protein_name, coords in proteins.items():
            result['proteins'][protein_name] = get_average_intensity(positions, coords, use_sum)

        analyzed[membrane_idx] = result

    return analyzed


def normalize_with_bg(analyzed, ref_idx):
    """
    Normalized = (protein - neg_own) × (pos_ref - neg_ref) / (pos_own - neg_own)
    """
    ref = analyzed.get(ref_idx)
    if ref is None:
        print(f"  ⚠ Reference array {ref_idx} not found!")
        return None

    pos_ref = ref['pos_ctrl_avg']
    neg_ref = ref['neg_ctrl_avg']

    if pos_ref is None or neg_ref is None:
        print(f"  ⚠ Reference array {ref_idx} missing controls!")
        return None

    ref_factor = pos_ref - neg_ref
    if ref_factor == 0:
        print(f"  ⚠ Reference array {ref_idx}: pos - neg = 0!")
        return None

    all_norm = {}

    for membrane_idx, data in analyzed.items():
        pos_own = data['pos_ctrl_avg']
        neg_own = data['neg_ctrl_avg']

        if pos_own is None or neg_own is None:
            all_norm[membrane_idx] = None
            continue

        own_factor = pos_own - neg_own
        if own_factor == 0:
            all_norm[membrane_idx] = None
            continue

        norm = {}
        for protein_name, protein_avg in data['proteins'].items():
            if protein_avg is not None:
                norm[protein_name] = (protein_avg - neg_own) * ref_factor / own_factor
            else:
                norm[protein_name] = None

        # Controls normalized too
        norm['_Positive_Control'] = (pos_own - neg_own) * ref_factor / own_factor
        norm['_Negative_Control'] = 0.0

        if data['int_ctrl_avg'] is not None:
            norm['_Internal_Control'] = (data['int_ctrl_avg'] - neg_own) * ref_factor / own_factor
        else:
            norm['_Internal_Control'] = None

        all_norm[membrane_idx] = norm

    return all_norm

def normalize_with_bg_clamped(all_norm):
    """Clamp all negative normalized values to zero."""
    all_clamped = {}

    for membrane_idx, norm in all_norm.items():
        if norm is None:
            all_clamped[membrane_idx] = None
            continue

        clamped = {}
        for key, val in norm.items():
            if val is not None:
                clamped[key] = max(0, val)
            else:
                clamped[key] = None

        all_clamped[membrane_idx] = clamped

    return all_clamped

def calculate_fold_increase(all_norm, ref_idx):
    """
    Fold = normalized_protein / normalized_protein_at_reference
    """
    ref_norm = all_norm.get(ref_idx)
    if ref_norm is None:
        print(f"  ⚠ Reference array {ref_idx} has no normalized values!")
        return None

    all_fold = {}

    for membrane_idx, norm in all_norm.items():
        if norm is None:
            all_fold[membrane_idx] = None
            continue

        fold = {}
        for key, own_val in norm.items():
            ref_val = ref_norm.get(key, None)
            if own_val is not None and ref_val is not None:
                if ref_val != 0:
                        fold[key] = own_val / ref_val
                else:
                        fold[key] = 0.0      # ref is zero → show 0
            else:
                    fold[key] = 0.0

        all_fold[membrane_idx] = fold

    return all_fold

def export_postprocessing_csv(analyzed, all_norm_by_ref, all_fold_by_ref,
                               reference_map, membrane_conditions, proteins,
                               membranes_to_plot, output_folder, array_name):
    """Export one CSV with raw averages, normalized, and fold increase."""

    protein_names = list(proteins.keys())
    rows = []

    # ══════════════════════════════════════════════
    # SECTION 1: Raw Averages
    # ══════════════════════════════════════════════
    rows.append(['SECTION 1: RAW AVERAGES (from circle measurements)'])
    rows.append([])

    header1 = ['Membrane', 'Condition', 'Pos_Ctrl', 'Neg_Ctrl', 'Int_Ctrl']
    header1.extend(protein_names)
    rows.append(header1)

    for m_idx in sorted(analyzed.keys()):
        if m_idx not in membranes_to_plot:
            continue
        data = analyzed[m_idx]
        row = [
            m_idx,
            membrane_conditions.get(m_idx, ''),
            f"{data['pos_ctrl_avg']:.2f}" if data['pos_ctrl_avg'] is not None else '',
            f"{data['neg_ctrl_avg']:.2f}" if data['neg_ctrl_avg'] is not None else '',
            f"{data['int_ctrl_avg']:.2f}" if data['int_ctrl_avg'] is not None else '',
        ]
        for pname in protein_names:
            val = data['proteins'].get(pname, None)
            row.append(f"{val:.2f}" if val is not None else '')
        rows.append(row)

    rows.append([])
    rows.append([])

    # ══════════════════════════════════════════════
    # SECTION 2: Normalized — GROUPED BY REFERENCE
    # ══════════════════════════════════════════════
    rows.append(['SECTION 2: NORMALIZED WITH BG SUBTRACTION (grouped by reference)'])
    rows.append(['Formula: (protein - neg_own) x (pos_ref - neg_ref) / (pos_own - neg_own)'])
    rows.append(['All membranes in a group use the SAME reference for direct comparison'])
    rows.append([])

    header2 = ['Membrane', 'Condition', 'Reference', 'Role', 'Pos_Ctrl', 'Neg_Ctrl', 'Int_Ctrl']
    header2.extend(protein_names)
    rows.append(header2)

    # Group membranes by their reference
    ref_groups = {}
    for m_idx in sorted(membranes_to_plot):
        ref_idx = reference_map.get(m_idx)
        if ref_idx is None:
            continue
        if ref_idx not in ref_groups:
            ref_groups[ref_idx] = []
        ref_groups[ref_idx].append(m_idx)

    for ref_idx in sorted(ref_groups.keys()):
        all_norm = all_norm_by_ref.get(ref_idx, {})
        if not all_norm:
            continue

        ref_cond = membrane_conditions.get(ref_idx, f'M{ref_idx}')
        rows.append([f'--- Reference: M{ref_idx} ({ref_cond}) ---'])

        # Always show the reference first
        members = ref_groups[ref_idx]
        ordered = []
        if ref_idx in members:
            ordered.append(ref_idx)
        for m in members:
            if m != ref_idx:
                ordered.append(m)
        # Also show reference even if not in membranes_to_plot
        if ref_idx not in ordered:
            ordered.insert(0, ref_idx)

        for m_idx in ordered:
            norm = all_norm.get(m_idx)
            if norm is None:
                continue

            is_ref = (m_idx == ref_idx)
            role = "REFERENCE" if is_ref else "sample"

            neg_norm = norm.get('_Negative_Control', None)
            int_norm = norm.get('_Internal_Control', None)

            row = [
                m_idx,
                membrane_conditions.get(m_idx, ''),
                f"M{ref_idx}",
                role,
                '',
                f"{neg_norm:.2f}" if neg_norm is not None else '0.00',
                f"{int_norm:.2f}" if int_norm is not None else '',
            ]
            for pname in protein_names:
                val = norm.get(pname, None)
                row.append(f"{val:.2f}" if val is not None else '')
            rows.append(row)

        rows.append([])

    rows.append([])

    # ══════════════════════════════════════════════
    # SECTION 3: Fold Increase — GROUPED BY REFERENCE
    # ══════════════════════════════════════════════
    rows.append(['SECTION 3: FOLD INCREASE (grouped by reference)'])
    rows.append(['Formula: normalized_protein / normalized_protein_at_reference'])
    rows.append(['Both numerator and denominator use the SAME reference for normalization'])
    rows.append(['Fold = 1.0 means same as reference | >1.0 = increased | <1.0 = decreased'])
    rows.append([])

    header3 = ['Membrane', 'Condition', 'Reference', 'Role', 'Pos_Ctrl', 'Neg_Ctrl', 'Int_Ctrl']
    header3.extend(protein_names)
    rows.append(header3)

    for ref_idx in sorted(ref_groups.keys()):
        all_fold = all_fold_by_ref.get(ref_idx, {})
        if not all_fold:
            continue

        ref_cond = membrane_conditions.get(ref_idx, f'M{ref_idx}')
        rows.append([f'--- Reference: M{ref_idx} ({ref_cond}) ---'])

        members = ref_groups[ref_idx]
        ordered = []
        if ref_idx in members:
            ordered.append(ref_idx)
        for m in members:
            if m != ref_idx:
                ordered.append(m)
        if ref_idx not in ordered:
            ordered.insert(0, ref_idx)

        for m_idx in ordered:
            fold = all_fold.get(m_idx)
            if fold is None:
                continue

            is_ref = (m_idx == ref_idx)
            role = "REFERENCE" if is_ref else "sample"

            pos_fold = fold.get('_Positive_Control', None)
            neg_fold = fold.get('_Negative_Control', None)
            int_fold = fold.get('_Internal_Control', None)

            row = [
                m_idx,
                membrane_conditions.get(m_idx, ''),
                f"M{ref_idx}",
                role,
                f"{pos_fold:.4f}" if pos_fold is not None else '',
                f"{neg_fold:.4f}" if neg_fold is not None else '0.0000',
                f"{int_fold:.4f}" if int_fold is not None else '',
            ]
            for pname in protein_names:
                val = fold.get(pname, None)
                if val is not None:
                    arrow = " ↑" if val > 1.05 else " ↓" if val < 0.95 else " ="
                    row.append(f"{val:.4f}{arrow}")
                else:
                    row.append('')
            rows.append(row)

        rows.append([])

    # Write CSV
    csv_path = os.path.join(output_folder, f'{array_name}_postprocessing.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"    Saved: {csv_path}")
    return csv_path


# def plot_fold_change_heatmap(all_fold_by_ref, reference_map, membrane_conditions,
#                               proteins, membranes_to_plot, output_folder, array_name,
#                               mode="raw"):
#     """
#     Single heatmap: fold change per membrane relative to its reference.
#     mode: "raw" = unclamped, "clamped" = negatives set to zero
#     """

#     protein_names = list(proteins.keys())
#     n_proteins = len(protein_names)

#     fold_matrix = []
#     labels = []
#     ref_rows = []
#     separator_rows = []

#     ref_groups = {}
#     for m_idx in sorted(membranes_to_plot):
#         ref_idx = reference_map.get(m_idx)
#         if ref_idx is None:
#             continue
#         if ref_idx not in ref_groups:
#             ref_groups[ref_idx] = []
#         ref_groups[ref_idx].append(m_idx)

#     row_count = 0
#     for group_idx, ref_idx in enumerate(sorted(ref_groups.keys())):
#         all_fold = all_fold_by_ref.get(ref_idx, {})
#         if not all_fold:
#             continue

#         if group_idx > 0:
#             separator_rows.append(row_count)

#         members = ref_groups[ref_idx]
#         ordered = []
#         if ref_idx in members:
#             ordered.append(ref_idx)
#         for m in members:
#             if m != ref_idx:
#                 ordered.append(m)
#         if ref_idx not in ordered:
#             ordered.insert(0, ref_idx)

#         for m_idx in ordered:
#             fold = all_fold.get(m_idx)
#             if fold is None:
#                 continue

#             row = []
#             for pname in protein_names:
#                 val = fold.get(pname, None)
#                 row.append(val if val is not None else 0.0)
#             fold_matrix.append(row)

#             is_ref = (m_idx == ref_idx)
#             own_cond = membrane_conditions.get(m_idx, f'M{m_idx}')

#             if is_ref:
#                 labels.append(f"M{m_idx}: {own_cond}  [REF]")
#                 ref_rows.append(row_count)
#             else:
#                 labels.append(f"M{m_idx}: {own_cond}  (vs M{ref_idx})")

#             row_count += 1

#     if not fold_matrix:
#         print(f"  ⚠ No data for fold change heatmap ({mode})")
#         return

#     fold_matrix = np.array(fold_matrix)

#     fig_width = max(12, n_proteins * 1.5)
#     fig_height = max(5, len(labels) * 0.9)
#     fig, ax = plt.subplots(figsize=(fig_width, fig_height))

#     # Handle negative values in colormap
#     all_vals = fold_matrix.flatten()
#     has_negative = np.any(all_vals < 0)

#     if has_negative and mode == "raw":
#         # Diverging with negative support
#         val_min = min(-0.5, np.nanmin(all_vals) - 0.1)
#         val_max = max(2.0, np.nanmax(all_vals) + 0.1)
#         norm_colors = mcolors.TwoSlopeNorm(vmin=val_min, vcenter=1.0, vmax=val_max)
#     else:
#         fold_max = max(2.0, np.nanmax(np.abs(all_vals - 1.0)) + 1.0)
#         fold_min = max(0, 2.0 - fold_max)
#         norm_colors = mcolors.TwoSlopeNorm(vmin=fold_min, vcenter=1.0, vmax=fold_max)

#     im = ax.imshow(fold_matrix, cmap='RdBu_r', aspect='auto', norm=norm_colors)

#     ax.set_xticks(range(n_proteins))
#     ax.set_xticklabels(protein_names, rotation=45, ha='right', fontsize=10, fontweight='bold')
#     ax.set_yticks(range(len(labels)))
#     ax.set_yticklabels(labels, fontsize=9)

#     for r in ref_rows:
#         ax.get_yticklabels()[r].set_fontweight('bold')
#         ax.get_yticklabels()[r].set_color('green')

#     for sep in separator_rows:
#         ax.axhline(y=sep - 0.5, color='black', linewidth=2, linestyle='-')

#     for r in ref_rows:
#         rect = Rectangle((-0.5, r - 0.5), n_proteins, 1,
#                          linewidth=2.5, edgecolor='green', facecolor='none', linestyle='--')
#         ax.add_patch(rect)

#     for i in range(len(labels)):
#         for j in range(n_proteins):
#             val = fold_matrix[i, j]
#             bg_intensity = abs(val - 1.0)
#             max_range = max(abs(norm_colors.vmin - 1.0), abs(norm_colors.vmax - 1.0))
#             text_color = 'white' if bg_intensity > max_range * 0.5 else 'black'

#             if val > 1.05:
#                 arrow = "↑"
#             elif val < 0.95:
#                 arrow = "↓"
#             else:
#                 arrow = ""

#             # Flag negative values
#             if  val < 0:
#                 display = f'{val:.2f}↓'
#                 text_color = 'yellow'
#             else:
#                 display = f'{val:.2f}{arrow}'

#             ax.text(j, i, display, ha='center', va='center',
#                     fontsize=8, color=text_color,
#                     fontweight='bold' if abs(val - 1.0) > 0.5 else 'normal')

#     cbar = plt.colorbar(im, ax=ax, label='Fold Change', shrink=0.8)
#     cbar.ax.axhline(y=1.0, color='black', linewidth=1.5, linestyle='--')

#     mode_label = "Raw (with negatives)" if mode == "raw" else "Clamped (negatives → 0)"
#     ax.set_title(f'{array_name} — Fold Change Heatmap [{mode_label}]\n'
#                  f'Blue = decreased | White = no change (1.0) | Red = increased\n'
#                  f'Green dashed = reference array',
#                  fontsize=12, fontweight='bold', pad=15)

#     plt.tight_layout()

#     suffix = "_raw" if mode == "raw" else "_clamped"
#     path = os.path.join(output_folder, f'{array_name}_fold_change_heatmap{suffix}.png')
#     plt.savefig(path, dpi=200, bbox_inches='tight')
#     plt.close()
#     print(f"    Saved: {path}")

def plot_fold_change_barchart(all_fold_by_ref, reference_map, membrane_conditions,
                               proteins, membranes_to_plot, output_folder, array_name,
                               mode="raw"):
    """Horizontal bar chart of fold change. mode: 'raw' or 'clamped'."""

    protein_names = list(proteins.keys())
    n_proteins = len(protein_names)

    plot_data = []

    for m_idx in sorted(membranes_to_plot):
        ref_idx = reference_map.get(m_idx)
        if ref_idx is None:
            continue
        if m_idx == ref_idx:
            continue

        all_fold = all_fold_by_ref.get(ref_idx, {})
        fold = all_fold.get(m_idx)
        if fold is None:
            continue

        plot_data.append((m_idx, ref_idx, fold))

    if not plot_data:
        print(f"  ⚠ No data for fold change bar chart ({mode})")
        return

    n_bars = len(plot_data)

    fig, ax = plt.subplots(figsize=(14, max(6, n_proteins * 0.8)))

    y = np.arange(n_proteins)
    bar_height = 0.8 / n_bars
    colors = plt.cm.tab10(np.linspace(0, 1, min(n_bars, 10)))

    min_val = 0
    max_val = 0

    for bar_idx, (m_idx, ref_idx, fold) in enumerate(plot_data):
        values = []
        for pname in protein_names:
            val = fold.get(pname, None)
            values.append(val if val is not None else 0)

        min_val = min(min_val, min(values))
        max_val = max(max_val, max(values))

        offset = (bar_idx - n_bars / 2 + 0.5) * bar_height
        own_cond = membrane_conditions.get(m_idx, f'M{m_idx}')
        label = f'M{m_idx}: {own_cond} (vs M{ref_idx})'

        bars = ax.barh(y + offset, values, bar_height * 0.9,
                       label=label, color=colors[bar_idx % len(colors)],
                       edgecolor='white', linewidth=0.5)

        for bar_rect, val in zip(bars, values):
            if val != 0:
                x_pos = bar_rect.get_width()
                # Color negative values red
                txt_color = 'red' if val < 0 else 'black'
                if x_pos >= 0:
                    ax.text(x_pos + 0.02, bar_rect.get_y() + bar_rect.get_height() / 2,
                            f'{val:.2f}', ha='left', va='center', fontsize=7, color=txt_color)
                else:
                    ax.text(x_pos - 0.02, bar_rect.get_y() + bar_rect.get_height() / 2,
                            f'{val:.2f}', ha='right', va='center', fontsize=7, color=txt_color)

    ax.axvline(x=1.0, color='red', linestyle='--', linewidth=2, alpha=0.8,
               label='Reference = 1.0')

    # Show zero line if there are negatives
    if min_val < 0 and mode == "raw":
        ax.axvline(x=0, color='gray', linestyle=':', linewidth=1, alpha=0.5,
                   label='Zero')

    ax.set_yticks(y)
    ax.set_yticklabels(protein_names, fontsize=11, fontweight='bold')
    ax.set_xlabel('Fold Change', fontsize=12)

    mode_label = "Raw (with negatives)" if mode == "raw" else "Clamped (negatives → 0)"
    ax.set_title(f'{array_name} — Fold Change vs Reference [{mode_label}]\n'
                 f'Red dashed = reference (1.0) | Each bar relative to its own reference',
                 fontsize=13, fontweight='bold', pad=15)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
    ax.grid(axis='x', alpha=0.3)
    ax.invert_yaxis()

    plt.tight_layout()

    suffix = "_raw" if mode == "raw" else "_clamped"
    path = os.path.join(output_folder, f'{array_name}_fold_change_barchart{suffix}.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")

def plot_fold_change_centered_bar(all_fold_by_ref, reference_map, membrane_conditions,
                                    proteins, membranes_to_plot, output_folder, array_name,
                                    mode="raw"):
    """
    Horizontal bar chart centered at 1.0 — ALL membranes in one plot.
    Bars go LEFT for decreased, RIGHT for increased.
    Red = increased, Blue = decreased.
    Grouped by protein, one bar per membrane.
    """

    protein_names = list(proteins.keys())
    n_proteins = len(protein_names)

    # Collect non-reference membranes
    plot_data = []
    for m_idx in sorted(membranes_to_plot):
        ref_idx = reference_map.get(m_idx)
        if ref_idx is None:
            continue
        if m_idx == ref_idx:
            continue

        all_fold = all_fold_by_ref.get(ref_idx, {})
        fold = all_fold.get(m_idx)
        if fold is None:
            continue

        plot_data.append((m_idx, ref_idx, fold))

    if not plot_data:
        print(f"  ⚠ No data for centered bar chart ({mode})")
        return

    n_membranes = len(plot_data)

    # ── Sort proteins by average fold change (descending) ──
    avg_fold = []
    for pname in protein_names:
        vals = []
        for m_idx, ref_idx, fold in plot_data:
            val = fold.get(pname, None)
            if val is not None:
                vals.append(val)
        avg_fold.append(np.mean(vals) if vals else 1.0)

    sort_idx = np.argsort(avg_fold)[::-1]  # descending
    sorted_proteins = [protein_names[i] for i in sort_idx]

    # ── Figure size ──
    bar_height = 0.7 / n_membranes
    group_height = bar_height * n_membranes + 0.3
    fig_height = max(8, n_proteins * group_height + 2)
    fig, ax = plt.subplots(figsize=(12, fig_height))

    y_positions = np.arange(n_proteins)
    colors = plt.cm.tab10(np.linspace(0, 1, min(n_membranes, 10)))

    # ── Draw bars ──
    for bar_idx, (m_idx, ref_idx, fold) in enumerate(plot_data):

        values = []
        for pname in sorted_proteins:
            val = fold.get(pname, None)
            values.append(val if val is not None else 0.0)

        values = np.array(values)
        bar_widths = values - 1.0
        offset = (bar_idx - n_membranes / 2 + 0.5) * bar_height

        own_cond = membrane_conditions.get(m_idx, f'M{m_idx}')
        label = f'M{m_idx}: {own_cond} (vs M{ref_idx})'

        # Color each bar by direction
        bar_colors = []
        for val in values:
            if val > 1.05:
                # Use membrane color but tinted red
                bar_colors.append(colors[bar_idx % len(colors)])
            elif val < 0.95:
                bar_colors.append(colors[bar_idx % len(colors)])
            else:
                bar_colors.append(colors[bar_idx % len(colors)])

        bars = ax.barh(y_positions + offset, bar_widths, left=1.0,
                       height=bar_height * 0.9, color=colors[bar_idx % len(colors)],
                       edgecolor='white', linewidth=0.3, label=label, alpha=0.85)

        # Value labels
        for i, (bar_rect, val) in enumerate(zip(bars, values)):
            if abs(val - 1.0) > 0.03:  # skip labels for ~1.0
                x_pos = val
                if val >= 1.0:
                    ax.text(x_pos + 0.02,
                            y_positions[i] + offset,
                            f'{val:.2f}', ha='left', va='center',
                            fontsize=6, fontweight='bold')
                else:
                    ax.text(x_pos - 0.02,
                            y_positions[i] + offset,
                            f'{val:.2f}', ha='right', va='center',
                            fontsize=6, fontweight='bold')

    # ── Reference line at 1.0 ──
    ax.axvline(x=1.0, color='black', linewidth=2, linestyle='-', zorder=5)

    # ── Protein labels ──
    ax.set_yticks(y_positions)

    # Color protein labels by average direction
    protein_label_colors = []
    for pname in sorted_proteins:
        vals = []
        for m_idx, ref_idx, fold in plot_data:
            val = fold.get(pname, None)
            if val is not None:
                vals.append(val)
        avg = np.mean(vals) if vals else 1.0
        if avg > 1.05:
            protein_label_colors.append('#D32F2F')
        elif avg < 0.95:
            protein_label_colors.append('#1565C0')
        else:
            protein_label_colors.append('#333333')

    ax.set_yticklabels(sorted_proteins, fontsize=10, fontweight='bold')
    for tick_label, color in zip(ax.get_yticklabels(), protein_label_colors):
        tick_label.set_color(color)

    ax.invert_yaxis()

    # ── Shade background ──
    x_min, x_max = ax.get_xlim()
    ax.axvspan(x_min, 1.0, alpha=0.04, color='blue', zorder=0)
    ax.axvspan(1.0, x_max, alpha=0.04, color='red', zorder=0)

    # ── Direction labels ──
    ax.text(x_min + (1.0 - x_min) * 0.5, -0.9, '← Decreased',
            fontsize=11, color='#1565C0', fontweight='bold',
            ha='center', va='bottom')
    ax.text(1.0 + (x_max - 1.0) * 0.5, -0.9, 'Increased →',
            fontsize=11, color='#D32F2F', fontweight='bold',
            ha='center', va='bottom')

    # ── Grid ──
    ax.grid(axis='x', alpha=0.2, linestyle='--')
    ax.set_axisbelow(True)

    # ── X label ──
    ax.set_xlabel('Fold Change (centered at 1.0)', fontsize=12, fontweight='bold')

    # ── Legend ──
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9,
              framealpha=0.9)

    # ── Title ──
    mode_label = "Raw (with negatives)" if mode == "raw" else "Clamped (negatives → 0)"
    ax.set_title(f'{array_name} — Fold Change [{mode_label}]\n'
                 f'Proteins sorted by average fold change (high → low)\n'
                 f'Black line = reference (1.0)',
                 fontsize=13, fontweight='bold', pad=20)

    plt.tight_layout()

    suffix = "_raw" if mode == "raw" else "_clamped"
    path = os.path.join(output_folder, f'{array_name}_fold_centered_bar{suffix}.png')
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"    Saved: {path}")

def plot_fold_clamped_protein_heatmap(all_fold_by_ref, reference_map, membrane_conditions,
                                       proteins, membranes_to_plot, output_folder, array_name):
    """
    Heatmap: Y=proteins, X=membranes.
    Diverging colormap centered at 1.0: blue(<1) → white(1) → red(>1).
    Square cells.
    """

    protein_names = list(proteins.keys())
    n_proteins = len(protein_names)

    # ── Collect membranes in order, skip self-references ──
    membrane_order = []
    membrane_labels = []
    separator_cols = []

    ref_groups = {}
    for m_idx in sorted(membranes_to_plot):
        ref_idx = reference_map.get(m_idx)
        if ref_idx is None:
            continue
        if m_idx == ref_idx:
            continue
        if ref_idx not in ref_groups:
            ref_groups[ref_idx] = []
        ref_groups[ref_idx].append(m_idx)

    col_count = 0
    for group_idx, ref_idx in enumerate(sorted(ref_groups.keys())):
        members = ref_groups[ref_idx]

        if group_idx > 0:
            separator_cols.append(col_count)

        for m_idx in members:
            membrane_order.append((m_idx, ref_idx))
            membrane_labels.append(f'Array {m_idx}')
            col_count += 1

    if not membrane_order:
        print("  ⚠ No data for clamped protein heatmap")
        return

    n_membranes = len(membrane_order)

    # ── Build matrix: rows=proteins, cols=membranes ──
    matrix = np.zeros((n_proteins, n_membranes))

    for col_idx, (m_idx, ref_idx) in enumerate(membrane_order):
        all_fold = all_fold_by_ref.get(ref_idx, {})
        fold = all_fold.get(m_idx, {})
        if fold is None:
            continue

        for row_idx, pname in enumerate(protein_names):
            val = fold.get(pname, None)
            matrix[row_idx, col_idx] = val if val is not None else 0.0

    # ── Sort proteins by average fold (descending) ──
    avg_per_protein = np.mean(matrix, axis=1)
    sort_idx = np.argsort(avg_per_protein)[::-1]
    matrix = matrix[sort_idx, :]
    sorted_proteins = [protein_names[i] for i in sort_idx]

    # ── Figure size: square cells ──
    cell_size = 0.5
    # ── Fixed figure size ──
    fig_width = 14
    fig_height = 16
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    # ── Diverging colormap: blue(0) → white(1) → red(max) ──
    # vmax = max(2.0, np.nanmax(matrix))
    vmax = 3.0    # ← fixed limit, change to whatever you want

    # Custom colormap: dark blue → light blue → white → light red → dark red
    from matplotlib.colors import LinearSegmentedColormap
    colors_list = [
        (0.0, '#0D47A1'),     # dark blue at 0
        (0.3, '#42A5F5'),     # medium blue
        (0.5, '#FFFDE7'),     # light yellow at midpoint (=1.0)
        (0.7, '#EF5350'),     # medium red
        (1.0, '#B71C1C'),     # dark red at max
    ]
    positions = [c[0] for c in colors_list]
    hex_colors = [c[1] for c in colors_list]
    cmap = LinearSegmentedColormap.from_list('blue_white_red', list(zip(positions, hex_colors)))

    # Normalize: 0 → 0.0, 1.0 → 0.5, vmax → 1.0
    norm_colors = mcolors.TwoSlopeNorm(vmin=0, vcenter=1.0, vmax=vmax)

    im = ax.imshow(matrix, cmap=cmap, aspect='auto', norm=norm_colors)

    # ── X labels (membranes) ──
    ax.set_xticks(range(n_membranes))
    ax.set_xticklabels(membrane_labels, fontsize=10, fontweight='bold',
                       ha='center', va='top')
    ax.xaxis.set_ticks_position('bottom')

    # ── Y labels (proteins) ──
    ax.set_yticks(range(n_proteins))
    ax.set_yticklabels(sorted_proteins, fontsize=10, fontweight='bold')

    # Color protein labels
    # for i, tick_label in enumerate(ax.get_yticklabels()):
    #     avg = avg_per_protein[sort_idx[i]]
    #     if avg > 1.05:
    #         tick_label.set_color('#D32F2F')
    #     elif avg < 0.95:
    #         tick_label.set_color('#1565C0')
    #     else:
    #         tick_label.set_color('#333333')
    for tick_label in ax.get_yticklabels():
        tick_label.set_color('black')

    # ── Separator borders between reference groups ──
    for sep_col in separator_cols:
        ax.axvline(x=sep_col - 0.5, color='black', linewidth=3, linestyle='-')

    # ── Cell borders (grid lines) ──
    ax.set_xticks(np.arange(-0.5, n_membranes, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_proteins, 1), minor=True)
    ax.grid(which='minor', color='#CCCCCC', linewidth=0.5)
    ax.tick_params(which='minor', length=0)

    # ── Cell values ──
    # for i in range(n_proteins):
    #     for j in range(n_membranes):
    #         val = matrix[i, j]

    #         # Text color based on background
    #         if val < 0.4 or val > vmax * 0.75:
    #             text_color = 'white'
    #         else:
    #             text_color = 'black'

    #         # if val > 1.05:
    #         #     arrow = "↑"
    #         # elif val < 0.95 and val > 0:
    #         #     arrow = "↓"
    #         # else:
    #         #     arrow = ""

    #         # ax.text(j, i, f'{val:.2f}', ha='center', va='center',
    #         #         fontsize=9, color=text_color,
    #         #         fontweight='bold' if abs(val - 1.0) > 0.3 else 'normal')
    #         ax.text(j, i, f'{val:.2f}', ha='center', va='center',
    #                 fontsize=9, color=text_color)
    # ax.set_xlim(-0.5, n_membranes - 0.5)

   # ── Legend box: right of colorbar ──
    legend_lines = []
    all_shown = set()
    for m_idx, ref_idx in membrane_order:
        if m_idx not in all_shown:
            own_cond = membrane_conditions.get(m_idx, '')
            ref_cond = membrane_conditions.get(ref_idx, '')
            legend_lines.append(f'Array {m_idx}: {own_cond}\n         (norm. to Array {ref_idx}: {ref_cond})')
            all_shown.add(m_idx)

    legend_text = '\n'.join(legend_lines)

    fig.text(0.55, 0.5, legend_text,
             fontsize=14, verticalalignment='center', horizontalalignment='left',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5',
                       edgecolor='#999999', linewidth=1),
             family='monospace')

    # ── Colorbar ──
    # cbar = plt.colorbar(im, ax=ax, label='Fold Change',
    #                      shrink=0.8, pad=0.03)
    # cbar.ax.axhline(y=1.0, color='black', linewidth=2, linestyle='--')
    # cbar.ax.text(2.0, 1.0, '← 1.0 (reference)', va='center', ha='left',
    #              fontsize=8, fontweight='bold',
    #              transform=cbar.ax.get_yaxis_transform())

    cbar = plt.colorbar(im, ax=ax, label='Fold Change',
                         shrink=0.8, pad=0.015)
    cbar.ax.axhline(y=1.0, color='black', linewidth=2, linestyle='--')

    # ── Title ──
    # ax.set_title(f'{array_name} — Fold Change (Clamped)\n'
    #              f'Blue = decreased (0 → 1) | White = no change (1.0) | Red = increased (>1)\n'
    #              f'Sorted by average fold (high → low)',
    #              fontsize=13, fontweight='bold', pad=50)

    ax.set_title(f'{array_name}',
                 fontsize=13, fontweight='bold', pad=15)

    plt.subplots_adjust(left=0.08, right=0.50)

    path = os.path.join(output_folder, f'{array_name}_fold_protein_heatmap_clamped.png')
    plt.savefig(path, dpi=200, pad_inches=0.5)
    plt.close()
    print(f"    Saved: {path}")
    
def run_postprocessing(all_results, proteins, positive_controls, negative_controls,
                        internal_controls, reference_map, membrane_conditions,
                        membranes_to_plot, output_folder, array_name, use_sum=True):
    """Main entry point for post-processing."""

    print(f"\n{'='*70}")
    print("POST-PROCESSING")
    print(f"{'='*70}")

    # Create subfolder
    pp_folder = os.path.join(output_folder, "post-processing")
    os.makedirs(pp_folder, exist_ok=True)
    print(f"  Output: {pp_folder}")

    # ── Step 1: Extract averages ──
    print(f"\n  ── Extracting averages ──")
    analyzed = analyze_all_membranes(all_results, proteins, positive_controls,
                                      negative_controls, internal_controls, use_sum)

    for m_idx in sorted(analyzed.keys()):
        data = analyzed[m_idx]
        cond = membrane_conditions.get(m_idx, '')
        print(f"    M{m_idx} ({cond}):")
        print(f"      Pos: {data['pos_ctrl_avg']:.2f}" if data['pos_ctrl_avg'] else f"      Pos: N/A")
        print(f"      Neg: {data['neg_ctrl_avg']:.2f}" if data['neg_ctrl_avg'] else f"      Neg: N/A")
        for pname, val in data['proteins'].items():
            print(f"      {pname:>6}: {val:.2f}" if val else f"      {pname:>6}: N/A")

    # ── Step 2: Find unique reference arrays ──
    unique_refs = set(reference_map.values())
    print(f"\n  ── Reference arrays: {sorted(unique_refs)} ──")

    # ── Step 3: Normalize for each reference ──
    print(f"\n  ── Normalizing (BG subtracted) ──")
    all_norm_by_ref = {}

    for ref_idx in sorted(unique_refs):
        print(f"\n    Reference: M{ref_idx} ({membrane_conditions.get(ref_idx, '')})")
        all_norm = normalize_with_bg(analyzed, ref_idx)
        if all_norm:
            all_norm_by_ref[ref_idx] = all_norm

            for m_idx in sorted(all_norm.keys()):
                if m_idx not in membranes_to_plot:
                    continue
                if reference_map.get(m_idx) != ref_idx:
                    continue
                norm = all_norm[m_idx]
                if norm is None:
                    continue
                cond = membrane_conditions.get(m_idx, '')
                print(f"      M{m_idx} ({cond}):")
                for pname in proteins:
                    val = norm.get(pname, None)
                    print(f"        {pname:>6}: {val:.2f}" if val else f"        {pname:>6}: N/A")

    # ── Step 4: Fold increase for each reference (RAW) ──
    print(f"\n  ── Calculating fold increase (raw) ──")
    all_fold_by_ref_raw = {}

    for ref_idx in sorted(unique_refs):
        all_norm = all_norm_by_ref.get(ref_idx)
        if all_norm is None:
            continue

        all_fold = calculate_fold_increase(all_norm, ref_idx)
        if all_fold:
            all_fold_by_ref_raw[ref_idx] = all_fold

            for m_idx in sorted(all_fold.keys()):
                if m_idx not in membranes_to_plot:
                    continue
                if reference_map.get(m_idx) != ref_idx:
                    continue
                fold = all_fold[m_idx]
                if fold is None:
                    continue
                cond = membrane_conditions.get(m_idx, '')
                ref_tag = " ★ REF" if m_idx == ref_idx else ""
                print(f"      M{m_idx} ({cond}){ref_tag}:")
                for pname in proteins:
                    val = fold.get(pname, None)
                    if val is not None:
                        arrow = "↑" if val > 1.05 else "↓" if val < 0.95 else "="
                        neg_flag = " ⚠ NEG" if val < 0 else ""
                        print(f"        {pname:>6}: {val:.4f} {arrow}{neg_flag}")
                    else:
                        print(f"        {pname:>6}: N/A")

    # ── Step 4b: Clamped normalization + fold ──
    print(f"\n  ── Calculating fold increase (clamped) ──")
    all_norm_by_ref_clamped = {}
    all_fold_by_ref_clamped = {}

    for ref_idx in sorted(unique_refs):
        all_norm = all_norm_by_ref.get(ref_idx)
        if all_norm is None:
            continue

        all_clamped = normalize_with_bg_clamped(all_norm)
        all_norm_by_ref_clamped[ref_idx] = all_clamped

        all_fold_clamped = calculate_fold_increase(all_clamped, ref_idx)
        if all_fold_clamped:
            all_fold_by_ref_clamped[ref_idx] = all_fold_clamped

            for m_idx in sorted(all_fold_clamped.keys()):
                if m_idx not in membranes_to_plot:
                    continue
                if reference_map.get(m_idx) != ref_idx:
                    continue
                fold = all_fold_clamped[m_idx]
                if fold is None:
                    continue
                cond = membrane_conditions.get(m_idx, '')
                ref_tag = " ★ REF" if m_idx == ref_idx else ""
                print(f"      M{m_idx} ({cond}){ref_tag}:")
                for pname in proteins:
                    val = fold.get(pname, None)
                    if val is not None:
                        arrow = "↑" if val > 1.05 else "↓" if val < 0.95 else "="
                        print(f"        {pname:>6}: {val:.4f} {arrow}")
                    else:
                        print(f"        {pname:>6}: N/A")

    # ── Step 5: Export CSV ──
    print(f"\n  ── Exporting CSV ──")
    export_postprocessing_csv(analyzed, all_norm_by_ref, all_fold_by_ref_raw,
                               reference_map, membrane_conditions, proteins,
                               membranes_to_plot, pp_folder, array_name)

    # ── Step 6: Plots (4 total: raw + clamped × heatmap + barchart) ──
    print(f"\n  ── Generating plots ──")

    # Raw (with negatives)
    # # plot_fold_change_heatmap(all_fold_by_ref_raw, reference_map, membrane_conditions,
    #                           proteins, membranes_to_plot, pp_folder, array_name,
    #                           mode="raw")

    plot_fold_change_barchart(all_fold_by_ref_raw, reference_map, membrane_conditions,
                               proteins, membranes_to_plot, pp_folder, array_name,
                               mode="raw")

    # # Clamped (negatives → 0)
    # plot_fold_change_heatmap(all_fold_by_ref_clamped, reference_map, membrane_conditions,
    # #                           proteins, membranes_to_plot, pp_folder, array_name,
    #                           mode="clamped")

    plot_fold_change_barchart(all_fold_by_ref_clamped, reference_map, membrane_conditions,
                               proteins, membranes_to_plot, pp_folder, array_name,
                               mode="clamped")
    
    # Raw centered bars (one per membrane)
    plot_fold_change_centered_bar(all_fold_by_ref_raw, reference_map, membrane_conditions,
                                   proteins, membranes_to_plot, pp_folder, array_name,
                                   mode="raw")

    # Clamped centered bars (one per membrane)
    plot_fold_change_centered_bar(all_fold_by_ref_clamped, reference_map, membrane_conditions,
                                   proteins, membranes_to_plot, pp_folder, array_name,
                                   mode="clamped")
    
    # Clamped protein heatmap (proteins × membranes, red scale)
    plot_fold_clamped_protein_heatmap(all_fold_by_ref_clamped, reference_map, membrane_conditions,
                                       proteins, membranes_to_plot, pp_folder, array_name)