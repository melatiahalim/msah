import numpy as np


def measure_intensities(image, positions, radius):
    """Measure INVERTED intensity in each circle directly on the image."""
    gray = image
    max_val = 255
    gray_inverted = max_val - gray.astype(np.float64)
    h, w = gray.shape
    
    for pos in positions:
        cx, cy = pos['center']
        pos['center_cropped'] = pos['center'].copy()
        pos['fitted_center_cropped'] = pos['fitted_center'].copy()
        
        if cx < -radius or cy < -radius or cx >= w + radius or cy >= h + radius:
            pos['roi_intensity'] = None
            pos['roi_total'] = None
            pos['roi_pixels'] = 0
            continue
        
        y_grid, x_grid = np.ogrid[:h, :w]
        mask = ((x_grid - cx)**2 + (y_grid - cy)**2) <= radius**2
        
        if mask.sum() > 0:
            pos['roi_intensity'] = float(np.mean(gray_inverted[mask]))
            pos['roi_total'] = float(np.sum(gray_inverted[mask]))
            pos['roi_pixels'] = int(mask.sum())
        else:
            pos['roi_intensity'] = None
            pos['roi_total'] = None
            pos['roi_pixels'] = 0
    
    return positions

