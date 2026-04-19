import cv2
import numpy as np


def detect_all_blobs(image):
    # (exact same code as before — no settings needed)
    gray_original = image

    if gray_original.dtype != np.uint8:
        gray_normalized = ((gray_original - gray_original.min()) /
                          (gray_original.max() - gray_original.min() + 1e-10) * 255).astype(np.uint8)
    else:
        gray_normalized = gray_original.copy()

    blurred = cv2.GaussianBlur(gray_normalized, (5, 5), 0)

    thresh1 = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 25, 4)
    thresh2 = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 15, 5)
    thresh3 = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV, 21, 5)

    combined = cv2.bitwise_or(cv2.bitwise_or(thresh1, thresh2), thresh3)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blobs = []
    seen = set()

    for contour in contours:
        area = cv2.contourArea(contour)
        if 20 < area < 8000:
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter ** 2)
                if circularity > 0.2:
                    M = cv2.moments(contour)
                    if M["m00"] > 0:
                        cx = int(M["m10"] / M["m00"])
                        cy = int(M["m01"] / M["m00"])

                        key = (cx // 5, cy // 5)
                        if key in seen:
                            continue
                        seen.add(key)

                        mask = np.zeros(gray_original.shape, dtype=np.uint8)
                        cv2.drawContours(mask, [contour], -1, 255, -1)
                        intensity = cv2.mean(gray_original, mask=mask)[0]

                        blobs.append({
                            'center': np.array([float(cx), float(cy)]),
                            'intensity': float(intensity),
                            'area': float(area),
                        })

    return blobs, gray_original