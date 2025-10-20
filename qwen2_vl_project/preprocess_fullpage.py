import cv2
import numpy as np
import os

def deskew(image):
    """Deskew the image using OpenCV moments."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    coords = np.column_stack(np.where(gray > 0))
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def enhance_contrast(image):
    """Enhance contrast using CLAHE."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return enhanced

def denoise(image):
    """Remove noise using bilateral filtering."""
    return cv2.bilateralFilter(image, 9, 75, 75)

def threshold(image):
    """Apply adaptive threshold to create a clear black-and-white version."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    th = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 2
    )
    return cv2.cvtColor(th, cv2.COLOR_GRAY2BGR)

def process(input_path, output_prefix="out/preprocessed", debug=False):
    """
    Full-page preprocessing pipeline:
    1. Deskew
    2. Denoise
    3. Enhance contrast
    4. Threshold
    5. Save multiple versions for analysis or VLM input
    """
    os.makedirs(os.path.dirname(output_prefix), exist_ok=True)

    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"❌ Could not read image: {input_path}")

    # Apply steps
    step1 = deskew(image)
    step2 = denoise(step1)
    step3 = enhance_contrast(step2)
    step4 = threshold(step3)

    # Save intermediate and final outputs
    cv2.imwrite(f"{output_prefix}_deskew.png", step1)
    cv2.imwrite(f"{output_prefix}_denoise.png", step2)
    cv2.imwrite(f"{output_prefix}_enhance.png", step3)
    cv2.imwrite(f"{output_prefix}_vlm.png", step4)  # final image used for model input

    if debug:
        print(f"✅ Saved preprocessed images with prefix: {output_prefix}")

    return step4  # return the final processed image
