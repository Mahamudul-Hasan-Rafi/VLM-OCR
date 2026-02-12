import logging
import os
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# def normalize(img_bytes: bytes) -> np.ndarray:
#     """
#     Normalize image for OCR.
#     1. Decode
#     2. Resize
#     3. Auto-rotate (placeholder)
#     4. Deskew (placeholder)
#     5. CLAHE (Contrast Limited Adaptive Histogram Equalization)
#     """
#     # Decode
#     nparr = np.frombuffer(img_bytes, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

#     if img is None:
#         raise ValueError("Could not decode image bytes")

#     # Denoise (FastNlMeans) - Gentle denoising
#     try:
#         img = cv2.fastNlMeansDenoisingColored(img, None, 3, 3, 7, 21)
#     except Exception:
#         pass

#     # Add padding to help OCR with edge text
#     img = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=[255, 255, 255])

#     # Upscale if too small (e.g. thumbnails or low-res captures)
#     # Helps OCR models resolve characters better
#     h, w = img.shape[:2]
#     min_side_target = 800
#     if min(h, w) < min_side_target:
#         scale = min_side_target / min(h, w)
#         # Limit max scale to avoid excessive blurring/artifacts
#         scale = min(scale, 4.0)
#         # Only upscale if scale is significant
#         if scale > 1.2:
#             img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

#     # Resize (max side 2600)
#     h, w = img.shape[:2]
#     max_side = 2600
#     if max(h, w) > max_side:
#         scale = max_side / max(h, w)
#         img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

#     # TODO: Auto-rotate logic (would require orientation detection model or heuristic)

#     # TODO: Deskew logic

#     # CLAHE (Contrast Limited Adaptive Histogram Equalization)
#     # Enabled for NID cards to enhance text contrast against background
#     try:
#         lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#         l, a, b = cv2.split(lab)
#         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
#         cl = clahe.apply(l)
#         limg = cv2.merge((cl, a, b))
#         img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
#     except Exception as e:
#         pass # Fallback to original if CLAHE fails

#     # Sharpening (Unsharp Mask) to enhance edges for Bengali script
#     gaussian = cv2.GaussianBlur(img, (0, 0), 3.0)
#     img = cv2.addWeighted(img, 1.5, gaussian, -0.5, 0)

#     return img


class OptimizedOCRPreprocessor:
    """
    Optimized preprocessing for VLM-based OCR.
    Stops at the optimal point without over-processing.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        # Optimized parameters
        self.params = {
            # Sizing
            "min_width": self.config.get("min_width", 1000),
            "max_width": self.config.get("max_width", 2400),
            # Enhancement
            "denoise_strength": self.config.get("denoise_strength", 8),
            "clahe_clip_limit": self.config.get("clahe_clip_limit", 2.0),
            "clahe_tile_size": self.config.get("clahe_tile_size", (8, 8)),
            "sharpen_amount": self.config.get("sharpen_amount", 0.3),  # Much gentler
            "border_padding": self.config.get("border_padding", 20),
            # Features (can be disabled for speed)
            "enable_shadow_removal": self.config.get("enable_shadow_removal", True),
            "enable_deskew": self.config.get("enable_deskew", True),
            "enable_perspective": self.config.get("enable_perspective", True),
            # Output control
            "output_mode": self.config.get(
                "output_mode", "grayscale"
            ),  # 'grayscale', 'clahe', or 'color'
        }

    def preprocess(
        self,
        image_input,
        save_intermediate: bool = False,
        output_dir: Optional[str] = None,
    ) -> np.ndarray:
        """
        Optimized preprocessing pipeline.
        """
        start_time = time.time()

        # Step 1: Load
        img = self._load_image(image_input)
        if save_intermediate:
            self._save_step(img, "01_original", output_dir)

        # Step 2: Fix orientation
        img = self._fix_orientation(img)
        if save_intermediate:
            self._save_step(img, "02_oriented", output_dir)

        # Step 3: Resize EARLY (before heavy processing)
        img = self._resize_optimal(img)
        if save_intermediate:
            self._save_step(img, "03_resized", output_dir)

        # Step 4: Shadow removal (optional)
        if self.params["enable_shadow_removal"]:
            img = self._remove_shadow(img)
            if save_intermediate:
                self._save_step(img, "04_shadow_removed", output_dir)

        # Step 5: Denoise
        img = self._denoise(img)
        if save_intermediate:
            self._save_step(img, "05_denoised", output_dir)

        # Step 6: Deskew (optional)
        if self.params["enable_deskew"]:
            img = self._deskew(img)
            if save_intermediate:
                self._save_step(img, "06_deskewed", output_dir)

        # Step 7: Perspective correction (optional)
        if self.params["enable_perspective"]:
            img = self._correct_perspective(img)
            if save_intermediate:
                self._save_step(img, "07_perspective_corrected", output_dir)

        # Step 8: Convert to grayscale
        gray = self._convert_grayscale(img)
        if save_intermediate:
            self._save_step(gray, "08_grayscale", output_dir)

        # Choose output based on mode
        if self.params["output_mode"] == "grayscale":
            # Stop here - grayscale looks perfect
            final = gray

        elif self.params["output_mode"] == "clahe":
            # Apply CLAHE but stop there
            enhanced = self._apply_clahe(gray)
            if save_intermediate:
                self._save_step(enhanced, "09_clahe", output_dir)
            final = enhanced

        else:  # 'color' mode
            # Apply CLAHE
            enhanced = self._apply_clahe(gray)
            if save_intermediate:
                self._save_step(enhanced, "09_clahe", output_dir)

            # Convert to BGR
            img_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
            if save_intermediate:
                self._save_step(img_bgr, "10_clahe_bgr", output_dir)

            # Very gentle sharpen (fixed the washing out issue)
            img_sharp = self._gentle_sharpen(img_bgr)
            if save_intermediate:
                self._save_step(img_sharp, "11_sharpened", output_dir)

            final = img_sharp

        # Add padding
        final = self._add_border_padding(final)
        if save_intermediate:
            self._save_step(final, "12_padded_final", output_dir)

        elapsed = time.time() - start_time
        logger.info(f"Preprocessing completed in {elapsed:.3f}s")

        return final

    def _load_image(self, image_input) -> np.ndarray:
        """Load image from various input types."""
        if isinstance(image_input, bytes):
            # Decode bytes directly
            nparr = np.frombuffer(image_input, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not decode image from bytes")
        elif isinstance(image_input, str):
            img = cv2.imread(image_input)
            if img is None:
                raise ValueError(f"Could not load image from path: {image_input}")
        elif isinstance(image_input, Image.Image):
            img = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img = image_input.copy()
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")
        return img

    def _fix_orientation(self, img: np.ndarray) -> np.ndarray:
        """Fix image orientation based on EXIF data."""
        try:
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            pil_img = ImageOps.exif_transpose(pil_img)
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except:
            return img

    def _resize_optimal(self, img: np.ndarray) -> np.ndarray:
        """Resize to optimal dimensions for OCR."""
        h, w = img.shape[:2]
        min_dim = min(h, w)
        max_dim = max(h, w)

        # Upscale if too small
        if min_dim < self.params["min_width"]:
            scale = self.params["min_width"] / min_dim
            scale = min(scale, 3.0)
            if scale > 1.15:
                new_w, new_h = int(w * scale), int(h * scale)
                img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                logger.info(f"Upscaled image from {w}x{h} to {new_w}x{new_h}")

        # Downscale if too large
        elif max_dim > self.params["max_width"]:
            scale = self.params["max_width"] / max_dim
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            logger.info(f"Downscaled image from {w}x{h} to {new_w}x{new_h}")

        return img

    def _remove_shadow(self, img: np.ndarray) -> np.ndarray:
        """Remove shadows and fix uneven illumination."""
        rgb_planes = cv2.split(img)
        result_planes = []

        for plane in rgb_planes:
            dilated = cv2.dilate(plane, np.ones((7, 7), np.uint8))
            bg = cv2.medianBlur(dilated, 21)
            diff = 255 - cv2.absdiff(plane, bg)
            norm = cv2.normalize(
                diff,
                None,
                alpha=0,
                beta=255,
                norm_type=cv2.NORM_MINMAX,
                dtype=cv2.CV_8UC1,
            )
            result_planes.append(norm)

        result = cv2.merge(result_planes)
        logger.info("Shadow removal applied")
        return result

    def _denoise(self, img: np.ndarray) -> np.ndarray:
        """Apply denoising while preserving text edges."""
        if len(img.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(
                img,
                None,
                h=self.params["denoise_strength"],
                hColor=self.params["denoise_strength"],
                templateWindowSize=7,
                searchWindowSize=21,
            )
        else:
            denoised = cv2.fastNlMeansDenoising(
                img,
                None,
                h=self.params["denoise_strength"],
                templateWindowSize=7,
                searchWindowSize=21,
            )

        logger.info("Denoising applied")
        return denoised

    def _deskew(self, img: np.ndarray) -> np.ndarray:
        """Detect and correct skew angle using Hough Line Transform."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10
        )

        if lines is None:
            logger.info("No skew detected")
            return img

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)

        if not angles:
            return img

        median_angle = np.median(angles)

        if abs(median_angle) < 0.5:
            logger.info(
                f"Skew angle {median_angle:.2f}° too small, skipping correction"
            )
            return img

        if abs(median_angle) > 45:
            logger.warning(f"Skew angle {median_angle:.2f}° unreasonable, skipping")
            return img

        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)

        cos = np.abs(rotation_matrix[0, 0])
        sin = np.abs(rotation_matrix[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))

        rotation_matrix[0, 2] += (new_w / 2) - center[0]
        rotation_matrix[1, 2] += (new_h / 2) - center[1]

        rotated = cv2.warpAffine(
            img,
            rotation_matrix,
            (new_w, new_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

        logger.info(f"Deskewed image by {median_angle:.2f}°")
        return rotated

    def _correct_perspective(self, img: np.ndarray) -> np.ndarray:
        """Detect and correct perspective distortion."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 75, 200)

        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        doc_contour = None
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

            if len(approx) == 4:
                doc_contour = approx
                break

        if doc_contour is None:
            logger.info("No document contour detected, skipping perspective correction")
            return img

        pts = doc_contour.reshape(4, 2)
        rect = self._order_points(pts)

        (tl, tr, br, bl) = rect
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        dst = np.array(
            [
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1],
            ],
            dtype="float32",
        )

        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))

        logger.info("Perspective correction applied")
        return warped

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """Order points for perspective transform."""
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        diff = np.diff(pts, axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def _convert_grayscale(self, img: np.ndarray) -> np.ndarray:
        """Convert to grayscale if not already."""
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            logger.info("Converted to grayscale")
            return gray
        return img

    def _apply_clahe(self, img: np.ndarray) -> np.ndarray:
        """Apply CLAHE for contrast enhancement."""
        clahe = cv2.createCLAHE(
            clipLimit=self.params["clahe_clip_limit"],
            tileGridSize=self.params["clahe_tile_size"],
        )
        result = clahe.apply(img)

        # Safety check: don't make it darker
        if np.mean(result) < np.mean(img) * 0.85:
            logger.warning("CLAHE made image darker, using original")
            return img

        logger.info("CLAHE applied")
        return result

    def _gentle_sharpen(self, img: np.ndarray) -> np.ndarray:
        """
        Very gentle sharpening - FIXED VERSION.
        The original was too aggressive (factor 1.5), causing washout.
        """
        gaussian = cv2.GaussianBlur(img, (0, 0), 1.5)

        # Much gentler unsharp mask
        amount = self.params["sharpen_amount"]  # Default 0.3 instead of 1.5
        sharpened = cv2.addWeighted(img, 1.0 + amount, gaussian, -amount, 0)

        logger.info(f"Gentle sharpening applied (amount={amount})")
        return sharpened

    def _add_border_padding(self, img: np.ndarray) -> np.ndarray:
        """Add white border padding."""
        padding = self.params["border_padding"]

        # Handle both grayscale and color
        if len(img.shape) == 2:
            border_value = 255
        else:
            border_value = [255, 255, 255]

        padded = cv2.copyMakeBorder(
            img,
            padding,
            padding,
            padding,
            padding,
            cv2.BORDER_CONSTANT,
            value=border_value,
        )
        logger.info(f"Added {padding}px border padding")
        return padded

    def _save_step(self, img: np.ndarray, step_name: str, output_dir: Optional[str]):
        """Save intermediate processing step."""
        if output_dir is None:
            return

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{step_name}.png")
        cv2.imwrite(output_path, img)
        logger.debug(f"Saved intermediate step: {output_path}")


# Convenience function for pipeline compatibility
def normalize(image_input, config: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """
    Normalize image for OCR. Accepts bytes, file path, PIL Image, or numpy array.

    Args:
        image_input: bytes, str (path), PIL Image, or numpy array
        config: Optional configuration dictionary

    Returns:
        Preprocessed image as numpy array
    """
    preprocessor = OptimizedOCRPreprocessor(config)
    return preprocessor.preprocess(image_input, save_intermediate=False)
