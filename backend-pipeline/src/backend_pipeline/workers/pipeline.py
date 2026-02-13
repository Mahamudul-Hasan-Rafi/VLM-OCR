# -*- coding: utf-8 -*-
import json
import logging
import re
import time
from collections import Counter
from typing import Dict, List, Optional

import cv2
import numpy as np

from ..ocr.vllm_client import call_vllm
from ..preprocess.normalize import normalize
from ..storage.results_store import save_result

logger = logging.getLogger(__name__)


async def extract_with_preprocessing(
    image_bytes: bytes,
    preprocess_config: Optional[Dict],
    prompt: str,
    schema: Dict,
    job_id: str,
    temperature: float,
    variant_name: str,
) -> Dict:
    """
    Extract structured data with specific preprocessing configuration.

    Args:
        image_bytes: Raw image bytes
        preprocess_config: Preprocessing config dict (None for raw)
        prompt: Extraction prompt
        schema: Schema dictionary
        job_id: Job identifier
        temperature: Sampling temperature for VLM
        variant_name: Name of preprocessing variant for logging

    Returns:
        Extracted data dictionary
    """
    try:
        # Apply preprocessing if config provided
        if preprocess_config:
            image = normalize(image_bytes, config=preprocess_config)
        else:
            # Raw image - minimal processing
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            # Only resize if too large
            if max(h, w) > 2400:
                scale = 2400 / max(h, w)
                image = cv2.resize(
                    image,
                    (int(w * scale), int(h * scale)),
                    interpolation=cv2.INTER_AREA,
                )

        # Encode for VLM
        success, encoded_img = cv2.imencode(".jpg", image)
        if not success:
            raise ValueError(f"Failed to encode image for {variant_name}")

        # Call VLM
        ocr_result = await call_vllm(
            encoded_img.tobytes(),
            model_name="qwen3-vl:8b-instruct",
            prompt_text=prompt,
            temperature=temperature,
        )

        # Parse response
        if "choices" in ocr_result and len(ocr_result["choices"]) > 0:
            response_text = ocr_result["choices"][0]["message"]["content"]

            # Strip thinking blocks
            response_text = re.sub(
                r"<think>.*?</think>", "", response_text, flags=re.DOTALL
            ).strip()

            # Extract JSON
            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    result = json.loads(json_str)
                except json.JSONDecodeError:
                    import ast

                    result = ast.literal_eval(json_str)

                logger.info(f"[{job_id}] {variant_name}: {list(result.keys())}")
                return result

        logger.warning(f"[{job_id}] {variant_name}: No valid response")
        return {field: "" for field in schema.keys()}

    except Exception as e:
        logger.error(f"[{job_id}] {variant_name} failed: {e}")
        return {field: "" for field in schema.keys()}


def consensus_vote(results: List[Dict], schema: Dict) -> Dict:
    """
    Perform consensus voting across multiple extraction results.

    Args:
        results: List of extraction result dictionaries
        schema: Schema dictionary

    Returns:
        Merged result with most common value per field
    """
    final = {}

    for field in schema.keys():
        # Collect all non-empty values for this field
        values = []
        for result in results:
            val = result.get(field, "").strip()
            if val and val.lower() not in ["n/a", "null", "none"]:
                values.append(val)

        if not values:
            final[field] = ""
            continue

        # If all agree, use that value
        if len(set(values)) == 1:
            final[field] = values[0]
        else:
            # Take most common
            count = Counter(values)
            most_common = count.most_common(1)[0]
            final[field] = most_common[0]

            # Log disagreements
            if len(set(values)) > 1:
                logger.info(
                    f"Field '{field}' disagreement: {count} -> chose '{most_common[0]}'"
                )

    return final


async def process_image_core(
    image_bytes: bytes,
    mode: str = "text",
    schema: dict = None,
    job_id: str = "direct",
    enable_judge: bool = True,
    temperature: float = 0.0,
):
    """
    Core OCR processing logic using Qwen3-VL as the primary OCR engine.
    Returns the final result dictionary.

    Args:
        image_bytes: Raw image bytes
        mode: 'text' or 'schema'
        schema: Schema dictionary for field extraction
        job_id: Unique job identifier
        enable_judge: Kept for compatibility (ignored, always uses Qwen3-VL)
    """
    start_time = time.time()

    if mode == "text":
        # Simple text extraction with light preprocessing
        t0 = time.time()
        preprocess_config = {
            "output_mode": "color",
            "enable_shadow_removal": True,
            "enable_deskew": True,
            "enable_perspective": True,
            "sharpen_amount": 0.15,
            "denoise_strength": 6,
            "clahe_clip_limit": 1.8,
        }

        image = normalize(image_bytes, config=preprocess_config)
        t1 = time.time()
        logger.info(f"[{job_id}] [Timing] Preprocessing: {(t1 - t0) * 1000:.2f}ms")

        success, encoded_img = cv2.imencode(".jpg", image)
        if not success:
            raise ValueError("Failed to encode preprocessed image")

        prompt = "Extract all text from this Bangladesh National ID card. Return only the extracted text."

        ocr_result = await call_vllm(
            encoded_img.tobytes(),
            model_name="qwen3-vl:8b-instruct",
            prompt_text=prompt,
            temperature=temperature,
        )

        if "choices" in ocr_result and len(ocr_result["choices"]) > 0:
            text_content = ocr_result["choices"][0]["message"]["content"]
            final_result = {"text": text_content}
        else:
            final_result = {"text": ""}

    else:
        # Two-stage extraction: Raw first, then preprocessed verification
        schema = schema or {}

        # Build base prompt
        schema_json = json.dumps(schema, ensure_ascii=False)
        base_prompt_instructions = """Extract text from this Bangladesh National ID card image with pixel-perfect accuracy for both Bengali and English characters.

CRITICAL CHARACTER DISTINCTIONS:

Bengali Characters:
• মোছাঃ (Mst./Mrs.) - uses ছ (chha), NOT হ (ho)
• ত vs ছ - ত is simple, ছ has TWO small circles on top (e.g., আনিছুর NOT আনিতুর)
• চ vs ঢ - চ (cha) is simple curved shape; ঢ (dha) has triangle/complex structure on right (e.g., ঢালী NOT চালী)
• মোহাঃ (Mohammad) - uses হ (ho)
• মোঃ (Mr.) - uses হ (ho)
• Other common confusions: ন vs ব, দ vs ও, র vs ৰ

English Letters (Names):
• F vs H - F has horizontal lines at top and middle; H has two verticals with middle bar
• I vs l (capital i vs lowercase L) - context matters (names use capital I)
• O vs Q - O is circular; Q has tail
• B vs R - B has two bumps; R has one bump and diagonal leg
• S vs 5 - S is curved; 5 has straight top horizontal line
• C vs G - G has horizontal line extending inward at bottom
• U vs V - U is rounded; V is sharp point
• rn vs m - check spacing (two letters vs one)
• D vs O - D has straight vertical left edge; O is fully round

Digits (NID numbers, dates):
• 0 vs O - In numbers use digit 0 (round); in names use letter O
• 1 vs I vs l - In numbers use digit 1; in names use letter I or l
• 5 vs S - In numbers use digit 5; in names use letter S
• 8 vs B - In numbers use digit 8; in names use letter B
• 6 vs G - In numbers use digit 6; in names use letter G
• 2 vs Z - In numbers use digit 2; in names use letter Z

Examples of correct extraction:
"মোছাঃ রেহেনা" → "মোছাঃ রেহেনা" (NOT "মোহাঃ")
"MST. SHAFALI BEGUM" → "MST. SHAFALI BEGUM" (NOT "SHAHALI")
"464 162 9367" → "464 162 9367" (NOT "464 I62")

Focus on context: Names use LETTERS, NID/dates use DIGITS."""

        logger.info(f"[{job_id}] Starting two-stage extraction")

        # STAGE 1: Raw image extraction
        t2 = time.time()
        logger.info(f"[{job_id}] Stage 1: Extracting from raw image")

        # Raw image - minimal processing
        nparr = np.frombuffer(image_bytes, np.uint8)
        raw_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        h, w = raw_image.shape[:2]
        if max(h, w) > 2400:
            scale = 2400 / max(h, w)
            raw_image = cv2.resize(
                raw_image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        success, encoded_raw = cv2.imencode(".jpg", raw_image)
        if not success:
            raise ValueError("Failed to encode raw image")

        stage1_prompt = f"""{base_prompt_instructions}

Return valid JSON with double quotes:
{schema_json}"""

        stage1_result = await call_vllm(
            encoded_raw.tobytes(),
            model_name="qwen3-vl:8b-instruct",
            prompt_text=stage1_prompt,
            temperature=0.1,
        )

        # Parse Stage 1 response
        stage1_data = {}
        if "choices" in stage1_result and len(stage1_result["choices"]) > 0:
            response_text = stage1_result["choices"][0]["message"]["content"]
            response_text = re.sub(
                r"<think>.*?</think>", "", response_text, flags=re.DOTALL
            ).strip()

            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    stage1_data = json.loads(json_str)
                except json.JSONDecodeError:
                    import ast

                    stage1_data = ast.literal_eval(json_str)

        t3 = time.time()
        logger.info(f"[{job_id}] Stage 1 completed in {(t3 - t2) * 1000:.2f}ms")
        logger.info(f"[{job_id}] Stage 1 results: {stage1_data}")

        # STAGE 2: Preprocessed image with Stage 1 context for verification/correction
        logger.info(f"[{job_id}] Stage 2: Verifying with preprocessed image")

        balanced_config = {
            "output_mode": "color",
            "enable_shadow_removal": True,
            "enable_deskew": True,
            "enable_perspective": True,
            "denoise_strength": 6,
            "clahe_clip_limit": 1.8,
            "sharpen_amount": 0.15,
        }

        preprocessed_image = normalize(image_bytes, config=balanced_config)
        success, encoded_preprocessed = cv2.imencode(".jpg", preprocessed_image)
        if not success:
            raise ValueError("Failed to encode preprocessed image")

        # Build Stage 2 prompt with Stage 1 results as context
        stage1_json = json.dumps(stage1_data, ensure_ascii=False, indent=2)
        stage2_prompt = f"""{base_prompt_instructions}

PREVIOUS EXTRACTION (from raw image):
{stage1_json}

Now examine this preprocessed image carefully and verify/correct the previous extraction.
Pay special attention to:
- Bengali characters with similar shapes (ত vs ছ, হ vs ছ, চ vs ঢ)
- English letters F vs H, I vs l
- Ensure surname spelling matches English name (e.g., DHALI = ঢালী, not চালী)

If the previous extraction is correct, keep it.
If you see errors (especially character confusions), correct them.

Return the FINAL verified/corrected JSON with double quotes:
{schema_json}"""

        stage2_result = await call_vllm(
            encoded_preprocessed.tobytes(),
            model_name="qwen3-vl:8b-instruct",
            prompt_text=stage2_prompt,
            temperature=0.0,
        )

        # Parse Stage 2 response
        final_result = {field: "" for field in schema.keys()}
        if "choices" in stage2_result and len(stage2_result["choices"]) > 0:
            response_text = stage2_result["choices"][0]["message"]["content"]
            response_text = re.sub(
                r"<think>.*?</think>", "", response_text, flags=re.DOTALL
            ).strip()

            json_match = re.search(r"\{.*\}", response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                try:
                    final_result = json.loads(json_str)
                except json.JSONDecodeError:
                    import ast

                    final_result = ast.literal_eval(json_str)

        t4 = time.time()
        ocr_time = (t4 - t2) * 1000
        logger.info(f"[{job_id}] Stage 2 completed in {(t4 - t3) * 1000:.2f}ms")
        logger.info(f"[{job_id}] Stage 2 results: {final_result}")
        logger.info(f"[{job_id}] [Timing] Two-stage extraction total: {ocr_time:.2f}ms")

    end_time = time.time()
    total_pipeline_time = (end_time - start_time) * 1000
    logger.info(
        f"[{job_id}] [Timing] Total Pipeline Duration: {total_pipeline_time:.2f}ms"
    )

    return final_result


async def process_job(job: dict):
    """
    Process a single OCR job from Redis Stream.
    Wrapper around process_image_core.
    """
    job_id = job.get("job_id")
    logger.info(f"Processing job {job_id}")

    # Decode image
    # Assuming job["image_bytes"] is passed as base64 string or bytes
    # In redis_streams.py we decided to pass it through.
    # If it came from API, it might be bytes.
    # But JSON serialization in Redis means it likely needs to be base64 string if inside JSON.
    # Let's assume it's base64 encoded string in the job dict.

    import base64

    image_data = job.get("image_bytes")
    if isinstance(image_data, str):
        image_bytes = base64.b64decode(image_data)
    else:
        image_bytes = image_data

    mode = job.get("mode", "text")
    schema = job.get("schema", {})

    # Call Core Logic
    final_result = await process_image_core(image_bytes, mode, schema, job_id)

    # 6. Save Result (Redis specific)
    save_result(job_id, final_result)
    logger.info(f"Job {job_id} completed")
