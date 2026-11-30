"""ONNX model conversion and export status tools for Knowledgator MCP Server."""

import logging
from enum import Enum
from typing import Any, Dict, Literal, Optional

import httpx
from mcp.server.fastmcp import Context

from knowledgator_mcp.client import get_client_context
from knowledgator_mcp.config import settings

logger = logging.getLogger(__name__)


class ConversionStatus(str, Enum):
    """Conversion job lifecycle statuses on the Knowledgator platform."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


def map_quantization_payload(
    opset: int = 18,
    quantization: Literal["default", "uint8"] = "uint8",
) -> Dict[str, Any]:
    """Maps semantic quantization parameter to the backend API payload.

    Args:
        opset: Target ONNX opset version (default: 18).
        quantization: 'uint8' for 8-bit quantization or 'default' for native FP32 precision.

    Returns:
        Dictionary formatted for backend API conversion request.
    """
    clean_quant = (quantization or "default").strip().lower()
    is_uint8 = clean_quant == "uint8"

    return {
        "opset": opset,
        "quantize": is_uint8,
    }


async def convert_model_onnx(
    model_id: str,
    opset: int = 18,
    quantization: Literal["default", "uint8"] = "uint8",
    ctx: Optional[Context] = None,
) -> Dict[str, Any]:
    """Converts a model to ONNX with specified opset and quantization scheme.

    Stateless and non-blocking: triggers or checks the conversion job on the platform
    and immediately returns its current lifecycle status (succeeded, running, pending, failed).
    If succeeded, returns pre-signed CDN download URL valid for 1 hour (3600 seconds).
    If pending or running, returns retry recommendation (re-call in 2 seconds).

    Args:
        model_id: Base or fine-tuned model identifier (e.g. 'gliclass-edge-v3-0').
        opset: Target ONNX opset version (default: 18).
        quantization: Quantization type: 'uint8' (8-bit quantized, ~4x smaller for CPU)
            or 'default' (native precision, FP32).
        ctx: Optional FastMCP request context.

    Returns:
        Clean dictionary with model_id, status, opset, quantization, options, and url (when succeeded).

    Raises:
        ValueError: If model_id is invalid or model does not exist.
        RuntimeError: If connecting to conversion API fails.
    """
    clean_model_id = (model_id or "").strip()
    if not clean_model_id:
        raise ValueError("model_id cannot be empty.")

    client, server_url, headers = get_client_context(ctx=ctx)
    convert_url = f"{server_url.rstrip('/')}/models/{clean_model_id}/convert/"
    payload = map_quantization_payload(opset=opset, quantization=quantization)

    async with httpx.AsyncClient(timeout=30.0) as http_client:
        try:
            response = await http_client.post(convert_url, json=payload, headers=headers)
        except Exception as exc:
            logger.error("Failed to connect to Knowledgator conversion API: %s", exc)
            raise RuntimeError(f"Failed to connect to model conversion API: {exc}") from exc

        if response.status_code >= 400:
            error_msg = f"Failed to convert model '{clean_model_id}': HTTP {response.status_code}"
            try:
                err_data = response.json()
                if "error" in err_data and isinstance(err_data["error"], dict):
                    error_msg = f"{err_data['error'].get('message', error_msg)} ({err_data['error'].get('kind', '')})"
                elif "detail" in err_data:
                    error_msg = str(err_data["detail"])
            except Exception:
                error_msg += f" {response.text[:200]}"

            if response.status_code in (400, 404):
                raise ValueError(error_msg)
            raise RuntimeError(error_msg)

        job_data = response.json()

    return _format_job_response(job_data, clean_model_id, opset=opset, quantization=quantization)


async def get_model_conversion_status(
    conversion_id: str,
    ctx: Optional[Context] = None,
) -> Dict[str, Any]:
    """Retrieves conversion job status and download links by conversion ID.

    Args:
        conversion_id: Unique conversion job identifier.
        ctx: Optional FastMCP request context.

    Returns:
        Clean dictionary with model_id, status, opset, quantization, options, and url (when succeeded).

    Raises:
        ValueError: If conversion_id is invalid or conversion job not found.
        RuntimeError: If query fails due to server error.
    """
    clean_id = (conversion_id or "").strip()
    if not clean_id:
        raise ValueError("conversion_id cannot be empty.")

    client, server_url, headers = get_client_context(ctx=ctx)
    status_url = f"{server_url.rstrip('/')}/models/convert/{clean_id}/"

    async with httpx.AsyncClient(timeout=15.0) as http_client:
        try:
            response = await http_client.get(status_url, headers=headers)
        except Exception as exc:
            logger.error("Failed to connect to Knowledgator status API: %s", exc)
            raise RuntimeError(f"Failed to query model conversion status: {exc}") from exc

        if response.status_code >= 400:
            error_msg = f"Conversion job '{clean_id}' not found: HTTP {response.status_code}"
            try:
                err_data = response.json()
                if "error" in err_data and isinstance(err_data["error"], dict):
                    error_msg = f"{err_data['error'].get('message', error_msg)} ({err_data['error'].get('kind', '')})"
                elif "detail" in err_data:
                    error_msg = str(err_data["detail"])
            except Exception:
                error_msg += f" {response.text[:200]}"

            if response.status_code in (400, 404):
                raise ValueError(error_msg)
            raise RuntimeError(error_msg)

        job_data = response.json()

    model_id = job_data.get("model_id", "")
    return _format_job_response(job_data, model_id)


def _format_job_response(
    job_data: Dict[str, Any],
    fallback_model_id: str,
    opset: Optional[int] = None,
    quantization: Optional[str] = None,
) -> Dict[str, Any]:
    """Formats standardized conversion job response dictionary.

    Supported statuses:
        pending, running, succeeded, failed
    """
    options = dict(job_data.get("options", {}))
    resolved_opset = options.get("opset") if options.get("opset") is not None else (opset if opset is not None else 18)
    is_quantized = options.get("quantize", False)
    resolved_quantization = "uint8" if is_quantized else (quantization or "default")

    raw_status = (job_data.get("status") or "").lower()
    status_val = raw_status
    for s in ConversionStatus:
        if raw_status == s.value:
            status_val = s.value
            break

    res: Dict[str, Any] = {
        "model_id": job_data.get("model_id") or fallback_model_id,
        "status": status_val,
        "opset": resolved_opset,
        "quantization": resolved_quantization,
        "options": options,
    }

    if status_val == ConversionStatus.SUCCEEDED.value:
        res["url"] = job_data.get("url")
        res["expires_in_hours"] = 1
    elif status_val in (ConversionStatus.PENDING.value, ConversionStatus.RUNNING.value):
        res["message"] = f"Model conversion is currently {status_val}. Re-call this tool to check when ready."
        res["retry_after_seconds"] = 2
    elif status_val == ConversionStatus.FAILED.value:
        res["error"] = job_data.get("error") or "Model conversion failed on the platform."
    else:
        if job_data.get("url"):
            res["url"] = job_data.get("url")
            res["expires_in_hours"] = 1

    return res
