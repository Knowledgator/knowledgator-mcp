"""End-to-end tests for model ONNX conversion with agent polling loop using live Knowledgator API."""

import asyncio
import httpx
import pytest

from knowledgator_mcp.client import get_client_context
from knowledgator_mcp.tools import model_tools
from knowledgator_mcp.tools.model_tools import ConversionStatus

# Supported test models for ONNX conversion E2E suite
SUPPORTED_MODELS = [
    "gliclass-edge-v3-0",
    "gliner-bi-small-v1-0",
]

CONVERSION_TEST_CASES = [
    # (model_id, quantization, expected_quantize, expected_suffix)
    ("gliclass-edge-v3-0", "uint8", True, "-18-q.zip"),
    ("gliclass-edge-v3-0", "default", False, "-18.zip"),
    ("gliner-bi-small-v1-0", "uint8", True, "-18-q.zip"),
    ("gliner-bi-small-v1-0", "default", False, "-18.zip"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id,quantization,expected_quantize,expected_suffix",
    CONVERSION_TEST_CASES,
    ids=[
        "gliclass-edge-v3-0-uint8",
        "gliclass-edge-v3-0-default-fp32",
        "gliner-bi-small-v1-0-uint8",
        "gliner-bi-small-v1-0-default-fp32",
    ],
)
async def test_e2e_convert_model_onnx_agent_loop(
    model_id: str,
    quantization: str,
    expected_quantize: bool,
    expected_suffix: str,
):
    """Mimics the agent loop: requests conversion, handles cached or polls every 2s until succeeded."""
    max_wait_seconds = 180.0
    elapsed = 0.0
    poll_interval = 2.0

    while elapsed < max_wait_seconds:
        result = await model_tools.convert_model_onnx(
            model_id=model_id,
            opset=18,
            quantization=quantization,
        )

        assert isinstance(result, dict)
        assert result.get("model_id") == model_id
        assert result.get("opset") == 18
        assert result.get("quantization") == quantization

        options = result.get("options", {})
        assert options.get("opset") == 18
        assert options.get("quantize") is expected_quantize

        status = result.get("status")

        # Case 1: Already converted / cached on the API side (or just finished)
        if status == ConversionStatus.SUCCEEDED.value:
            url = result.get("url")
            assert url is not None, "URL must be present when status is succeeded"
            assert "cdn." in url and ".knowledgator.com" in url
            assert f"/export/{model_id}{expected_suffix}" in url
            assert result.get("expires_in_hours") == 1
            return

        # Case 2: In-progress conversion (fresh or queued)
        elif status in (ConversionStatus.PENDING.value, ConversionStatus.RUNNING.value):
            assert result.get("retry_after_seconds") == 2
            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        # Case 3: Terminal failure
        elif status == ConversionStatus.FAILED.value:
            pytest.fail(f"Conversion failed on platform: {result.get('error')}")
        else:
            pytest.fail(f"Unexpected conversion status: {status}")

    pytest.fail(f"Agent loop timed out waiting for conversion after {max_wait_seconds}s")


@pytest.mark.asyncio
@pytest.mark.parametrize("model_id", SUPPORTED_MODELS)
async def test_e2e_get_model_conversion_status_live(model_id: str):
    """Verify querying status of an existing conversion job on live API."""
    client, server_url, headers = get_client_context()
    convert_url = f"{server_url.rstrip('/')}/models/{model_id}/convert/"
    payload = {"opset": 18, "quantize": True}

    async with httpx.AsyncClient(timeout=30.0) as http_client:
        raw_resp = await http_client.post(convert_url, json=payload, headers=headers)
        assert raw_resp.status_code == 200
        job_id = raw_resp.json()["id"]

    status_res = await model_tools.get_model_conversion_status(conversion_id=job_id)
    assert isinstance(status_res, dict)
    assert status_res.get("model_id") == model_id
    assert status_res.get("status") in (
        ConversionStatus.SUCCEEDED.value,
        ConversionStatus.RUNNING.value,
        ConversionStatus.PENDING.value,
    )
    assert status_res.get("opset") == 18

    # If succeeded, verify CDN link
    if status_res.get("status") == ConversionStatus.SUCCEEDED.value:
        assert "cdn." in status_res.get("url", "") and ".knowledgator.com" in status_res.get("url", "")
        assert "Signature=" in status_res.get("url", "")
        assert status_res.get("expires_in_hours") == 1


@pytest.mark.asyncio
async def test_e2e_convert_model_nonexistent_live_error():
    """Verify clean error handling when requesting conversion for nonexistent model."""
    with pytest.raises(ValueError) as excinfo:
        await model_tools.convert_model_onnx(
            model_id="nonexistent-model-xyz-9999",
            opset=18,
            quantization="uint8",
        )
    assert "doesn't exist" in str(excinfo.value).lower() or "400" in str(excinfo.value)


@pytest.mark.asyncio
async def test_e2e_get_conversion_status_nonexistent_live_error():
    """Verify clean error handling when querying nonexistent conversion job ID."""
    with pytest.raises(ValueError) as excinfo:
        await model_tools.get_model_conversion_status(
            conversion_id="00000000-0000-0000-0000-000000000000"
        )
    assert "doesn't exist" in str(excinfo.value).lower() or "400" in str(excinfo.value)
