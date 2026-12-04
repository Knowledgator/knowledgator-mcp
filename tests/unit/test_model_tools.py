"""Unit tests for stateless model conversion tools across lifecycle statuses."""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from knowledgator_mcp.tools import model_tools
from knowledgator_mcp.tools.model_tools import ConversionStatus


def test_map_quantization_payload():
    """Verify semantic quantization parameter mapping to backend options."""
    # uint8 (quantize = True)
    for val in ("uint8", "UINT8"):
        payload = model_tools.map_quantization_payload(opset=18, quantization=val)
        assert payload == {"opset": 18, "quantize": True}

    # default / FP32 (quantize = False)
    for val in ("default", "DEFAULT", ""):
        payload = model_tools.map_quantization_payload(opset=18, quantization=val)
        assert payload == {"opset": 18, "quantize": False}


@pytest.mark.asyncio
async def test_convert_model_onnx_succeeded():
    """Verify non-blocking response when job is succeeded."""
    mock_job = {
        "id": "job-12345",
        "model_id": "gliclass-edge-v3-0",
        "status": "succeeded",
        "options": {"opset": 18, "quantize": True},
        "url": "https://cdn.platform.knowledgator.com/export/gliclass-edge-v3-0-18-q.zip?Expires=1794998259",
    }

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = mock_job

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await model_tools.convert_model_onnx(
            model_id="gliclass-edge-v3-0",
            opset=18,
            quantization="uint8",
        )

    assert res["model_id"] == "gliclass-edge-v3-0"
    assert res["status"] == ConversionStatus.SUCCEEDED.value
    assert res["opset"] == 18
    assert res["quantization"] == "uint8"
    assert res["options"] == {"opset": 18, "quantize": True}
    assert res["url"] == mock_job["url"]
    assert res["expires_in_hours"] == 1


@pytest.mark.asyncio
async def test_convert_model_onnx_running():
    """Verify non-blocking response when job is currently running."""
    mock_job = {
        "id": "job-running-1",
        "model_id": "gliclass-edge-v3-0",
        "status": "running",
        "options": {"opset": 18, "quantize": True},
    }

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = mock_job

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await model_tools.convert_model_onnx(
            model_id="gliclass-edge-v3-0",
            opset=18,
            quantization="uint8",
        )

    assert res["model_id"] == "gliclass-edge-v3-0"
    assert res["status"] == ConversionStatus.RUNNING.value
    assert res["retry_after_seconds"] == 2
    assert "running" in res["message"].lower()
    assert "url" not in res


@pytest.mark.asyncio
async def test_convert_model_onnx_pending():
    """Verify non-blocking response when job is queued/pending."""
    mock_job = {
        "id": "job-pending-1",
        "model_id": "gliclass-edge-v3-0",
        "status": "pending",
        "options": {"opset": 18, "quantize": True},
    }

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = mock_job

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await model_tools.convert_model_onnx(
            model_id="gliclass-edge-v3-0",
            opset=18,
            quantization="uint8",
        )

    assert res["model_id"] == "gliclass-edge-v3-0"
    assert res["status"] == ConversionStatus.PENDING.value
    assert res["retry_after_seconds"] == 2
    assert "pending" in res["message"].lower()
    assert "url" not in res


@pytest.mark.asyncio
async def test_convert_model_onnx_failed():
    """Verify response when job has failed on the backend."""
    mock_job = {
        "id": "job-failed-1",
        "model_id": "gliclass-edge-v3-0",
        "status": "failed",
        "options": {"opset": 18, "quantize": True},
        "error": "Out of memory during graph optimization",
    }

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = mock_job

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=mock_resp):
        res = await model_tools.convert_model_onnx(
            model_id="gliclass-edge-v3-0",
            opset=18,
            quantization="uint8",
        )

    assert res["model_id"] == "gliclass-edge-v3-0"
    assert res["status"] == ConversionStatus.FAILED.value
    assert res["error"] == "Out of memory during graph optimization"
    assert "url" not in res


@pytest.mark.asyncio
async def test_convert_model_onnx_nonexistent_model_error():
    """Verify 400 error for nonexistent model raises ValueError."""
    err_resp = MagicMock(status_code=400)
    err_resp.json.return_value = {
        "error": {
            "kind": "user.invalid_input.object_doesnt_exist",
            "message": "Model doesn't exist",
            "details": None,
        }
    }

    with patch("httpx.AsyncClient.post", new_callable=AsyncMock, return_value=err_resp):
        with pytest.raises(ValueError, match="Model doesn't exist"):
            await model_tools.convert_model_onnx(model_id="nonexistent-model-xyz")


@pytest.mark.asyncio
async def test_convert_model_onnx_empty_model_id():
    """Verify empty model_id raises ValueError immediately."""
    with pytest.raises(ValueError, match="model_id cannot be empty"):
        await model_tools.convert_model_onnx(model_id="   ")


@pytest.mark.asyncio
async def test_get_model_conversion_status_success():
    """Verify get_model_conversion_status retrieves status."""
    mock_job = {
        "id": "job-status-123",
        "model_id": "gliclass-edge-v3-0",
        "status": "succeeded",
        "options": {"opset": 18, "quantize": True},
        "url": "https://cdn.platform.knowledgator.com/export/status.zip",
    }

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = mock_job

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=mock_resp):
        res = await model_tools.get_model_conversion_status("job-status-123")

    assert res["model_id"] == "gliclass-edge-v3-0"
    assert res["status"] == ConversionStatus.SUCCEEDED.value
    assert res["opset"] == 18
    assert res["quantization"] == "uint8"
    assert res["options"] == {"opset": 18, "quantize": True}
    assert res["url"] == "https://cdn.platform.knowledgator.com/export/status.zip"
    assert res["expires_in_hours"] == 1


@pytest.mark.asyncio
async def test_get_model_conversion_status_not_found():
    """Verify 400 error for nonexistent conversion job raises ValueError."""
    err_resp = MagicMock(status_code=400)
    err_resp.json.return_value = {
        "error": {
            "kind": "user.invalid_input.object_doesnt_exist",
            "message": "Convert doesn't exist",
            "details": None,
        }
    }

    with patch("httpx.AsyncClient.get", new_callable=AsyncMock, return_value=err_resp):
        with pytest.raises(ValueError, match="Convert doesn't exist"):
            await model_tools.get_model_conversion_status("00000000-0000-0000-0000-000000000000")
