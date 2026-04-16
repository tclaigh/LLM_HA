import os
import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch
from main import app, MOCK_RESPONSE

# Set MOCK_MODE to True for tests by default to avoid real API calls
# However, for unit tests we usually mock the external service anyway.
# We will test both the logic when MOCK_MODE is True (app logic) and False (Mocking external API).

client = TestClient(app)

def test_read_root():
    response = client.get("/")
    assert response.status_code == 200
    # It redirects to /static/index.html, but TestClient follows redirects by default?
    # Actually TestClient.get follow_redirects defaults to True in newer versions, check history.
    # The response.url should be .../static/index.html
    assert str(response.url).endswith("/static/index.html")

def test_process_text_mock_mode_active():
    """Test /process-text when MOCK_MODE is env var is set (simulated via patch)"""
    # Patch MOCK_MODE in main module
    with patch("main.MOCK_MODE", True):
        response = client.post("/process-text", json={"text": "Hello"})
        assert response.status_code == 200
        assert response.json() == MOCK_RESPONSE

def test_process_text_real_mode_mock_api():
    """Test /process-text when MOCK_MODE is False, but we mock the Gemini API"""
    with patch("main.MOCK_MODE", False), patch("main.USE_DSPY", False), patch("main.USE_ASIR", False):
        # main.client is already instantiated at module level. We must patch IT.
        # We need to simulate the client object structure
        with patch("main.client") as MockClientInstance:
            # Setup Mock Response
            mock_response = MagicMock()
            mock_response.text = '{"analysis": {}, "adjustment": {}}'
            
            # Use configure_mock to set nested attributes if needed, or just set them
            MockClientInstance.models.generate_content.return_value = mock_response

            with patch("main.API_KEY", "fake_key"):
                response = client.post("/process-text", json={"text": "I can't hear well"})
                assert response.status_code == 200
                assert response.json() == {
                    "analysis": {},
                    "adjustment": {},
                    "thought_process": {"thinking_content": "No thinking process captured."}
                }
                
                # Verify API was called
                MockClientInstance.models.generate_content.assert_called_once()

def test_upload_audio_mock_mode_active():
    """Test /upload-audio when MOCK_MODE is True"""
    with patch("main.MOCK_MODE", True):
        # Create a dummy audio file
        # Use a small valid file or just bytes if the endpoint doesn't validate strictly
        files = {'file': ('test.wav', b'fake audio content', 'audio/wav')}
        response = client.post("/upload-audio", files=files)
        assert response.status_code == 200
        assert response.json() == MOCK_RESPONSE

def test_missing_api_key_error():
    """Test error response when API Key is missing and MOCK_MODE is False"""
    with patch("main.MOCK_MODE", False):
        # Patch API_KEY to be None/Empty
        with patch("main.API_KEY", None):
            response = client.post("/process-text", json={"text": "Hello"})
            # The code returns JSONResponse(status_code=500, content={"error": "Gemini API Key not configured."})
            assert response.status_code == 500
            assert response.json()["error"] == "Gemini API Key not configured."
