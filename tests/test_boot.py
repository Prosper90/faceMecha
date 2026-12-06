import pytest
from aiohttp.test_utils import TestClient, TestServer

from track import create_app


@pytest.fixture
async def client():
    app = create_app()
    # Prevent capture loop from requiring camera/model during boot test
    app.on_startup.clear()
    app.on_cleanup.clear()
    from track import RUNNING_KEY
    app[RUNNING_KEY] = False
    server = TestServer(app)
    client = TestClient(server)
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_root_returns_200(client):
    resp = await client.get("/")
    assert resp.status == 200
    text = await resp.text()
    assert "<html" in text.lower()


@pytest.mark.asyncio
async def test_ws_upgrades(client):
    ws = await client.ws_connect("/ws")
    assert not ws.closed
    await ws.close()
