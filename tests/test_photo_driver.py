import io

import cv2
import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer

from track import create_app, RUNNING_KEY


@pytest.fixture
async def client():
    app = create_app()
    app.on_startup.clear()
    app.on_cleanup.clear()
    app[RUNNING_KEY] = False
    server = TestServer(app)
    client = TestClient(server)
    await client.start_server()
    try:
        yield client
    finally:
        await client.close()


def _png_bytes(img):
    ok, buf = cv2.imencode('.png', img)
    assert ok
    return buf.tobytes()


@pytest.mark.asyncio
async def test_source_rejects_no_face(client):
    img = cv2.imread('eval/fixtures/no_face.png')
    from aiohttp import FormData
    fd = FormData()
    fd.add_field('file', _png_bytes(img), filename='no_face.png', content_type='image/png')
    resp = await client.post('/source', data=fd)
    assert resp.status == 400
    body = await resp.json()
    assert not body['ok']
    assert 'no face' in body['reason'].lower()


@pytest.mark.asyncio
async def test_source_accepts_good_portrait_and_serves_frame(client):
    img = cv2.imread('eval/fixtures/lena.jpg')
    from aiohttp import FormData
    fd = FormData()
    fd.add_field('file', _png_bytes(img), filename='lena.png', content_type='image/png')
    resp = await client.post('/source', data=fd)
    assert resp.status == 200
    body = await resp.json()
    assert body['ok']

    frame = await client.get('/frame.jpg')
    assert frame.status == 200
    assert frame.headers['Content-Type'].startswith('image/jpeg')
    data = await frame.read()
    assert len(data) > 1000
