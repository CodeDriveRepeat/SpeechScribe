"""Loopback-only caption viewer with a small acknowledged WebSocket protocol."""

import asyncio
import json
from collections import deque
from http import HTTPStatus

VIEWER = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SpeechScribe live captions</title><style>body{color:#edf2fc;background:#0b101a;font:1.2rem/1.7 system-ui;margin:0;padding:2rem;max-width:70rem}h1{font-size:1.5rem;color:#81b6ff}#status{color:#abbcd5;font-size:1rem}#captions{font-size:clamp(1.5rem,4vw,3rem)}p{margin:1rem 0}</style><h1>SpeechScribe live captions</h1><p id="status" role="status">Connecting…</p><main id="captions" aria-live="polite" aria-relevant="additions"></main><script>const ws=new WebSocket('ws://'+location.host);ws.onopen=()=>document.querySelector('#status').textContent='Waiting for speech';ws.onclose=()=>document.querySelector('#status').textContent='Connection closed. Reload to reconnect.';ws.onmessage=e=>{const packet=JSON.parse(e.data);if(packet.type!=='transcript')return;for(const segment of packet.segments){const p=document.createElement('p');p.textContent=(segment.speaker_label?segment.speaker_label+': ':'')+segment.text;document.querySelector('#captions').append(p);while(document.querySelector('#captions').children.length>100)document.querySelector('#captions').firstElementChild.remove()}document.querySelector('#status').textContent='Receiving captions';window.scrollTo(0,document.body.scrollHeight)}</script></html>"""


def validate_packet(packet):
    if (
        not isinstance(packet, dict)
        or packet.get("type") != "transcript"
        or not isinstance(packet.get("session_id"), str)
    ):
        raise ValueError("Expected a transcript packet with a session_id")
    segments = packet.get("segments")
    if not isinstance(segments, list) or len(segments) > 500:
        raise ValueError("Expected at most 500 transcript segments")
    for segment in segments:
        if (
            not isinstance(segment, dict)
            or not isinstance(segment.get("text"), str)
            or len(segment["text"]) > 10000
        ):
            raise ValueError(
                "Caption text must be a string of at most 10000 characters"
            )
        if segment.get("speaker_label") is not None and not isinstance(
            segment["speaker_label"], str
        ):
            raise ValueError("Speaker label must be a string")
    return packet


async def serve_captions(port=8765, ready=None):
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed

    history = deque(maxlen=100)
    clients = set()

    async def request(connection, request):
        if request.headers.get("Upgrade", "").lower() != "websocket":
            response = connection.respond(
                HTTPStatus.OK if request.path == "/" else HTTPStatus.NOT_FOUND,
                VIEWER if request.path == "/" else "Not found",
            )
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            response.headers["Cache-Control"] = "no-store"
            return response
        if request.path != "/":
            return connection.respond(HTTPStatus.NOT_FOUND, "Not found")

    async def handler(client):
        clients.add(client)
        try:
            for item in history:
                await client.send(item)
            async for message in client:
                try:
                    packet = validate_packet(json.loads(message))
                except (ValueError, TypeError):
                    await client.close(code=1008, reason="Invalid transcript packet")
                    return
                serialized = json.dumps(packet)
                history.append(serialized)
                for viewer in tuple(clients - {client}):
                    try:
                        await viewer.send(serialized)
                    except ConnectionClosed:
                        clients.discard(viewer)
                await client.send(
                    json.dumps({"type": "ack", "session_id": packet["session_id"]})
                )
        except ConnectionClosed:
            pass
        finally:
            clients.discard(client)

    async with serve(
        handler,
        "127.0.0.1",
        port,
        origins=[None, f"http://127.0.0.1:{port}", f"http://localhost:{port}"],
        process_request=request,
        max_size=1024 * 1024,
    ) as server:
        if ready is not None:
            ready(server)
        await server.serve_forever()
