"""Drive the running server like two browsers would, over real WebRTC: practice, then a call.

Start the server first, then:  python -m tests.e2e_webrtc
It signs two test accounts in by writing sessions to the same database as the server.
"""
import asyncio
import base64
import fractions
import hashlib
import json
import secrets
import time

import av
import numpy as np
import websockets
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription

from app import models
from app.store import Store

URL = "ws://127.0.0.1:8000/ws"
RATE = 48_000


class Mic(MediaStreamTrack):
    """A fake microphone: silence until speak() is given PCM."""

    kind = "audio"

    def __init__(self):
        super().__init__()
        self.buffer = np.zeros(0, dtype=np.int16)
        self.pts, self.start = 0, None

    def speak(self, samples):
        self.buffer = np.concatenate([self.buffer, samples])

    async def recv(self):
        if self.start is None:
            self.start = time.monotonic()
        else:
            self.pts += 960
            await asyncio.sleep(max(0, self.start + self.pts / RATE - time.monotonic()))
        data, self.buffer = self.buffer[:960], self.buffer[960:]
        data = np.pad(data, (0, 960 - len(data)))
        frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate, frame.pts = RATE, self.pts
        frame.time_base = fractions.Fraction(1, RATE)
        return frame


def sign_in(name, language):
    """Returns (user id, headers) for a test account."""
    store, token = Store(), secrets.token_urlsafe(32)
    user = store.user_by_email(f"{name}@example.invalid")
    store.update_user(user["id"], name, language, "female")
    store.add_session(hashlib.sha256(token.encode()).hexdigest(), user["id"], int(time.time()) + 600)
    return user["id"], {"Cookie": f"vaani_session={token}"}


class Client:
    def __init__(self, headers, **join):
        self.headers, self.args = headers, join
        self.mic, self.pc = Mic(), RTCPeerConnection()
        self.loud = {0: 0.0, 1: 0.0}  # seconds of audible audio on each incoming track
        self.events: asyncio.Queue = asyncio.Queue()
        self.tasks = []

    async def connect(self):
        first = self.pc.addTransceiver(self.mic, direction="sendrecv")
        second = self.pc.addTransceiver("audio", direction="recvonly")
        await self.pc.setLocalDescription(await self.pc.createOffer())
        self.ws = await websockets.connect(URL, max_size=20_000_000, additional_headers=self.headers)
        await self.ws.send(json.dumps({
            "type": "offer", "sdp": self.pc.localDescription.sdp, **self.args}))
        answer = json.loads(await self.ws.recv())
        assert answer["type"] == "answer", answer
        await self.pc.setRemoteDescription(RTCSessionDescription(answer["sdp"], "answer"))
        for index, transceiver in enumerate((first, second)):
            self.tasks.append(asyncio.create_task(self._listen(index, transceiver.receiver.track)))
        self.tasks.append(asyncio.create_task(self._events()))

    async def _listen(self, index, track):
        try:
            while True:
                frame = await track.recv()
                pcm = frame.to_ndarray().astype(np.float32) / 32768
                if np.sqrt(np.mean(pcm**2)) > 0.01:
                    self.loud[index] += frame.samples / frame.sample_rate
        except Exception:
            pass

    async def _events(self):
        async for message in self.ws:
            await self.events.put(json.loads(message))

    async def until(self, kind, timeout=90):
        seen = []
        async with asyncio.timeout(timeout):
            while True:
                event = await self.events.get()
                seen.append(event["type"])
                if event["type"] == kind:
                    return event
                assert event["type"] != "error", event

    async def capture(self, on):
        await self.ws.send(json.dumps({"type": "capture", "on": on}))

    async def close(self):
        for task in self.tasks:
            task.cancel()
        await self.ws.close()
        await self.pc.close()


def voice(text, lang):
    return models.decode_audio(models.synthesize(text, lang), RATE)


async def solo():
    client = Client(sign_in("solo", "en")[1], mode="solo", speak="en", hear="hi")
    await client.connect()
    await asyncio.sleep(1)
    await client.capture(True)
    client.mic.speak(voice("I would like a glass of water, please.", "en"))
    result = await client.until("result")
    await asyncio.sleep(5)  # let the translated track play out
    print("solo en->hi:", result["text"], "->", result["translation"], result["timings"])
    print(f"   audible: original {client.loud[0]:.1f}s, translated {client.loud[1]:.1f}s")
    assert result["translation"] and base64.b64decode(result["audio"])
    assert client.loud[0] > 1 and client.loud[1] > 1, "both WebRTC paths must carry audio"

    # Stopping the mic right after speaking must flush the last utterance.
    client.mic.speak(voice("The library opens at nine.", "en"))
    await asyncio.sleep(2.6)
    await client.capture(False)
    result = await client.until("result")
    print("   flush on stop:", result["text"])

    # With the mic off, nothing may be transcribed.
    client.mic.speak(voice("This must not be translated.", "en"))
    await asyncio.sleep(5)
    leftover = []
    while not client.events.empty():
        leftover.append(client.events.get_nowait()["type"])
    assert not leftover, leftover
    await client.close()


async def expect(line, kind):
    async with asyncio.timeout(20):
        while True:
            message = json.loads(await line.recv())
            if message["type"] == kind:
                return message


async def call():
    (_, asha), (ravi_id, ravi) = sign_in("asha", "en"), sign_in("ravi", "ta")
    url = URL + "/line"
    async with websockets.connect(url, additional_headers=asha) as la, \
            websockets.connect(url, additional_headers=ravi) as lr:
        await la.send(json.dumps({"type": "call", "to": ravi_id}))
        call_id = (await expect(lr, "incoming"))["call_id"]
        await lr.send(json.dumps({"type": "accept", "call_id": call_id}))
        await expect(la, "connected")
        a = Client(asha, mode="call", call_id=call_id)
        b = Client(ravi, mode="call", call_id=call_id)
        await a.connect()
        await b.connect()

        await a.capture(True)
        a.mic.speak(voice("Where is the railway station?", "en"))
        heard = await b.until("result")
        mine = await a.until("result")
        await asyncio.sleep(4)
        print("call en->ta:", heard["text"], "->", heard["translation"])
        print(f"   B heard original {b.loud[0]:.1f}s + translated {b.loud[1]:.1f}s; "
              f"A got translated {a.loud[1]:.1f}s")
        assert heard["target"] == "ta" and heard["audio"]
        assert mine["mine"] and not mine["audio"]
        assert b.loud[0] > 0.8 and b.loud[1] > 0.8 and a.loud[1] == 0

        await la.send(json.dumps({"type": "hangup", "call_id": call_id}))
        assert (await expect(lr, "ended"))["reason"] == "hangup"
        await a.close()
        await b.close()


async def main():
    await solo()
    await call()
    print("PASS")


if __name__ == "__main__":
    asyncio.run(main())
