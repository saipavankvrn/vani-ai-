"""Who is online, and who is calling whom.

Each signed-in browser keeps one "line" open (a WebSocket). Calls are set up over it: ring,
accept or decline, hang up. The audio itself goes over the media socket (see rtc.py).
State is in memory, so the app must run as a single instance.
"""
import asyncio
import logging
import time
import uuid

from . import config
from .rtc import Room

log = logging.getLogger("calls")


def public(user: dict) -> dict:
    """What one user may see about another: never the email."""
    return {"id": user["id"], "name": user["name"] or "Unnamed", "language": user["language"]}


class Line:
    def __init__(self, user: dict, send) -> None:
        self.user = user
        self._send = send

    async def send(self, message: dict) -> None:
        try:
            await self._send(message)
        except Exception:
            log.debug("Line went away", exc_info=True)


class Call:
    def __init__(self, caller: Line, callee: dict) -> None:
        self.id = uuid.uuid4().hex
        self.caller, self.callee = caller.user, callee
        self.caller_line = caller
        self.callee_line: Line | None = None   # the device that answered
        self.room = Room()
        self.started_at = int(time.time())
        self.answered: float | None = None
        self.timeout: asyncio.Task | None = None

    def has(self, user_id: str) -> bool:
        return user_id in (self.caller["id"], self.callee["id"])


class Hub:
    def __init__(self, store) -> None:
        self.store = store
        self.lines: dict[str, set[Line]] = {}
        self.calls: dict[str, Call] = {}

    def online(self, user_id: str) -> bool:
        return user_id in self.lines

    def busy(self, user_id: str) -> bool:
        return any(c.has(user_id) for c in self.calls.values())

    def join(self, line: Line) -> None:
        self.lines.setdefault(line.user["id"], set()).add(line)

    async def leave(self, line: Line) -> None:
        user_id = line.user["id"]
        self.lines.get(user_id, set()).discard(line)
        if not self.lines.get(user_id):
            self.lines.pop(user_id, None)
        for call in list(self.calls.values()):
            if line in (call.caller_line, call.callee_line):
                await self.end(call, "lost", by=line)
            elif call.callee["id"] == user_id and not call.callee_line and not self.online(user_id):
                await self.end(call, "lost")

    async def dial(self, line: Line, to: str) -> None:
        me = line.user
        target = await asyncio.to_thread(self.store.user, to) if to.isdigit() and len(to) == 8 else None
        problem = ""
        if to == me["id"]:
            problem = "That is your own ID. Enter the other person's ID."
        elif not target:
            problem = "No one has that ID. Check the 8 digits."
        elif not self.online(to):
            problem = "offline"
        elif self.busy(me["id"]):
            problem = "You are already in a call."
        elif self.busy(to):
            problem = "That person is on another call."
        if problem:
            if problem == "offline":
                problem = f"{public(target)['name']} is not online. They need to have Vaani open."
                await self._log(uuid.uuid4().hex, me["id"], to, int(time.time()), "missed", 0)
            await line.send({"type": "call_failed", "message": problem})
            return
        call = Call(line, target)
        self.calls[call.id] = call
        call.timeout = asyncio.create_task(self._ring_out(call))
        await line.send({"type": "ringing", "call_id": call.id, "peer": public(target)})
        for other in list(self.lines.get(to, ())):
            await other.send({"type": "incoming", "call_id": call.id, "peer": public(me)})

    async def _ring_out(self, call: Call) -> None:
        await asyncio.sleep(config.RING_SECONDS)
        call.timeout = None
        await self.end(call, "missed")

    async def accept(self, line: Line, call_id: str) -> None:
        call = self.calls.get(call_id)
        if not call or line.user["id"] != call.callee["id"] or call.callee_line:
            await line.send({"type": "ended", "call_id": call_id, "reason": "gone"})
            return
        call.callee_line, call.answered = line, time.monotonic()
        call.callee = line.user  # their current language
        if call.timeout:
            call.timeout.cancel()
        for other in list(self.lines.get(line.user["id"], ())):
            if other is not line:
                await other.send({"type": "ended", "call_id": call.id, "reason": "elsewhere"})
        await call.caller_line.send({"type": "connected", "call_id": call.id, "peer": public(call.callee)})
        await line.send({"type": "connected", "call_id": call.id, "peer": public(call.caller)})

    async def hang_up(self, line: Line, call_id: str) -> None:
        call = self.calls.get(call_id)
        if not call:
            return
        mine = line is call.caller_line or line is call.callee_line
        ringing_me = not call.callee_line and line.user["id"] == call.callee["id"]
        if mine or ringing_me:
            reason = "declined" if ringing_me else "hangup" if call.answered else "cancelled"
            await self.end(call, reason, by=line)

    async def mute(self, line: Line, call_id: str, on: bool) -> None:
        call = self.calls.get(call_id)
        if call and call.answered:
            other = call.callee_line if line is call.caller_line else call.caller_line
            if line in (call.caller_line, call.callee_line):
                await other.send({"type": "peer_muted", "call_id": call_id, "on": on})

    async def end(self, call: Call, reason: str, by: Line | None = None) -> None:
        if self.calls.pop(call.id, None) is None:
            return
        if call.timeout:
            call.timeout.cancel()
        call.room.members.clear()  # nothing more is translated to either side
        others = [call.caller_line]
        others += [call.callee_line] if call.callee_line else self.lines.get(call.callee["id"], ())
        for line in list(others):
            if line is not by:
                await line.send({"type": "ended", "call_id": call.id, "reason": reason})
        seconds = int(time.monotonic() - call.answered) if call.answered else 0
        status = "answered" if call.answered else "declined" if reason == "declined" else "missed"
        await self._log(call.id, call.caller["id"], call.callee["id"], call.started_at, status, seconds)

    async def _log(self, *row) -> None:
        try:
            await asyncio.to_thread(self.store.add_call, *row)
        except Exception:
            log.warning("Could not save the call", exc_info=True)
