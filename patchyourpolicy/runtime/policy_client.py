"""Generic policy-server client (host/port). The protocol is a JSON message per step over a websocket:
  request  {"observation": {...}, "prompt": "..."}       response {"actions": [[...], ...]}   (an action chunk)
Use it for the base policy and the patch policy servers (e.g. the RoboDojo / XPolicyLab policy servers of OpenWAM or Fast-WAM).
Chunks are executed open-loop for `replan` steps (OpenWAM-alpha: 8 actions per call)."""
from __future__ import annotations

import json
from collections import deque


class ChunkedPolicy:
    def __init__(self, host: str, port: int, replan: int = 8, prompt: str | None = None):
        self.url, self.replan, self.prompt = f"ws://{host}:{port}", replan, prompt
        self.queue: deque = deque()
        self._ws = None

    def _conn(self):
        if self._ws is None:
            from websockets.sync.client import connect
            self._ws = connect(self.url, max_size=None)
        return self._ws

    def __call__(self, obs: dict, prompt: str | None = None):
        if not self.queue:
            ws = self._conn()
            ws.send(json.dumps(dict(observation=obs, prompt=prompt or self.prompt)))
            self.queue.extend(json.loads(ws.recv())["actions"][: self.replan])
        return self.queue.popleft()

    def reset(self):
        self.queue.clear()
