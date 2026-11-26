"""Image-only transport for the minimal-symbolic streaming service."""

import base64
import io
import json
import os
import urllib.request

import numpy as np
from PIL import Image

from agentmem.agent.minimal_symbolic import current_frame_indices


class MinimalVLMClient:
    """Keep current observations locally; predicted historical memory lives on the server."""

    def __init__(self, url):
        self.url = url
        self.session_id = os.environ.get('AMAM_SESSION_ID', 'default')
        self.step = -1
        self.previous = -1
        self.frames = {}

    def request(self, payload):
        payload = dict(payload, session_id=self.session_id)
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
        if 'error' in result:
            raise ValueError(result['error'])
        return result

    def reset(self, goal, task, case):
        self.step = self.previous = -1
        self.frames.clear()
        self.request(dict(reset=True, goal=goal, task=task, case=case))

    def append(self, image):
        """Append one RGB head observation [H,W,3] at the next control step."""
        self.step += 1
        self.frames[self.step] = np.asarray(image, dtype=np.uint8).copy()

    def predict(self):
        """Send the causal current window and return the model's full JSON output."""
        indices = current_frame_indices(self.step, self.previous)
        images = []
        for index in indices:
            buffer = io.BytesIO()
            Image.fromarray(self.frames[index]).resize((320, 240), Image.Resampling.BILINEAR).save(buffer, format='PNG')
            images.append(base64.b64encode(buffer.getvalue()).decode())
        result = self.request(dict(endpoint=self.step, frame_indices=indices, images=images))
        self.previous = self.step
        self.frames.clear()
        return result
