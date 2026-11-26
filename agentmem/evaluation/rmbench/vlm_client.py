"""Predicted-only RMBench conditioning with one observation per control step."""

import json
import os

from agentmem.agent.minimal_client import MinimalVLMClient


class PredictedEnvironment:
    """Share current images between the VLM, VLA and recorder without reading oracle state."""

    def __init__(self, env, task, protocol):
        self.env, self.task = env, task
        self.stream = MinimalVLMClient(os.environ['AMAM_URL'])
        self.last = None

    def reset_oracle(self):
        self.stream.reset(os.environ['AMAM_GOAL'], self.task, json.loads(os.environ['AMAM_CASE_JSON']))
        self.observation = self.env.get_obs()
        self.stream.append(self.observation['observation']['head_camera']['rgb'])

    def take_action(self, action, action_type):
        result = self.env.take_action(action, action_type=action_type)
        self.observation = self.env.get_obs()
        self.stream.append(self.observation['observation']['head_camera']['rgb'])
        return result

    def get_oracle(self):
        """Return model steering in the evaluation interface; retain hints but not facts."""
        if self.env.eval_success:
            return dict(status='success', reason=None)
        if self.env.take_action_cnt >= self.env.step_lim:
            return dict(status='step_limit', reason='step_limit')
        if self.stream.step == self.stream.previous:
            return self.last
        try:
            result = self.stream.predict()
        except ValueError as error:
            return dict(status='invalid_vlm_prediction', reason=str(error))
        steering = {k: result[k] for k in ('task', 'hints') if k in result}
        self.last = dict(status='running', reason=None, vla_steering=steering,
                         state_id=f'vlm_{self.stream.step}', prediction=result)
        return self.last
