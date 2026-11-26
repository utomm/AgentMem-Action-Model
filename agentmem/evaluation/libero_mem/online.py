"""Predicted-only streaming adapters for the two simulator clients."""
import base64
import io
import json
import os
import re
import urllib.request

import numpy as np
from PIL import Image


def request(payload):
    data=json.dumps(payload).encode()
    req=urllib.request.Request(os.environ['AMAM_URL'],data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=300) as response:
        result=json.load(response)
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


class Stream:
    def __init__(self,period):
        self.period=period
        self.frames=[]
        request({'reset':True})

    def append(self,image):
        self.frames.append(np.asarray(image,dtype=np.uint8).copy())

    def predict(self,goal):
        assert 1<=len(self.frames)<=self.period,len(self.frames)
        indices=np.linspace(0,len(self.frames)-1,min(8,len(self.frames)),dtype=int)
        images=[]
        for i in indices:
            buffer=io.BytesIO()
            Image.fromarray(self.frames[i]).save(buffer,format='PNG')
            images.append(base64.b64encode(buffer.getvalue()).decode())
        result=request({'goal':goal,'images':images})
        self.frames=[]
        steering={'task':re.sub(r'\s*;\s*operation\s+\d+(?:\s+of\s+\d+)?\s*$','',result['task']).strip()}
        if result.get('hints'):
            steering['hints']=result['hints']
        return steering


def install_libero(external,gripper_threshold):
    base_environment=external.get_libero_env
    base_policy=external.websocket_client_policy.WebsocketClientPolicy
    active={}
    class Environment:
        def __init__(self,env):
            self.environment=env
            self.stream=None
            self.observation=None
        def __getattr__(self,name):
            return getattr(self.environment,name)
        def reset(self):
            self.stream=None
            self.observation=self.environment.reset()
            return self.observation
        def set_init_state(self,state):
            self.observation=self.environment.set_init_state(state)
            return self.observation
        def step(self,action):
            result=self.environment.step(action)
            self.observation=result[0]
            if self.stream is not None:
                self.stream.append(self.observation['agentview_image'][::-1])
            return result
    def factory(task,resolution,seed):
        env,goal=base_environment(task,resolution,seed)
        active['env']=Environment(env)
        return active['env'],goal
    class Policy:
        def __init__(self,host,port):
            self.policy=base_policy(host,port)
        def reset(self):
            self.policy.reset()
            env=active['env']
            env.stream=Stream(16)
            env.stream.append(env.observation['agentview_image'][::-1])
        def infer(self,payload):
            steering=active['env'].stream.predict(payload['task'])
            payload=dict(payload)
            payload['prompt']='Task: '+payload['task']+';\nCurrent Subgoal: '+json.dumps(steering,separators=(',',':'))+';\nAction: '
            return self.policy.infer(payload)
    external.get_libero_env=factory
    external.websocket_client_policy.WebsocketClientPolicy=Policy
