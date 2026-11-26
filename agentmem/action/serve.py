"""Local websocket serving for exported Action checkpoints."""

import argparse
from http import HTTPStatus
import threading

from . import msgpack_numpy
import torch
from websockets.sync.server import serve

from .benchmark_policy import BenchmarkPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--benchmark', choices=['robomme', 'libero_mem', 'rmbench', 'robodojo'], required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    policy = BenchmarkPolicy(args.checkpoint, args.benchmark, args.device)
    lock = threading.Lock()

    def handle(socket):
        packer = msgpack_numpy.Packer()
        socket.send(packer.pack({'action_horizon': policy.policy.config['action_horizon']}))
        for message in socket:
            observation = msgpack_numpy.unpackb(message)
            with lock:
                result = policy.infer(observation)
            socket.send(packer.pack(result))

    def health(connection, request):
        if request.path == '/health':
            return connection.respond(HTTPStatus.OK, 'healthy')

    print('VLA_READY', flush=True)
    with serve(handle, '127.0.0.1', args.port, compression=None, max_size=None, ping_interval=None, process_request=health) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
