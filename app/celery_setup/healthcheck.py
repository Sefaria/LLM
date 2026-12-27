"""
Liveness check for the worker in this pod: exits 0 if the worker answers a ping sent through Redis.

A worker that lost its Redis connection keeps its process alive, so only a round trip shows the problem.
Checking that Redis is reachable is not enough, as this script would open its own, working connection.
"""
import socket
import sys

from celery_setup.app import app

PING_TIMEOUT_SECONDS = 10


def worker_responds(celery_app, hostname, timeout=PING_TIMEOUT_SECONDS):
    worker_name = f"celery@{hostname}"
    try:
        replies = celery_app.control.inspect(destination=[worker_name], timeout=timeout).ping()
    except Exception as e:
        print(f"Ping failed: {type(e).__name__}: {e}", file=sys.stderr)
        return False
    return worker_name in (replies or {})


if __name__ == "__main__":
    sys.exit(0 if worker_responds(app, socket.gethostname()) else 1)
