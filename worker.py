"""Entry point for the RQ worker.

This module initializes a Redis connection and starts an RQ worker
to process background tasks in the 'default' queue.
"""

from redis import Redis
from rq import Worker

from src.constants import REDIS_HOST, REDIS_PORT

if __name__ == "__main__":
    conn = Redis(host=REDIS_HOST, port=REDIS_PORT)
    worker = Worker(queues=["default"], connection=conn)
    worker.work(with_scheduler=True)
