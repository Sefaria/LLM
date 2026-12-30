#!/bin/bash

# exec: celery gets the SIGTERM that Kubernetes sends, and can finish its running tasks
exec celery -A celery_setup.app worker -Q ${QUEUE_NAME} -l INFO --concurrency 4
