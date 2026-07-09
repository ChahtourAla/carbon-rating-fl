FROM flwr/superlink:1.21.0

COPY docker/patch_flower_runtime.py /tmp/patch_flower_runtime.py

RUN python /tmp/patch_flower_runtime.py
