FROM flwr/superexec:1.21.0

COPY docker/patch_flower_runtime.py /tmp/patch_flower_runtime.py

RUN python /tmp/patch_flower_runtime.py

WORKDIR /app

COPY --chown=app:app pyproject.toml README.md .python-version uv.lock ./
COPY --chown=app:app src ./src
COPY --chown=app:app main.py ./
COPY --chown=app:app data ./data
COPY --chown=app:app forge ./forge
RUN python -m pip install uv \
    && uv sync


ENTRYPOINT ["uv", "run", "--", "flower-superexec"]
