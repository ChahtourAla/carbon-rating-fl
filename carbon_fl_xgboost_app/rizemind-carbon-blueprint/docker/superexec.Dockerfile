FROM flwr/superexec:1.25.0

WORKDIR /app

COPY --chown=app:app pyproject.toml README.md .python-version uv.lock ./
COPY --chown=app:app src ./src
COPY --chown=app:app main.py ./
COPY --chown=app:app networks.json ./
COPY --chown=app:app forge ./forge
RUN python -m pip install uv \
    && uv sync --locked --no-dev


ENTRYPOINT ["uv", "run", "--no-sync", "--", "flower-superexec"]
