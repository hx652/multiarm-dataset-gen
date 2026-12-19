FROM multiarm-world:dev

ARG PIP_INDEX_URL=""
RUN /opt/venv/bin/pip install --no-cache-dir \
        ${PIP_INDEX_URL:+-i "${PIP_INDEX_URL}"} \
        "pydantic>=2.7,<3" \
        pycollada \
        ruff \
        scipy \
        trimesh \
        "viser==1.1.1"
