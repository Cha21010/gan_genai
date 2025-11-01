# syntax=docker/dockerfile:1.6
FROM python:3.12-slim-bookworm

# Install curl (needed for uv installer)
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*

# Install uv
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"

# Set workdir
WORKDIR /code

# Copy dependency files
COPY pyproject.toml uv.lock /code/

# Install dependencies
RUN uv sync --frozen

# --- Add .venv binaries to PATH ---
ENV PATH="/code/.venv/bin:$PATH"

# Copy only the app source (using .dockerignore to exclude junk)
COPY ./app /code/app
COPY ./helper_lib /code/helper_lib
COPY ./checkpoints /code/checkpoints

# Expose FastAPI port
EXPOSE 80

# Start the FastAPI app with uvicorn
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80"]
