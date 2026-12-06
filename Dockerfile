# The hosted delivery is the same binary, not a second codebase: this image builds
# `botest` and runs `botest serve --public`. The model is not baked in - it is 600 MB
# that changes on its own schedule - so it is fetched into a volume on first start and
# reused after that.
#
#   docker build -t botest .
#   docker run -p 8177:8177 -v botest-model:/models botest
#
# Texts are scored and dropped. Nothing is written to disk, nothing is logged beyond
# request lines, and the container needs no network once the model is in the volume.

FROM rust:1-slim-bookworm AS build
WORKDIR /src
# Release builds drop the ONNX placeholder feature: it pulls a C++ runtime for a path
# the shipped model does not use.
RUN apt-get update && apt-get install -y --no-install-recommends pkg-config libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY Cargo.toml Cargo.lock ./
COPY crates crates
COPY eval eval
RUN cargo build --release --locked -p botest --no-default-features --features candle

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --uid 10001 botest
COPY --from=build /src/target/release/botest /usr/local/bin/botest

# The model lives in a volume so a restart does not download it again.
ENV BOTEST_MODEL_DIR=/models/default
VOLUME /models
USER botest
EXPOSE 8177

# Fetch on first start if the volume is empty, then serve. `--public` binds 0.0.0.0,
# keeps the per-IP rate limit and caps a single request at 64 KB of text; behind a
# proxy add --trust-forwarded-for so the limit counts real clients rather than the
# proxy. A health check is at /health.
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s \
  CMD ["/usr/local/bin/botest", "model", "path"]
ENTRYPOINT ["/bin/sh", "-c", "botest model fetch --quiet || true; exec botest serve --public \"$@\"", "--"]
CMD ["--rate-limit", "60"]
