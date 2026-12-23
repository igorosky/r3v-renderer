# Development image of r3v-renderer: everything ./test.sh needs (Rust with
# clippy, rustfmt and the wasm target, wasm-pack, Node.js, a C/C++ toolchain,
# python3 and the lavapipe software Vulkan driver). Built and used by
# docker/test.sh, see the README (Development, Docker).
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
# Node.js 24 is what CI runs the JS tests on (.github/workflows/ci.yml)
ARG NODE_VERSION=24.22.3
# The wasm-pack of web_app's build script (web_app/tools/build_r3v_renderer.sh)
ARG WASM_PACK_VERSION=0.15.0

# mesa-vulkan-drivers is pinned to the noble release version, as in CI:
# lavapipe from noble-updates (Mesa 25.2.8) segfaults inside the JIT compiled
# shader as soon as one dispatch has more than one point. The pin was still in
# the Ubuntu 24.04 archive on 2026-11-30 (noble/main).
# python3 and python3-dev are for the pyo3 build of the python group.
RUN apt-get update \
    && apt-get install -y --no-install-recommends --allow-downgrades \
        build-essential \
        ca-certificates \
        curl \
        git \
        libvulkan1 \
        mesa-vulkan-drivers=24.0.5-1ubuntu1 \
        pkg-config \
        python3 \
        python3-dev \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    arch=$(uname -m); \
    case "$arch" in x86_64) node_arch=x64 ;; aarch64) node_arch=arm64 ;; *) exit 1 ;; esac; \
    curl -sSfL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-${node_arch}.tar.xz" \
        | tar -xJ --strip-components=1 -C /usr/local; \
    node --version; npm --version

# Toolchain in /usr/local/rustup and the rustup proxies in /usr/local/cargo/bin.
# At run time CARGO_HOME is /cargo, the volume r3v-cargo (docker/test.sh).
ENV RUSTUP_HOME=/usr/local/rustup \
    PATH=/usr/local/cargo/bin:$PATH
RUN set -eux; \
    curl -sSfL https://sh.rustup.rs \
        | CARGO_HOME=/usr/local/cargo sh -s -- -y --no-modify-path --profile minimal \
            --default-toolchain stable -c clippy -c rustfmt -t wasm32-unknown-unknown; \
    chmod -R a+rX /usr/local/rustup /usr/local/cargo; \
    rustc --version

RUN set -eux; \
    arch=$(uname -m); \
    curl -sSfL "https://github.com/wasm-bindgen/wasm-pack/releases/download/v${WASM_PACK_VERSION}/wasm-pack-v${WASM_PACK_VERSION}-${arch}-unknown-linux-musl.tar.gz" \
        | tar -xz --strip-components=1 -C /usr/local/bin \
            "wasm-pack-v${WASM_PACK_VERSION}-${arch}-unknown-linux-musl/wasm-pack"; \
    wasm-pack --version

# Mount points of the volumes, writable for whichever user the container runs
# as (docker/test.sh runs it as the calling user). /src is the working tree.
RUN mkdir /cargo /target /src && chmod 777 /cargo /target

ENV CARGO_HOME=/cargo \
    CARGO_TARGET_DIR=/target \
    HOME=/tmp \
    XDG_CACHE_HOME=/cargo/cache \
    npm_config_cache=/cargo/npm-cache
WORKDIR /src
CMD ["bash"]
