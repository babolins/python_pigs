FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

ARG DEBIAN_FRONTEND=noninteractive

# Fortran + C/C++ toolchains (build-essential provides gcc/g++/make),
# C++ editor/debug tooling, numerical libraries, build tools for
# f2py/meson and C++ extensions, and firewall tooling.
# Third-party apt sources baked into the base image (e.g. Yarn) sometimes have
# expired signing keys, which makes apt-get update fail. We don't need them.
RUN grep -rl yarnpkg /etc/apt/sources.list.d/ 2>/dev/null | xargs -r rm -f \
 && apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ninja-build pkg-config \
      clang-format \
      clang-tidy \
      gdb \
      ccache \
      libopenblas-dev \
      liblapack-dev \
      gfortran \
      libhdf5-dev \
      cmake \
      iptables \
      ipset \
      bind9-dnsutils \
      curl \
    && rm -rf /var/lib/apt/lists/*

# uv for Python env + package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Firewall script. The base image gives "vscode" passwordless sudo for everything,
# which would let the agent simply turn the firewall off. Remove that and allow
# sudo for the firewall script only. To add system packages later, edit this
# Dockerfile and rebuild rather than apt-installing from inside the container.
# (Installed under its own name: the Claude Code dev container feature ships a
# different init-firewall.sh and would overwrite one at that path.)
COPY init-firewall.sh /usr/local/bin/sandbox-firewall.sh
RUN chmod 755 /usr/local/bin/sandbox-firewall.sh \
 && rm -f /etc/sudoers.d/vscode \
 && echo "vscode ALL=(root) NOPASSWD: /usr/local/bin/sandbox-firewall.sh" > /etc/sudoers.d/firewall \
 && chmod 0440 /etc/sudoers.d/firewall \
 && ! grep -rqsE 'NOPASSWD:[[:space:]]*ALL' /etc/sudoers /etc/sudoers.d

# Pre-create the Claude and Antigravity config dirs so the named volumes are owned by vscode
RUN mkdir -p /home/vscode/.claude /home/vscode/.gemini \
 && chown vscode:vscode /home/vscode/.claude /home/vscode/.gemini

# Claude Code and Antigravity CLI (agy) via their native installers (no Node needed).
# Installed at build time, before the firewall exists; to update them, rebuild the container.
USER vscode
RUN curl -fsSL https://claude.ai/install.sh | bash \
 && curl -fsSL https://antigravity.google/cli/install.sh | bash
ENV PATH="/home/vscode/.local/bin:${PATH}"
USER root

# Install xsimd
RUN curl -fsSL https://github.com/xtensor-stack/xsimd/archive/refs/tags/14.1.0.tar.gz \
      | tar xz -C /opt
ENV PIGS_XSIMD_INCLUDE_DIR=/opt/xsimd-14.1.0/include
