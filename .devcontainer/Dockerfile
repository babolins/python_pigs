FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

ARG DEBIAN_FRONTEND=noninteractive

# Fortran + C/C++ toolchains (build-essential provides gcc/g++/make),
# C++ editor/debug tooling, numerical libraries, build tools for
# f2py/meson and C++ extensions, and firewall tooling.
RUN apt-get update && apt-get install -y --no-install-recommends \
      gfortran build-essential cmake ninja-build pkg-config \
      clangd clang-format clang-tidy gdb ccache \
      libopenblas-dev liblapack-dev libhdf5-dev \
      iptables ipset dnsutils \
    && rm -rf /var/lib/apt/lists/*

# uv for Python env + package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Firewall script. The base image gives "vscode" passwordless sudo for everything,
# which would let the agent simply turn the firewall off. Remove that and allow
# sudo for the firewall script only. To add system packages later, edit this
# Dockerfile and rebuild rather than apt-installing from inside the container.
COPY init-firewall.sh /usr/local/bin/init-firewall.sh
RUN chmod 755 /usr/local/bin/init-firewall.sh \
 && rm -f /etc/sudoers.d/vscode \
 && echo "vscode ALL=(root) NOPASSWD: /usr/local/bin/init-firewall.sh" > /etc/sudoers.d/firewall \
 && chmod 0440 /etc/sudoers.d/firewall \
 && ! grep -rqsE 'NOPASSWD:[[:space:]]*ALL' /etc/sudoers /etc/sudoers.d

# Pre-create the Claude config dir so the named volume is owned by vscode
RUN mkdir -p /home/vscode/.claude && chown vscode:vscode /home/vscode/.claude
