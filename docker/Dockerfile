# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

ARG PYTORCH_BASE_IMAGE_ARG

# we use the PyTorch image as the base
FROM ${PYTORCH_BASE_IMAGE_ARG} AS base

# Path to the project
ARG DOCKER_PROJECT_PATH_ARG
ENV DOCKER_PROJECT_PATH=${DOCKER_PROJECT_PATH_ARG}

# Install git, which fetches RSL-RL and stores the code state of a run
RUN apt-get update && \
    apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/*

# Copy the project (files to exclude are defined in .dockerignore)
COPY --chown=ubuntu:ubuntu . ${DOCKER_PROJECT_PATH}

# Install the project with RSL-RL next to PyTorch, in the system environment of the base image
RUN pip install --no-cache-dir --break-system-packages -e ${DOCKER_PROJECT_PATH}

# Run as the user of the base image with uid 1000, which owns the mounted project on a single-user host
USER ubuntu

# make working directory as the project directory
# this is the default directory when the container is run
WORKDIR ${DOCKER_PROJECT_PATH}
