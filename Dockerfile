ARG BASE_IMAGE=nvidia/cuda:12.9.1-cudnn-devel-ubuntu22.04

FROM $BASE_IMAGE

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN apt update && apt install -y sudo

RUN useradd -g video --create-home --shell /bin/bash shantanu && \
		echo "shantanu ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/shantanu && \
		chmod 0400 /etc/sudoers.d/shantanu

USER shantanu
WORKDIR /home/shantanu

# Install Python 3.12 and essential packages
RUN sudo apt update && sudo DEBIAN_FRONTEND="noninteractive" TZ="Europe/Amsterdam" apt-get install -y tzdata

RUN sudo apt install --yes --no-install-recommends \
    software-properties-common \
    && sudo add-apt-repository ppa:deadsnakes/ppa \
    && sudo apt update && sudo apt install --yes --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    python3-pip \
    tmux nano wget curl zip unzip bzip2 htop \
    libx11-dev libxrender1 libxtst6 libxi6 libgl1-mesa-glx \
    && sudo ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && sudo ln -sf /usr/bin/python3.11 /usr/bin/python \
    && sudo apt-get clean && sudo rm -rf /var/lib/apt/lists/*

# RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12
# RUN echo "Python version check:" && python3 --version


RUN python3 -m pip install --upgrade pip setuptools wheel 

COPY requirements.txt /tmp/

RUN python3 -m pip install --no-cache-dir -r /tmp/requirements.txt

# Set environment variables for CUDA 12.9
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# For Visual layer, Fiftyone
EXPOSE 9990 5151

ENTRYPOINT /bin/bash
