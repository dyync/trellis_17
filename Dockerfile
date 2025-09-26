FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

# Set default CUDA architecture to 8.9 (RTX 4090)
ENV TORCH_CUDA_ARCH_LIST="8.9+PTX"

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    python3-pip \
    python3-dev \
    build-essential \
    wget \
    cmake \
    libgl1-mesa-glx \
    xvfb \
    libxml2-dev \
    zlib1g-dev \
    ninja-build \
    nano \
    vim \
    && rm -rf /var/lib/apt/lists/*

# Clone TRELLIS repository
RUN git clone --recurse-submodules https://github.com/microsoft/TRELLIS.git
WORKDIR /app/TRELLIS

# Create virtual environment
RUN python3 -m venv /app/venv
ENV PATH=/app/venv/bin:$PATH

# Upgrade pip
RUN pip install --upgrade pip

# Install PyTorch and basic dependencies
RUN pip install torch==2.4.0+cu118 torchvision==0.19.0+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

# Install TRELLIS dependencies
RUN pip install gradio==4.44.1
RUN pip install gradio-litmodel3d==0.0.1
RUN pip install imageio imageio-ffmpeg
RUN pip install easydict
RUN pip install rembg
RUN pip install onnxruntime-gpu
RUN pip install plyfile
RUN pip install trimesh[easy]
RUN pip install pyvista
RUN pip install pymeshfix
RUN pip install python-igraph
RUN pip install safetensors
RUN pip install ninja

# Install spconv for CUDA 11.8
RUN pip install spconv-cu118

# Install xformers
RUN pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu118

# Install flash-attention
RUN pip uninstall -y flash-attn && \
    MAX_JOBS=8 pip install flash-attn==2.3.6 --no-build-isolation

# Install nvdiffrast
RUN cd /app && \
    git clone https://github.com/NVlabs/nvdiffrast.git && \
    cd nvdiffrast && \
    pip install .

# Install additional CUDA dependencies
RUN apt-get update && apt-get install -y \
    cuda-toolkit-11-8 \
    libglm-dev \
    && rm -rf /var/lib/apt/lists/*

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install diff-gaussian-rasterization from mip-splatting
RUN cd /app && \
    git clone https://github.com/autonomousvision/mip-splatting.git && \
    cd mip-splatting/submodules/diff-gaussian-rasterization && \
    pip install -e .

# Install DISO
RUN cd /app && \
    git clone https://github.com/SarahWeiii/diso.git && \
    cd diso && \
    pip install -v .

# Install utils3d
RUN pip install git+https://github.com/EasternJournalist/utils3d.git#egg=utils3d

# Install Kaolin (try multiple sources)
RUN pip install kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu118.html || \
    pip install kaolin==0.16.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.0.0_cu118.html

# Set environment variables
ENV PYTHONPATH=/app/TRELLIS
ENV DISPLAY=:99

# Install TRELLIS package itself
RUN cd /app/TRELLIS && pip install -e .

# Modify app.py to use 0.0.0.0 for Docker
RUN sed -i 's/demo.launch()/demo.launch(server_name="0.0.0.0")/' /app/TRELLIS/app.py

# Expose port
EXPOSE 7860

# Simple command to run the application
CMD ["python", "/app/TRELLIS/app.py"]