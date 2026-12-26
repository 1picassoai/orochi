FROM ubuntu:24.04 AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ make glslang-tools spirv-tools libvulkan-dev python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY shaders ./shaders
COPY src ./src

RUN make -j"$(nproc)" \
    CXXFLAGS="-O2 -ftree-vectorize -fno-rtti -std=c++17 -march=haswell -mavx2 -mfma -mf16c -ffunction-sections -fdata-sections -pthread -Wall -Wextra -Wno-missing-field-initializers"

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    MODEL_URL="https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
    OROCHI_CTX="32768" \
    OROCHI_PORT="8080"

RUN apt-get update && apt-get install -y --no-install-recommends \
    libvulkan1 mesa-vulkan-drivers ca-certificates curl aria2 openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /etc/vulkan/icd.d /workspace/models /run/sshd

RUN printf '{\n    "file_format_version" : "1.0.1",\n    "ICD": {\n        "library_path": "libGLX_nvidia.so.0",\n        "api_version" : "1.4.351"\n    }\n}\n' \
    > /etc/vulkan/icd.d/nvidia_icd.json

COPY --from=builder /src/build/orochi /usr/local/bin/orochi
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/orochi /usr/local/bin/entrypoint.sh

EXPOSE 8080
WORKDIR /workspace
CMD ["/usr/local/bin/entrypoint.sh"]
