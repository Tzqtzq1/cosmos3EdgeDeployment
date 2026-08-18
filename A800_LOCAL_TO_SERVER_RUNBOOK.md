# Cosmos3-Edge Policy-DROID：本机到 A800 服务器完整操作手册

> 目标：在本机完成代码与 Git 准备，把大文件放到持久化数据盘，在 A800 服务器上通过 NVIDIA 容器完成 TensorRT-Edge-LLM 编译、Policy ONNX 导出、TensorRT Engine 构建和推理验证。
>
> 文档基线：TensorRT-Edge-LLM commit `71dd1bae032e70771265917ec74d3ff4cad07a10`，官方文档更新时间 2026-08-12。
>
> 模型：`nvidia/Cosmos3-Edge-Policy-DROID`。

## 1. 先看最终目录和执行边界

本手册把工作拆成四个部分：

```text
本机
├── 编写项目代码和文档
├── 初始化项目 Git 仓库
├── 记录 TensorRT-Edge-LLM 版本
├── 可选：在 CPU 上提前导出 ONNX
└── 上传模型、ONNX 或测试图片

Git 远端
├── 保存代码、脚本、配置和文档
├── 保存 TensorRT-Edge-LLM submodule commit
└── 不保存模型、ONNX、Engine 和缓存

A800 宿主机
├── 挂载持久化数据盘
├── 从 Git 拉取项目
├── 拉取或使用平台预装的 NVIDIA 容器
└── 把项目目录和工作目录挂载进容器

NVIDIA 容器
├── 安装 TensorRT-Edge-LLM Python 工具
├── 生成 CuTe DSL Kernel Artifact
├── 编译 TensorRT-Edge-LLM C++ Runtime
├── 导出 Policy ONNX
├── 构建 TensorRT Engine
└── 推理、记录日志和性能数据
```

推荐服务器配置：

| 项目 | 推荐选择 |
|---|---|
| GPU | NVIDIA A800，单卡 |
| 宿主系统 | Ubuntu 22.04 LTS x86-64 |
| 容器 | `nvcr.io/nvidia/pytorch:25.12-py3` |
| CPU 内存 | 至少 32GB，推荐 64GB 以上 |
| 持久化磁盘 | 至少 150GB，推荐 200GB NVMe/SSD |
| Docker | 支持 NVIDIA Container Toolkit 和 `--gpus all` |

推荐容器已经包含 PyTorch、CUDA Toolkit 和 TensorRT。优先选择云平台已经缓存或预装该容器的镜像，避免在 A800 计费期间手动下载 TensorRT tar 包。

官方资料：

- [TensorRT Edge-LLM 安装说明](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/installation.html)
- [Cosmos3-Edge Policy 示例](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/vla/cosmos3.html)
- [TensorRT Edge-LLM 平台支持矩阵](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/getting_started/support-matrix.html)
- [Cosmos3-Edge-Policy-DROID 模型](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID)

## 2. 路径设计：任何机器上都不要写死个人目录

宿主机路径由环境变量决定；容器内部统一使用 `/workspace/project` 和 `/workspace/work`。容器内部路径固定没有问题，因为它们是可复现的接口，不依赖宿主机用户名。

### 2.1 本机变量

进入项目目录后执行：

```bash
cd "/replace/with/local/cosmos3EdgeDeployment"

export PROJECT_ROOT="$(pwd -P)"
export EDGELLM_SRC="$PROJECT_ROOT/TensorRT-Edge-LLM"
export LOCAL_MODEL_DIR="$PROJECT_ROOT/model"
export LOCAL_ONNX_DIR="$PROJECT_ROOT/.local/artifacts/onnx"
```

检查：

```bash
test -d "$EDGELLM_SRC"
test -d "$LOCAL_MODEL_DIR"
printf 'PROJECT_ROOT=%s\n' "$PROJECT_ROOT"
printf 'EDGELLM_SRC=%s\n' "$EDGELLM_SRC"
printf 'LOCAL_MODEL_DIR=%s\n' "$LOCAL_MODEL_DIR"
```

### 2.2 服务器宿主机变量

数据盘实际挂载点由云平台决定。不要直接照抄 `/data`，先通过第 6 节确认。

```bash
export DATA_MOUNT="/replace/with/persistent/data/mount"
export PROJECT_GIT_URL="git@github.com:YOUR_ACCOUNT/YOUR_REPOSITORY.git"

export PROJECT_ROOT="$DATA_MOUNT/repos/cosmos3EdgeDeployment"
export WORK_ROOT="$DATA_MOUNT/cosmos3-work"
export CONTAINER_IMAGE="nvcr.io/nvidia/pytorch:25.12-py3"
export CONTAINER_NAME="cosmos3-a800-dev"
```

验证变量不是空值：

```bash
: "${DATA_MOUNT:?DATA_MOUNT 未设置}"
: "${PROJECT_GIT_URL:?PROJECT_GIT_URL 未设置}"
: "${PROJECT_ROOT:?PROJECT_ROOT 未设置}"
: "${WORK_ROOT:?WORK_ROOT 未设置}"
```

### 2.3 容器内部变量

进入容器后执行：

```bash
export PROJECT_ROOT=/workspace/project
export WORK_ROOT=/workspace/work
export EDGELLM_SRC="$PROJECT_ROOT/TensorRT-Edge-LLM"
export HF_HOME="$WORK_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip"
export MODEL_DIR="$WORK_ROOT/models/Cosmos3-Edge-Policy-DROID"
export ONNX_DIR="$WORK_ROOT/artifacts/onnx/policy"
export ENGINE_DIR="$WORK_ROOT/artifacts/engines/a800-baseline"
export BUILD_DIR="$WORK_ROOT/build/edgellm-a800"
export RUNS_DIR="$WORK_ROOT/runs"

mkdir -p \
  "$HF_HOME" \
  "$PIP_CACHE_DIR" \
  "$MODEL_DIR" \
  "$ONNX_DIR" \
  "$ENGINE_DIR" \
  "$BUILD_DIR" \
  "$RUNS_DIR"
```

## 3. 本机操作：先整理项目，再租 A800

### 3.1 检查当前项目状态

```bash
cd "/replace/with/local/cosmos3EdgeDeployment"

pwd
find . -maxdepth 2 -type d -print | sort
git -C TensorRT-Edge-LLM status --short --branch
git -C TensorRT-Edge-LLM rev-parse HEAD
git -C TensorRT-Edge-LLM remote -v
```

为什么先检查：

- 项目根目录和第三方源码可能是两个不同的 Git 仓库。
- TensorRT-Edge-LLM 如果存在本地修改，只记录 submodule commit 不能保存这些修改。
- 必须先保存 diff，之后才能安全地初始化父项目 Git。

### 3.2 保存 TensorRT-Edge-LLM 的本地修改

如果下面命令有输出，说明第三方源码被修改过：

```bash
git -C TensorRT-Edge-LLM status --short
```

先把修改保存成 patch：

```bash
mkdir -p patches

git -C TensorRT-Edge-LLM diff --binary \
  > patches/tensorrt-edge-llm-local.patch

git -C TensorRT-Edge-LLM diff --stat
ls -lh patches/tensorrt-edge-llm-local.patch
```

说明：

- patch 文件可以提交到父项目 Git。
- 模型、ONNX 和 Engine 不能提交 Git。
- 如果本地修改是长期功能，最佳方案是 fork TensorRT-Edge-LLM，并把修改提交到自己的 fork；patch 更适合临时实验。

### 3.3 先写 `.gitignore`，再初始化 Git

项目当前包含大模型目录时，必须先创建 `.gitignore`，防止误执行 `git add .` 后把数 GB 权重加入 Git。

在项目根目录创建 `.gitignore`，内容如下：

```gitignore
# Python
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/

# Local models and Hugging Face cache
/model/
/models/
/.cache/
/.local/

# TensorRT / ONNX artifacts
*.onnx
*.onnx.data
*.engine
*.plan
*.timing

# Build and profiling artifacts
/build/
cmake-build-*/
*.nsys-rep
*.ncu-rep

# Runtime logs and output
/runs/
/logs/
/outputs/

# Secrets
.env
*.token
```

如果父项目还不是 Git 仓库：

```bash
git init -b main
git status --short
```

现在确认大文件目录被忽略：

```bash
git check-ignore -v model
```

### 3.4 把 TensorRT-Edge-LLM 作为 submodule 管理

#### 情况 A：项目中还没有 TensorRT-Edge-LLM

```bash
git submodule add \
  https://github.com/NVIDIA/TensorRT-Edge-LLM.git \
  TensorRT-Edge-LLM

git -C TensorRT-Edge-LLM checkout \
  71dd1bae032e70771265917ec74d3ff4cad07a10
```

#### 情况 B：已经存在独立 clone 的 TensorRT-Edge-LLM

先确认远端正确：

```bash
git -C TensorRT-Edge-LLM remote get-url origin
git -C TensorRT-Edge-LLM rev-parse HEAD
```

然后将已有 checkout 注册为 submodule：

```bash
git submodule add --force \
  https://github.com/NVIDIA/TensorRT-Edge-LLM.git \
  TensorRT-Edge-LLM
```

检查父项目记录的是 gitlink，而不是第三方仓库的全部文件：

```bash
git status --short
git submodule status
git ls-files --stage TensorRT-Edge-LLM
```

`git ls-files --stage` 输出模式应为 `160000`。这表示父仓库只记录第三方仓库的 commit。

### 3.5 记录依赖版本

```bash
mkdir -p versions

git -C TensorRT-Edge-LLM rev-parse HEAD \
  > versions/tensorrt-edge-llm.commit

printf '%s\n' 'nvcr.io/nvidia/pytorch:25.12-py3' \
  > versions/container-image.txt

sed -n '1,5p' versions/tensorrt-edge-llm.commit
cat versions/container-image.txt
```

为什么记录：

- `main` 分支会变化，commit 才是可复现版本。
- ONNX exporter、Plugin 和 Runtime 必须使用兼容的代码版本。
- 容器 tag 决定 CUDA、PyTorch 和 TensorRT 版本。

### 3.6 第一次提交并推送 Git

先确认模型没有进入暂存区：

```bash
git status --short
git status --ignored --short | head -100
```

只添加代码、文档、配置和 patch：

```bash
git add \
  .gitignore \
  .gitmodules \
  TensorRT-Edge-LLM \
  versions \
  patches \
  '*.md'

git diff --cached --stat
git diff --cached --check
```

确认没有模型或 ONNX 后提交：

```bash
git commit -m "docs: add reproducible Cosmos3 A800 deployment workflow"
```

配置远端并推送：

```bash
git remote add origin "$PROJECT_GIT_URL"
git push -u origin main
```

如果 `origin` 已存在：

```bash
git remote -v
git push -u origin main
```

### 3.7 可选：本机提前导出 ONNX

官方流程中，Policy ONNX 导出运行在 CPU。只有量化、Engine 构建和 GPU 推理必须占用 GPU。

本机建议至少有 32GB 内存。先安装基础 exporter：

```bash
cd "$PROJECT_ROOT"

python3 -m venv .venv
source .venv/bin/activate

python3 -m pip install --upgrade pip
python3 -m pip install -e "$EDGELLM_SRC"
```

导出：

```bash
mkdir -p "$LOCAL_ONNX_DIR"

/usr/bin/time -v \
  tensorrt-edgellm-export \
    "$LOCAL_MODEL_DIR" \
    "$LOCAL_ONNX_DIR" \
    --task policy \
  2>&1 | tee "$PROJECT_ROOT/export-policy-local.log"
```

检查输出：

```bash
find "$LOCAL_ONNX_DIR" \
  -maxdepth 3 -type f \
  -printf '%P\t%s bytes\n' | sort
```

预期至少包含 Policy 的主要组件目录：

```text
und_prefill/
gen/
vae_encoder/
text_tokenizer/
```

如果本机内存不足，可以跳过本节，在服务器容器内导出。

## 4. 本机到服务器的数据传输

Git 只传代码。模型、ONNX、测试图片通过 `rsync`、对象存储或服务器直接下载处理。

### 4.1 设置 SSH 变量

```bash
export SERVER_SSH="USER@SERVER_IP_OR_HOST"
export REMOTE_DATA_MOUNT="/replace/with/server/persistent/data/mount"
export REMOTE_WORK_ROOT="$REMOTE_DATA_MOUNT/cosmos3-work"
```

如果 SSH 不是 22 端口：

```bash
export SSH_PORT="22"
export RSYNC_RSH="ssh -p $SSH_PORT"
```

### 4.2 上传本地模型

先在服务器创建目录：

```bash
ssh "$SERVER_SSH" \
  "mkdir -p '$REMOTE_WORK_ROOT/models/Cosmos3-Edge-Policy-DROID'"
```

上传并支持断点续传：

```bash
rsync -ahP --partial \
  "$LOCAL_MODEL_DIR/" \
  "$SERVER_SSH:$REMOTE_WORK_ROOT/models/Cosmos3-Edge-Policy-DROID/"
```

上传后比较大小：

```bash
du -sh "$LOCAL_MODEL_DIR"

ssh "$SERVER_SSH" \
  "du -sh '$REMOTE_WORK_ROOT/models/Cosmos3-Edge-Policy-DROID'"
```

### 4.3 上传本机已经导出的 ONNX

```bash
ssh "$SERVER_SSH" \
  "mkdir -p '$REMOTE_WORK_ROOT/artifacts/onnx/policy'"

rsync -ahP --partial \
  "$LOCAL_ONNX_DIR/" \
  "$SERVER_SSH:$REMOTE_WORK_ROOT/artifacts/onnx/policy/"
```

注意：ONNX 导出可能把权重存成 external data。必须同步整个目录，不能只复制 `model.onnx`。

### 4.4 上传测试图片

```bash
ssh "$SERVER_SSH" \
  "mkdir -p '$REMOTE_WORK_ROOT/inputs'"

export LOCAL_INPUT_IMAGE="/replace/with/local/observation.png"

rsync -ahP \
  "$LOCAL_INPUT_IMAGE" \
  "$SERVER_SSH:$REMOTE_WORK_ROOT/inputs/observation.png"
```

## 5. 服务器镜像选择

在云平台创建 A800 实例时按以下优先级选择：

1. 平台预装 `nvcr.io/nvidia/pytorch:25.12-py3` 的镜像。
2. Ubuntu 22.04 + 较新 NVIDIA 驱动 + Docker + NVIDIA Container Toolkit。
3. 平台提供的 Ubuntu 22.04/24.04、CUDA 12.x/13.x、TensorRT 10.x 开发镜像。
4. 最后才选择纯 Ubuntu 后手动安装 CUDA 和 TensorRT。

不要选择：

- Windows。
- 只有 Python TensorRT wheel、没有 C++ header/library 的环境。
- 不支持 Docker GPU Passthrough 的镜像。
- 临时系统盘很小且没有持久化盘的实例。

使用容器时，宿主机最关键的是 NVIDIA 驱动和 NVIDIA Container Toolkit。容器负责固定 CUDA Toolkit、PyTorch 和 TensorRT 用户态版本。

## 6. 服务器数据盘挂载

本节分两种情况。优先使用云平台已经挂载好的数据盘。

### 6.1 只读检查磁盘，禁止先格式化

```bash
lsblk -o NAME,SIZE,FSTYPE,LABEL,UUID,MOUNTPOINTS,MODEL
df -hT
findmnt
```

先判断：

- 哪个是系统盘。
- 哪个是数据盘。
- 数据盘是否已有文件系统。
- 云平台是否已经自动挂载。
- 挂载目录是不是实例释放后仍保留。

### 6.2 情况 A：云平台已经挂载数据盘

假设平台控制台显示持久化路径后，将下面字符串替换为真实路径：

```bash
export DATA_MOUNT="/replace/with/already/mounted/data/path"

findmnt "$DATA_MOUNT"
df -hT "$DATA_MOUNT"
touch "$DATA_MOUNT/.cosmos3-write-test"
rm "$DATA_MOUNT/.cosmos3-write-test"
```

写入测试成功后创建目录：

```bash
mkdir -p \
  "$DATA_MOUNT/repos" \
  "$DATA_MOUNT/cosmos3-work"
```

### 6.3 情况 B：数据盘已格式化但尚未挂载

先设置明确设备和挂载点：

```bash
export DATA_DEVICE="/dev/replace_with_existing_filesystem_device"
export DATA_MOUNT="/replace/with/data/mount"
```

再次检查，确认 `FSTYPE` 非空：

```bash
lsblk -f "$DATA_DEVICE"
sudo blkid "$DATA_DEVICE"
```

挂载：

```bash
sudo mkdir -p "$DATA_MOUNT"
sudo mount "$DATA_DEVICE" "$DATA_MOUNT"
sudo chown "$(id -u):$(id -g)" "$DATA_MOUNT"

findmnt "$DATA_MOUNT"
df -hT "$DATA_MOUNT"
```

需要开机自动挂载时，先获取 UUID：

```bash
sudo blkid -s UUID -o value "$DATA_DEVICE"
```

然后使用 `sudoedit /etc/fstab` 增加一行，手动替换 UUID、挂载点和文件系统类型：

```fstab
UUID=<FILESYSTEM_UUID> <MOUNT_POINT> ext4 defaults,nofail 0 2
```

验证配置：

```bash
sudo mount -a
findmnt "$DATA_MOUNT"
```

### 6.4 情况 C：全新空盘且没有文件系统

> **危险：格式化会清空目标设备。只有在云平台明确确认它是全新的空数据盘后才能执行。不要把系统盘、已有数据盘或不确定的设备传给 `mkfs`。**

先确认设备无文件系统、无挂载点、不是系统盘：

```bash
export DATA_DEVICE="/dev/replace_with_new_empty_data_device"
export DATA_MOUNT="/replace/with/data/mount"

lsblk -o NAME,SIZE,FSTYPE,UUID,MOUNTPOINTS,MODEL "$DATA_DEVICE"
findmnt --source "$DATA_DEVICE" || true
```

确认无误后才格式化：

```bash
sudo mkfs.ext4 -L cosmos3-data "$DATA_DEVICE"
sudo mkdir -p "$DATA_MOUNT"
sudo mount "$DATA_DEVICE" "$DATA_MOUNT"
sudo chown "$(id -u):$(id -g)" "$DATA_MOUNT"

findmnt "$DATA_MOUNT"
df -hT "$DATA_MOUNT"
```

按照上一节使用 UUID 写入 `/etc/fstab`。

## 7. 服务器 Git 操作

### 7.1 设置变量

```bash
export DATA_MOUNT="/replace/with/persistent/data/mount"
export PROJECT_GIT_URL="git@github.com:YOUR_ACCOUNT/YOUR_REPOSITORY.git"
export PROJECT_ROOT="$DATA_MOUNT/repos/cosmos3EdgeDeployment"
export WORK_ROOT="$DATA_MOUNT/cosmos3-work"

mkdir -p "$DATA_MOUNT/repos" "$WORK_ROOT"
```

### 7.2 第一次 clone

```bash
git clone --recurse-submodules \
  "$PROJECT_GIT_URL" \
  "$PROJECT_ROOT"
```

确认版本：

```bash
cd "$PROJECT_ROOT"
git status --short --branch
git rev-parse HEAD
git submodule status
git -C TensorRT-Edge-LLM rev-parse HEAD
```

### 7.3 已经 clone 时更新

```bash
cd "$PROJECT_ROOT"

git status --short
git pull --ff-only
git submodule sync --recursive
git submodule update --init --recursive
```

如果服务器本地有未提交修改，不要强行 pull。先执行：

```bash
git status
git diff
```

然后决定提交、保存 patch，或回到本机处理。

### 7.4 可选：应用 TensorRT-Edge-LLM 本地 patch

只有 patch 非空且这些修改确实需要时才执行：

```bash
export EDGELLM_SRC="$PROJECT_ROOT/TensorRT-Edge-LLM"
export EDGELLM_PATCH="$PROJECT_ROOT/patches/tensorrt-edge-llm-local.patch"

if [[ -s "$EDGELLM_PATCH" ]]; then
  git -C "$EDGELLM_SRC" apply --check "$EDGELLM_PATCH"
  git -C "$EDGELLM_SRC" apply "$EDGELLM_PATCH"
fi

git -C "$EDGELLM_SRC" status --short
```

如果 `apply --check` 失败，先停下来检查 patch 与 submodule commit 是否匹配，不要使用 `--reject` 强行应用。

## 8. 服务器 Docker 和 GPU 验证

### 8.1 宿主机检查

```bash
uname -a
lsb_release -a
nvidia-smi
docker --version
docker info | sed -n '1,80p'
```

重点确认：

- `nvidia-smi` 能看到 A800。
- A800 空闲显存符合预期。
- Docker Server 正常。
- NVIDIA Container Toolkit 已安装。

### 8.2 拉取容器

```bash
export CONTAINER_IMAGE="nvcr.io/nvidia/pytorch:25.12-py3"

docker pull "$CONTAINER_IMAGE"
docker image inspect "$CONTAINER_IMAGE" \
  --format '{{.Id}} {{index .RepoDigests 0}}'
```

如果平台已经缓存镜像，`docker pull` 会很快完成。

如果 NGC 要求登录：

```bash
docker login nvcr.io
```

用户名通常使用 `$oauthtoken`，密码使用 NGC API Key。不要把 API Key 写入 Git、`.env` 或文档。

### 8.3 验证容器能访问 A800

```bash
docker run --rm --gpus all \
  "$CONTAINER_IMAGE" \
  nvidia-smi
```

这一步失败时不要继续安装 Python 包。先解决宿主机驱动和 NVIDIA Container Toolkit。

## 9. Docker 挂载操作

这里使用 bind mount：

```text
宿主机项目代码       → /workspace/project
宿主机持久化工作目录 → /workspace/work
```

项目代码和大文件分开：

- `/workspace/project`：Git 代码、文档、脚本、submodule。
- `/workspace/work`：模型、缓存、ONNX、Engine、编译目录、日志。

### 9.1 创建宿主机工作目录

```bash
export DATA_MOUNT="/replace/with/persistent/data/mount"
export PROJECT_ROOT="$DATA_MOUNT/repos/cosmos3EdgeDeployment"
export WORK_ROOT="$DATA_MOUNT/cosmos3-work"
export CONTAINER_IMAGE="nvcr.io/nvidia/pytorch:25.12-py3"
export CONTAINER_NAME="cosmos3-a800-dev"

mkdir -p \
  "$WORK_ROOT/cache/huggingface" \
  "$WORK_ROOT/cache/pip" \
  "$WORK_ROOT/models/Cosmos3-Edge-Policy-DROID" \
  "$WORK_ROOT/artifacts/onnx/policy" \
  "$WORK_ROOT/artifacts/engines/a800-baseline" \
  "$WORK_ROOT/build/edgellm-a800" \
  "$WORK_ROOT/inputs" \
  "$WORK_ROOT/runs"
```

检查真实路径：

```bash
realpath "$PROJECT_ROOT"
realpath "$WORK_ROOT"
df -hT "$WORK_ROOT"
```

### 9.2 第一次创建容器

```bash
docker run --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --name "$CONTAINER_NAME" \
  -e HF_HOME=/workspace/work/cache/huggingface \
  -e PIP_CACHE_DIR=/workspace/work/cache/pip \
  -v "$PROJECT_ROOT:/workspace/project" \
  -v "$WORK_ROOT:/workspace/work" \
  -w /workspace/project \
  -it \
  "$CONTAINER_IMAGE" \
  bash
```

这里故意不使用 `--rm`：同一台服务器重启容器时，不需要重新安装容器内软件。

### 9.3 退出后再次进入容器

查看状态：

```bash
docker ps -a --filter "name=$CONTAINER_NAME"
```

启动并进入：

```bash
docker start -ai "$CONTAINER_NAME"
```

容器已经运行时：

```bash
docker exec -it "$CONTAINER_NAME" bash
```

### 9.4 容器被删除后的恢复

重新执行 9.2 即可。由于项目和工作目录在持久化盘上，以下数据仍然存在：

- 模型。
- Hugging Face/Pip 缓存。
- ONNX。
- Engine。
- CMake build。
- 日志和性能报告。

容器内单独安装但没有写入挂载目录的软件会丢失，因此第一次环境完成后最好制作云平台系统镜像或 Docker 自定义镜像。

## 10. 容器内部环境初始化

以下命令都在容器里执行。

### 10.1 设置变量

```bash
export PROJECT_ROOT=/workspace/project
export WORK_ROOT=/workspace/work
export EDGELLM_SRC="$PROJECT_ROOT/TensorRT-Edge-LLM"
export HF_HOME="$WORK_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$WORK_ROOT/cache/pip"
export MODEL_DIR="$WORK_ROOT/models/Cosmos3-Edge-Policy-DROID"
export ONNX_DIR="$WORK_ROOT/artifacts/onnx/policy"
export ENGINE_DIR="$WORK_ROOT/artifacts/engines/a800-baseline"
export BUILD_DIR="$WORK_ROOT/build/edgellm-a800"
export RUNS_DIR="$WORK_ROOT/runs"
export TRT_PACKAGE_DIR=/usr

mkdir -p \
  "$HF_HOME" \
  "$PIP_CACHE_DIR" \
  "$MODEL_DIR" \
  "$ONNX_DIR" \
  "$ENGINE_DIR" \
  "$BUILD_DIR" \
  "$RUNS_DIR"
```

### 10.2 验证 CUDA、PyTorch 和 TensorRT

```bash
nvidia-smi
nvcc --version
ldconfig -p | grep nvinfer

python3 - <<'PY'
import torch
import tensorrt as trt

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("compute capability:", torch.cuda.get_device_capability(0))
print("TensorRT:", trt.__version__)
PY
```

预期 A800 Compute Capability 为 `(8, 0)`，后续 Artifact Tag 为 `sm_80`。不要手工猜测，使用代码获取：

```bash
export GPU_SM="$(python3 -c 'import torch; m,n=torch.cuda.get_device_capability(0); print(f"sm_{m}{n}")')"

export CUDA_CTK_VERSION="$(
  nvcc --version |
  sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p'
)"

printf 'GPU_SM=%s\n' "$GPU_SM"
printf 'CUDA_CTK_VERSION=%s\n' "$CUDA_CTK_VERSION"
```

### 10.3 安装系统构建工具

```bash
apt-get update
apt-get install -y \
  build-essential \
  cmake \
  ninja-build \
  ccache \
  git \
  rsync \
  time
```

### 10.4 安装 TensorRT-Edge-LLM Python 包

```bash
cd "$EDGELLM_SRC"

git submodule update --init --recursive
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[tools]"
```

为什么只用这一条：

```bash
python3 -m pip install -e ".[tools]"
```

`.[tools]` 已经包含基础项目和 tools 额外依赖，适合后续做量化、LoRA 合并等工具操作。只做普通 ONNX 导出时，`python3 -m pip install -e .` 就够了。

验证：

```bash
tensorrt-edgellm-export --help
tensorrt-edgellm-quantize --help
python3 -m pip check
```

## 11. 模型准备

### 11.1 情况 A：模型已经从本机上传

```bash
find "$MODEL_DIR" -maxdepth 2 -type f | head -50
du -sh "$MODEL_DIR"
test -f "$MODEL_DIR/config.json"
test -f "$MODEL_DIR/transformer/config.json"
```

### 11.2 情况 B：在服务器上从 Hugging Face 下载

使用当前的 `hf` CLI，不要使用已废弃的 `huggingface-cli`。

登录：

```bash
hf auth login
hf auth whoami
```

先查看预计下载内容：

```bash
hf download \
  nvidia/Cosmos3-Edge-Policy-DROID \
  --local-dir "$MODEL_DIR" \
  --dry-run
```

确认后下载：

```bash
hf download \
  nvidia/Cosmos3-Edge-Policy-DROID \
  --local-dir "$MODEL_DIR" \
  --max-workers 8
```

验证缓存和文件：

```bash
hf cache verify \
  nvidia/Cosmos3-Edge-Policy-DROID \
  --local-dir "$MODEL_DIR"

du -sh "$MODEL_DIR"
```

如果云平台支持先开便宜 CPU 实例并挂载同一数据盘，应在 CPU 实例上完成下载，再切换到 A800。

## 12. 创建实验记录目录

```bash
export RUN_ID="$(date +%Y%m%d-%H%M%S)_a800_baseline"
export RUN_DIR="$RUNS_DIR/$RUN_ID"

mkdir -p "$RUN_DIR"/{env,logs,outputs,metrics,profiles}
```

记录代码和环境：

```bash
git -C "$PROJECT_ROOT" rev-parse HEAD \
  | tee "$RUN_DIR/env/project.commit.txt"

git -C "$EDGELLM_SRC" rev-parse HEAD \
  | tee "$RUN_DIR/env/tensorrt-edge-llm.commit.txt"

git -C "$EDGELLM_SRC" status --short \
  | tee "$RUN_DIR/env/tensorrt-edge-llm.status.txt"

uname -a | tee "$RUN_DIR/env/uname.txt"
cat /etc/os-release | tee "$RUN_DIR/env/os-release.txt"
nvcc --version | tee "$RUN_DIR/env/nvcc.txt"
nvidia-smi -q | tee "$RUN_DIR/env/nvidia-smi-q.txt"

python3 - <<'PY' | tee "$RUN_DIR/env/python-stack.txt"
import platform
import torch
import tensorrt as trt

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("TensorRT:", trt.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("Compute Capability:", torch.cuda.get_device_capability(0))
PY
```

## 13. 生成 A800 的 CuTe DSL Artifact

从源码 checkout 构建时，`cpp/kernels/cuteDSLArtifact` 可能为空。CMake 配置前必须为当前 GPU 生成匹配 Artifact。

### 13.1 计算目标架构

```bash
export GPU_SM="$(python3 -c 'import torch; m,n=torch.cuda.get_device_capability(0); print(f"sm_{m}{n}")')"

printf 'CuTe DSL target: %s\n' "$GPU_SM"
```

### 13.2 检查已有 Artifact

```bash
export CUTE_ARTIFACT_DIR="$EDGELLM_SRC/cpp/kernels/cuteDSLArtifact/x86_64/$GPU_SM"

find "$EDGELLM_SRC/cpp/kernels/cuteDSLArtifact" \
  -maxdepth 3 -type f 2>/dev/null | head -50

test -f "$CUTE_ARTIFACT_DIR/metadata.json" && \
  echo "CuTe DSL artifact already exists"
```

### 13.3 缺失时生成

当前 checkout 的脚本默认要求 `nvidia-cutlass-dsl==4.6.1`：

```bash
cd "$EDGELLM_SRC"

python3 -m pip install 'nvidia-cutlass-dsl==4.6.1'

if [[ ! -f "$CUTE_ARTIFACT_DIR/metadata.json" ]]; then
  /usr/bin/time -v \
    python3 kernelSrcs/build_cutedsl.py \
      --gpu_arch "$GPU_SM" \
    2>&1 | tee "$RUN_DIR/logs/build-cutedsl.log"
fi
```

验证：

```bash
test -f "$CUTE_ARTIFACT_DIR/metadata.json"
test -f "$CUTE_ARTIFACT_DIR/libcutedsl_x86_64.a"
find "$CUTE_ARTIFACT_DIR" -maxdepth 2 -type f -printf '%P\n' | sort
```

这个目录位于持久化项目 checkout 中。只要不删除它，下一次租同架构服务器就不必重新生成。

## 14. 编译 TensorRT-Edge-LLM C++ Runtime

### 14.1 设置构建变量

```bash
export TRT_PACKAGE_DIR=/usr
export BUILD_JOBS="${BUILD_JOBS:-8}"
export GPU_SM="$(python3 -c 'import torch; m,n=torch.cuda.get_device_capability(0); print(f"sm_{m}{n}")')"
export CUDA_CTK_VERSION="$(
  nvcc --version |
  sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p'
)"

printf 'TRT_PACKAGE_DIR=%s\n' "$TRT_PACKAGE_DIR"
printf 'CUDA_CTK_VERSION=%s\n' "$CUDA_CTK_VERSION"
printf 'GPU_SM=%s\n' "$GPU_SM"
printf 'BUILD_DIR=%s\n' "$BUILD_DIR"
```

### 14.2 配置 CMake

```bash
cmake -S "$EDGELLM_SRC" -B "$BUILD_DIR" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" \
  -DCUDA_CTK_VERSION="$CUDA_CTK_VERSION" \
  -DCUTE_DSL_ARTIFACT_TAG="$GPU_SM" \
  -DENABLE_CUTE_DSL=ALL \
  -DBUILD_EXPERIMENTAL_MODELS=ON \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  2>&1 | tee "$RUN_DIR/logs/cmake-configure.log"
```

参数作用：

| 参数 | 原因 |
|---|---|
| `Release` | 使用优化编译，避免 Debug 性能失真 |
| `TRT_PACKAGE_DIR` | 指定 TensorRT C++ header 和 library 根目录 |
| `CUDA_CTK_VERSION` | 与容器中的 `nvcc` 对齐 |
| `CUTE_DSL_ARTIFACT_TAG` | 选择 A800 对应的 `sm_80` Artifact |
| `ENABLE_CUTE_DSL=ALL` | 链接所需 CuTe DSL Kernel 组 |
| `BUILD_EXPERIMENTAL_MODELS=ON` | 构建 Cosmos3 Policy 示例 |
| `ccache` | 保存重复 C++/CUDA 编译缓存 |

### 14.3 编译

```bash
/usr/bin/time -v \
  cmake --build "$BUILD_DIR" \
    --parallel "$BUILD_JOBS" \
  2>&1 | tee "$RUN_DIR/logs/cmake-build.log"
```

如果内存不足或构建进程被杀：

```bash
export BUILD_JOBS=4
cmake --build "$BUILD_DIR" --parallel "$BUILD_JOBS"
```

### 14.4 验证 Cosmos3 可执行文件

```bash
export POLICY_BUILD_BIN="$BUILD_DIR/experimental_models/cosmos3/examples/cosmos3_policy_build"
export POLICY_INFER_BIN="$BUILD_DIR/experimental_models/cosmos3/examples/cosmos3_policy_inference"

test -x "$POLICY_BUILD_BIN"
test -x "$POLICY_INFER_BIN"

"$POLICY_BUILD_BIN" --help
"$POLICY_INFER_BIN" --help
```

## 15. 导出 Cosmos3 Policy ONNX

如果第 3.7 节已经在本机完成并上传，可以跳过导出，直接执行第 16 节。

### 15.1 确认模型和输出目录

```bash
test -f "$MODEL_DIR/config.json"
test -f "$MODEL_DIR/transformer/config.json"

mkdir -p "$ONNX_DIR"
du -sh "$MODEL_DIR"
df -hT "$ONNX_DIR"
```

### 15.2 导出

```bash
/usr/bin/time -v \
  tensorrt-edgellm-export \
    "$MODEL_DIR" \
    "$ONNX_DIR" \
    --task policy \
  2>&1 | tee "$RUN_DIR/logs/export-policy.log"
```

这一步导出：

```text
Checkpoint
   ├── VAE Encoder   → ONNX
   ├── UND Prefill   → ONNX
   └── GEN           → ONNX
```

`GEN` 是单次扩散去噪前向图。运行时会在多个 denoise timestep 上重复调用对应 Engine。

### 15.3 验证导出结果

```bash
find "$ONNX_DIR" \
  -maxdepth 3 -type f \
  -printf '%P\t%s bytes\n' \
  | sort \
  | tee "$RUN_DIR/metrics/onnx-files.txt"

test -f "$ONNX_DIR/und_prefill/model.onnx"
test -f "$ONNX_DIR/gen/model.onnx"
test -f "$ONNX_DIR/vae_encoder/model.onnx"
```

检查日志错误：

```bash
grep -Ei 'error|failed|exception|traceback' \
  "$RUN_DIR/logs/export-policy.log" || true
```

## 16. 构建 TensorRT Policy Engine

### 16.1 设置动态库路径

NGC 容器通常已经配置系统动态库路径。仍然先确认：

```bash
ldconfig -p | grep -E 'libnvinfer|libnvonnxparser'
```

如果使用 `/usr/local/TensorRT-10.x.x` tar 包，改为：

```bash
export TRT_PACKAGE_DIR="/replace/with/TensorRT-package-directory"
export LD_LIBRARY_PATH="$TRT_PACKAGE_DIR/lib:${LD_LIBRARY_PATH:-}"
```

### 16.2 构建全部 Policy Engine

```bash
mkdir -p "$ENGINE_DIR"

/usr/bin/time -v \
  "$POLICY_BUILD_BIN" \
    --onnxDir "$ONNX_DIR" \
    --engineDir "$ENGINE_DIR" \
  2>&1 | tee "$RUN_DIR/logs/build-policy-engines.log"
```

需要 batch 大于 1 时才增加。先设置明确数值：

```bash
export MAX_BATCH_SIZE="2"

"$POLICY_BUILD_BIN" \
  --onnxDir "$ONNX_DIR" \
  --engineDir "$ENGINE_DIR" \
  --maxBatchSize "$MAX_BATCH_SIZE"
```

第一版基线建议保持 batch 1，减少显存和动态 Shape 干扰。

### 16.3 验证 Engine

```bash
find "$ENGINE_DIR" \
  -maxdepth 3 -type f \
  -printf '%P\t%s bytes\n' \
  | sort \
  | tee "$RUN_DIR/metrics/engine-files.txt"

du -sh "$ENGINE_DIR" \
  | tee "$RUN_DIR/metrics/engine-size.txt"

grep -Ei 'error|failed|exception' \
  "$RUN_DIR/logs/build-policy-engines.log" || true
```

Engine 构建会进行 TensorRT 图优化、算子融合、Kernel/Tactic 选择、显存规划和 Engine 序列化。Engine 应保存在持久化盘，但不提交 Git。

## 17. 运行 Cosmos3 Policy

### 17.1 准备输入

```bash
export INPUT_IMAGE="$WORK_ROOT/inputs/observation.png"
export OUTPUT_JSON="$RUN_DIR/outputs/action.json"
export POLICY_PROMPT="Pick up the banana and place it in the bowl."

test -f "$INPUT_IMAGE"
```

### 17.2 第一次正确性推理

```bash
/usr/bin/time -v \
  "$POLICY_INFER_BIN" \
    --engineDir "$ENGINE_DIR" \
    --image "$INPUT_IMAGE" \
    --prompt "$POLICY_PROMPT" \
    --seed 0 \
    --output "$OUTPUT_JSON" \
  2>&1 | tee "$RUN_DIR/logs/policy-inference.log"
```

查看输出：

```bash
python3 -m json.tool "$OUTPUT_JSON" \
  | tee "$RUN_DIR/outputs/action.pretty.json"
```

重点检查：

- 输出存在。
- `all values finite` 或对应字段为真。
- Action Shape 为 `[batch, chunk, action_dimension]`。
- DROID Action Dimension 符合模型定义。
- 相同 seed 和输入能否得到稳定结果。

### 17.3 视频帧输入

```bash
export VIDEO_FRAMES="$WORK_ROOT/inputs/frame_00.png,$WORK_ROOT/inputs/frame_01.png,$WORK_ROOT/inputs/frame_02.png"

"$POLICY_INFER_BIN" \
  --engineDir "$ENGINE_DIR" \
  --video "$VIDEO_FRAMES" \
  --prompt "$POLICY_PROMPT" \
  --seed 0 \
  --output "$RUN_DIR/outputs/action-video.json"
```

当前 Policy 使用最近一帧作为条件。仍应保留完整输入顺序，方便以后版本比较。

## 18. 性能记录

### 18.1 GPU 监控

打开服务器第二个终端，在宿主机执行：

```bash
export DATA_MOUNT="/replace/with/persistent/data/mount"
export WORK_ROOT="$DATA_MOUNT/cosmos3-work"
export RUN_ID="replace_with_current_run_id"

nvidia-smi dmon \
  -s pucvmet \
  -d 1 \
  -o DT \
  > "$WORK_ROOT/runs/$RUN_ID/metrics/nvidia-smi-dmon.csv"
```

推理结束后按 `Ctrl+C` 停止。

### 18.2 重复推理

第一次执行包含 Engine 反序列化、内存初始化和缓存预热，不能代表稳定延迟。至少运行一次预热，再运行多次并保留日志：

```bash
for index in 1 2 3 4 5; do
  /usr/bin/time -f \
    'run=%x elapsed=%e user=%U sys=%S max_rss_kb=%M' \
    "$POLICY_INFER_BIN" \
      --engineDir "$ENGINE_DIR" \
      --image "$INPUT_IMAGE" \
      --prompt "$POLICY_PROMPT" \
      --seed 0 \
      --output "$RUN_DIR/outputs/action-$index.json" \
    2>> "$RUN_DIR/metrics/inference-times.txt"
done

cat "$RUN_DIR/metrics/inference-times.txt"
```

注意：进程级 `/usr/bin/time` 包含启动和 Engine 加载时间。后续做严格性能优化时，应使用程序内部计时、NVTX、Nsight Systems 和 Nsight Compute 分离：

```text
Engine 加载
VAE Encoder
UND Prefill
GEN 单步
GEN × denoise steps
后处理
```

### 18.3 保存本次运行摘要

```bash
du -sh \
  "$MODEL_DIR" \
  "$ONNX_DIR" \
  "$ENGINE_DIR" \
  | tee "$RUN_DIR/metrics/artifact-sizes.txt"

sha256sum "$OUTPUT_JSON" \
  | tee "$RUN_DIR/metrics/output-sha256.txt"
```

## 19. Git 日常操作

### 19.1 本机修改后推送

```bash
cd "$PROJECT_ROOT"

git status --short
git diff --check
git add path/to/code path/to/document.md
git diff --cached --stat
git commit -m "<TYPE>: <SUMMARY>"
git push
```

常用提交类型：

```text
docs: 文档
feat: 新功能
fix: 修复
perf: 性能优化
test: 测试
chore: 工程维护
```

### 19.2 服务器只拉代码

```bash
cd "$PROJECT_ROOT"

git status --short
git pull --ff-only
git submodule update --init --recursive
```

### 19.3 更新 TensorRT-Edge-LLM submodule

只在明确需要升级时操作：

```bash
export EDGELLM_REVISION="replace_with_new_commit_or_tag"

cd "$EDGELLM_SRC"
git fetch origin
git checkout "$EDGELLM_REVISION"

cd "$PROJECT_ROOT"
git add TensorRT-Edge-LLM
git commit -m "chore: update TensorRT Edge-LLM revision"
git push
```

更新 submodule 后必须重新验证：

```text
Python 安装
→ CuTe DSL Artifact
→ C++ 编译
→ ONNX 导出
→ Engine 构建
→ 推理
```

不要直接复用旧 Engine 得出性能结论。

### 19.4 修改第三方源码时怎么保存

优先顺序：

1. 把 TensorRT-Edge-LLM fork 到自己的 Git 账号并提交修改。
2. 临时实验使用 patch。
3. 不要只在服务器 submodule 工作区里留下未提交修改。

生成 patch：

```bash
mkdir -p "$PROJECT_ROOT/patches"

git -C "$EDGELLM_SRC" diff --binary \
  > "$PROJECT_ROOT/patches/tensorrt-edge-llm-local.patch"

git -C "$PROJECT_ROOT" add patches/tensorrt-edge-llm-local.patch
git -C "$PROJECT_ROOT" commit -m "chore: record TensorRT Edge-LLM local patch"
git -C "$PROJECT_ROOT" push
```

## 20. 关机或释放 A800 前的检查

这是控制成本最重要的一节。

### 20.1 确认产物在持久化盘

```bash
findmnt "$DATA_MOUNT"
df -hT "$DATA_MOUNT"

du -sh \
  "$WORK_ROOT/models" \
  "$WORK_ROOT/artifacts/onnx" \
  "$WORK_ROOT/artifacts/engines" \
  "$WORK_ROOT/build" \
  "$WORK_ROOT/runs"
```

确认这些路径不是容器 OverlayFS 或临时系统盘。

### 20.2 确认 Git 已推送

```bash
cd "$PROJECT_ROOT"

git status
git log -1 --oneline
git branch -vv
git submodule status
```

如果有需要保留的代码修改：

```bash
git add path/to/changed-file
git commit -m "<TYPE>: <SUMMARY>"
git push
```

### 20.3 刷新磁盘并停止容器

```bash
sync
docker stop "$CONTAINER_NAME"
docker ps -a --filter "name=$CONTAINER_NAME"
```

### 20.4 创建镜像或快照

在云平台控制台执行：

1. 为系统盘创建自定义镜像或快照，保存 Docker 镜像和容器环境。
2. 确认持久化数据盘有独立快照或备份策略。
3. 记录数据盘 ID、挂载点、实例镜像 ID 和区域。
4. 确认快照完成后再释放 A800。

不要只对临时系统盘做快照却遗漏持久化数据盘。

## 21. 下一次租服务器的快速恢复

### 21.1 挂载原数据盘

```bash
lsblk -f
findmnt

export DATA_MOUNT="/replace/with/restored/persistent/data/mount"
export PROJECT_ROOT="$DATA_MOUNT/repos/cosmos3EdgeDeployment"
export WORK_ROOT="$DATA_MOUNT/cosmos3-work"
```

### 21.2 验证代码和产物

```bash
git -C "$PROJECT_ROOT" status --short --branch
git -C "$PROJECT_ROOT" submodule status

du -sh \
  "$WORK_ROOT/models" \
  "$WORK_ROOT/artifacts/onnx" \
  "$WORK_ROOT/artifacts/engines"
```

### 21.3 恢复容器

容器仍存在：

```bash
export CONTAINER_NAME="cosmos3-a800-dev"
docker start -ai "$CONTAINER_NAME"
```

容器不存在：重新执行第 9.2 节。模型、ONNX、Engine、缓存和日志不需要重新下载。

### 21.4 判断旧 Engine 是否可以复用

复用前比较：

```bash
nvidia-smi
nvcc --version

python3 - <<'PY'
import tensorrt as trt
print(trt.__version__)
PY

git -C "$EDGELLM_SRC" rev-parse HEAD
```

只有以下条件一致时，才把旧 Engine 当作可复用基线：

- GPU 架构一致，例如都是 A800/SM80。
- TensorRT 版本兼容。
- TensorRT-Edge-LLM commit 和 Plugin 一致。
- ONNX、Shape Profile、精度、batch 和构建参数一致。

否则重新构建 Engine，并使用新的目录：

```bash
export EXPERIMENT_NAME="replace_with_new_experiment_name"
export ENGINE_DIR="$WORK_ROOT/artifacts/engines/$EXPERIMENT_NAME"
mkdir -p "$ENGINE_DIR"
```

## 22. 第一次执行的最短顺序

如果前面的细节已经理解，第一次正式运行按这个顺序执行：

```text
本机：
1. 保存 TensorRT-Edge-LLM 本地 diff
2. 创建 .gitignore
3. 初始化父项目 Git
4. 注册 TensorRT-Edge-LLM submodule
5. 提交并 push
6. 可选：CPU 导出 ONNX
7. rsync 模型、ONNX、图片到持久化数据盘

服务器宿主机：
8. 检查并挂载持久化数据盘
9. git clone --recurse-submodules
10. docker pull 官方 PyTorch 容器
11. docker run 并挂载 project/work

容器内：
12. 验证 A800、CUDA、PyTorch、TensorRT
13. pip install -e ".[tools]"
14. 生成 sm_80 CuTe DSL Artifact
15. CMake Release 编译，打开 BUILD_EXPERIMENTAL_MODELS
16. 导出 Policy ONNX（本机未导出时）
17. 构建 Policy Engine
18. 运行推理并保存 action.json
19. 记录环境、日志、性能和校验值

关机前：
20. 确认数据全部在持久化盘
21. 确认代码已经 push
22. 创建快照后释放 A800
```

## 23. 常见错误快速判断

### `does not appear to be a Python project`

原因：在父项目目录执行了 `pip install -e .`，但 `pyproject.toml` 位于 TensorRT-Edge-LLM 子目录。

正确命令：

```bash
cd "$EDGELLM_SRC"
python3 -m pip install -e ".[tools]"
```

### `TensorRT not found`

检查：

```bash
python3 -c 'import tensorrt; print(tensorrt.__version__)'
ldconfig -p | grep nvinfer
find /usr -name NvInfer.h 2>/dev/null | head
```

NGC 容器一般使用：

```bash
export TRT_PACKAGE_DIR=/usr
```

### `Prebuilt CuTe DSL library not found`

原因：源码 checkout 不包含目标 GPU 的生成产物。

修复：

```bash
cd "$EDGELLM_SRC"

export GPU_SM="$(python3 -c 'import torch; m,n=torch.cuda.get_device_capability(0); print(f"sm_{m}{n}")')"

python3 -m pip install 'nvidia-cutlass-dsl==4.6.1'
python3 kernelSrcs/build_cutedsl.py --gpu_arch "$GPU_SM"
```

### 找不到 `cosmos3_policy_build`

原因通常是 CMake 没打开实验模型：

```bash
-DBUILD_EXPERIMENTAL_MODELS=ON
```

检查：

```bash
find "$BUILD_DIR" -type f -name 'cosmos3_policy_*' -print
grep -n 'BUILD_EXPERIMENTAL_MODELS' "$RUN_DIR/logs/cmake-configure.log"
```

### 服务器释放后文件丢失

原因：文件写在临时系统盘或容器 OverlayFS，没有写到 bind mount 的持久化目录。

检查：

```bash
findmnt "$DATA_MOUNT"
docker inspect "$CONTAINER_NAME" \
  --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}'
```

必须看到：

```text
<persistent project path> -> /workspace/project
<persistent work path>    -> /workspace/work
```

## 24. 项目完成标准

只有下面各项都具备，才算完成第一版工程闭环：

- Git 能从空目录 clone，并正确初始化 submodule。
- 模型不在 Git 中，模型来源和 revision 可追踪。
- ONNX 包含所有组件及 external data。
- TensorRT-Edge-LLM C++ Runtime 为 Release 构建。
- Cosmos3 Policy 的 Engine 全部生成。
- 同一输入和 seed 能输出有效 Action JSON。
- 环境、日志、代码 commit、模型路径、ONNX、Engine 和性能数据能够对应。
- 数据保存在持久化盘，重新创建服务器后能够恢复。
- 至少有一份基线性能数据，后续优化可以与它比较。

最终心智模型：

```text
Git 管代码和版本
持久化盘管大文件和实验
Docker 管软件环境
ONNX 管计算图合同
TensorRT Engine 管目标 GPU 优化结果
Run 目录管可复现证据
```
