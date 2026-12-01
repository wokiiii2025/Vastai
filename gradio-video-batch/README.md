# Gradio-Video-Batch 的 ComfyUI 安装器

为 Gradio-Video-Batch 当前默认工作流 `video-i2v-fl-api-2.json` 准备模型和自定义节点。不会安装旧版 `video-i2v-fl-api.json` 的额外依赖，也不包含模型文件本体。

## 使用

在 Vast.ai 服务器直接运行（一键入口下载本目录的安装器与模型清单；执行前可在仓库中审阅）：

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/wokiiii2025/Vastai/main/gradio-video-batch/install.sh)
```

指定 ComfyUI 目录和其 Python 环境：

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/wokiiii2025/Vastai/main/gradio-video-batch/install.sh) --comfyui-dir /workspace/ComfyUI --python /workspace/comfyui-venv/bin/python
```

也可先克隆仓库，运行 `bash gradio-video-batch/install.sh`。如果系统 Python 缺少官方库，入口会在 `~/.cache/gradio-video-batch-installer/venv` 建立隔离环境并安装 `huggingface_hub`，不会往 ComfyUI 环境安装它。可用 `GRADIO_INSTALL_VENV` 指定该环境的位置。只运行 `--dry-run` 或 `--nodes-only` 时不会安装 Hugging Face 库。

需要 Bash、curl、Python 3.9+、Git、足够的磁盘空间和可访问 GitHub/Hugging Face 的网络。若系统 Python 没有 `huggingface_hub`，还需要 `python3-venv` 和 pip 以创建隔离环境。模型合计约 30.3 GiB（32.5 GB），需预留下载及运行所需额外空间；按各模型许可证和站点要求使用。首次运行会安装第三方自定义节点、执行其 Python 依赖安装，请事先审核源码和依赖。

脚本会检查正在运行的 ComfyUI 进程及常见安装位置；如果找到多个实例，会停止并要求明确指定。**模型统一安装到选定 ComfyUI 根目录的 `models/`**，不解析 `extra_model_paths.yaml`。已有同名模型必须通过清单中的大小与 SHA-256 校验，否则停止且不覆盖。下载调用官方 `huggingface_hub.hf_hub_download`，由官方库在 `models/.gradio-video-batch-hf/` 管理缓存和未完成文件，重新运行可恢复未完成下载。下载完成后额外校验大小和 SHA-256，通过后才原子放入模型目录。校验失败会保留文件供排查，不覆盖目标；旧版 curl 下载的 `.part` 不会自动迁移或删除。可使用官方支持的 `HF_TOKEN` 环境变量或 `hf auth login` 登录，但不要把令牌写入脚本。

已有同名节点目录会原样保留（不更新、不重置，也不保证其版本兼容）；新克隆的节点固定在当前环境中使用的提交。节点自带的 `requirements.txt` 会通过 pip 安装；这可能改变 ComfyUI 的 Python 依赖。安装器只尝试常见虚拟环境位置，不确定时请明确指定：

```bash
python3 gradio-video-batch/install.py --comfyui-dir /workspace/ComfyUI --python /workspace/comfyui-venv/bin/python
```

预览或分步运行：

```bash
python3 gradio-video-batch/install.py --dry-run --comfyui-dir /workspace/ComfyUI --python /workspace/comfyui-venv/bin/python
python3 gradio-video-batch/install.py --models-only --comfyui-dir /workspace/ComfyUI
python3 gradio-video-batch/install.py --nodes-only --comfyui-dir /workspace/ComfyUI --python /workspace/comfyui-venv/bin/python
python3 gradio-video-batch/install.py --nodes-only --skip-deps --comfyui-dir /workspace/ComfyUI
```

也可用 `COMFYUI_DIR` 指定根目录。依赖安装时若没有可导入的 SageAttention，会尝试安装 `sageattention==1.0.6`；其 CUDA/Triton 兼容性取决于 GPU 和环境，失败时需根据服务器环境单独处理。工作流中两个 `PathchSageAttentionKJ` 节点必须使用 `auto`，不要选择 `sageattn_qk_int8_pv_fp16_cuda`：1.0.6 不导出该函数。默认工作流还调用外部 Ollama 的 `gemma4-nvfp4`；该服务、模型及 URL 配置不由本安装器提供，必须单独准备。

安装新节点或依赖后按实例原来的管理方式重启 ComfyUI；脚本不会自动重启、更新 ComfyUI、覆盖已有节点或启动远程生成。安装成功不代表完整视频工作流已通过，请在目标实例用实际工作流测试。

具体来源、目标路径、大小与 SHA-256 见 [manifest.json](manifest.json)。可能存在上游资源权限、下载限流、模型撤下、依赖版本冲突等情况；脚本遇错会返回非零状态，不会报告完整成功。
