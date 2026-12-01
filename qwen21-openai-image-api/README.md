# Qwen-Image-2.1 ComfyUI 一键安装

在 Vast.ai 的**已有 ComfyUI** 主机执行：

```bash
curl -fsSL https://raw.githubusercontent.com/wokiiii2025/Vastai/main/qwen21-openai-image-api/install.sh -o /tmp/qwen21-install.sh
bash /tmp/qwen21-install.sh --comfyui-dir /workspace/ComfyUI --python /path/to/comfyui/python
```

请先检查脚本并根据实际环境替换路径。默认安装图像生成和编辑工作流模型，以及 `rgthree-comfy` 的固定版本（Power Lora Loader）；完成后重启 ComfyUI。原生 Qwen 2.1 节点需要支持该模型的较新 ComfyUI；本脚本不会更新 ComfyUI。已有节点原样保留，不保证版本兼容。已有模型按大小与 SHA-256 校验，不覆盖不匹配的文件。下载支持断点续传；磁盘需留出足够空间。

Civitai 文件需要访问令牌：非交互式运行前设置 `CIVITAI_API_TOKEN` 环境变量；否则脚本在终端中隐藏输入。受限的 Hugging Face 文件可通过 `HF_TOKEN` 授权。不要将令牌写入脚本、命令历史或仓库。8 步 LoRA 也可使用 `QWEN21_MERGE_SOURCE` 指向已验证的本地文件或 HTTPS 地址。

- `--plan` / `--dry-run`：仅列出模型和节点，不下载、不修改。
- `--models-only` / `--nodes-only`：只安装模型 / 节点。
- `--skip-deps`：跳过节点 Python 依赖；否则通过 `--python` 指定 ComfyUI 的 Python，或自动发现常见虚拟环境。
- `--optional fineview-int8c`：添加额外底模；`--optional-only` 仅安装选定的可选文件。`vagina-lora` 和 `coachbate-lora` 已包含在默认安装中，仍可用这两个名称单独安装。

该脚本只覆盖 Qwen 图像工作流，**不安装 MiniMax 视频工作流的模型或节点**。安装节点依赖会修改指定的 ComfyUI Python 环境，请事先备份。
