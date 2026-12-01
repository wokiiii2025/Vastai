# Qwen-Image-2.1 + MiniMax H3 ComfyUI 一键安装

在 Vast.ai 的**已有 ComfyUI** 主机执行：

```bash
curl -fsSL https://raw.githubusercontent.com/wokiiii2025/Vastai/main/qwen-image-2.1-minimax-h3/install.sh -o /tmp/qwen-image-2.1-minimax-h3-install.sh
bash /tmp/qwen-image-2.1-minimax-h3-install.sh --comfyui-dir /workspace/ComfyUI --python /path/to/comfyui/python
```

请先检查脚本并根据实际环境替换路径。默认安装 Qwen 图像和 MiniMax H3 视频模型，以及固定版本的 rgthree、KJNodes、VideoHelperSuite；完成后重启 ComfyUI。需要支持 Qwen 2.1 和 MiniMax H3 的较新 ComfyUI；本脚本不会更新 ComfyUI。已有节点原样保留，不保证版本兼容。已有模型按大小与 SHA-256 校验，不覆盖不匹配的文件。下载支持断点续传；模型合计约 70 GiB，需留出充足空间。

Civitai 文件需要访问令牌：非交互式运行前设置 `CIVITAI_API_TOKEN` 环境变量；否则脚本在终端中隐藏输入。受限的 Hugging Face 文件可通过 `HF_TOKEN` 授权。不要将令牌写入脚本、命令历史或仓库。8 步 LoRA 也可使用 `QWEN21_MERGE_SOURCE` 指向已验证的本地文件或 HTTPS 地址。

- `--qwen-only` / `--minimax-only`：只安装对应工作流的模型与节点。
- `--plan` / `--dry-run`：仅列出模型和节点，不下载、不修改。
- `--models-only` / `--nodes-only`：只安装模型 / 节点。
- `--skip-deps`：跳过节点 Python 依赖；否则通过 `--python` 指定 ComfyUI 的 Python，或自动发现常见虚拟环境。
- `--optional fineview-int8c`：添加额外底模；`--optional-only` 仅安装选定的可选文件。`vagina-lora` 和 `coachbate-lora` 已包含在默认安装中，仍可用这两个名称单独安装。

## MiniMax H3 配置和限制

安装器使用 Comfy-Org 发布的 FL2VA pruned INT8 基模、NVFP4 AWQ 文本编码器、视频/音频 VAE 和 8 步 LoRA。将下列配置写入 **API 服务**的环境或 `.env`（不是 ComfyUI 模型目录），然后重启 API：

```dotenv
MINIMAX_UNET=minimax_h3_fl2va_pruned_int8_convrot.safetensors
MINIMAX_CLIP=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
MINIMAX_VIDEO_VAE=minimax_h3_video_vae_fp16.safetensors
MINIMAX_AUDIO_VAE=minimax_h3_audio_vae_fp32.safetensors
```

默认还会安装内容 LoRA `M3_Unlocked_V3.1_B.safetensors`，视频 API 可用 `lora=m3-unlocked-v3.1-b` 选择；它默认不启用。文件使用 [CivArchive 收录](https://civarchive.com/sha256/4aaf4a605d79a42f69507ab23268d6d19faad7b455f037592b140f10f7ae6744)的第三方 Hugging Face 镜像，下载后校验大小及 SHA-256。

官方基模与现有部署可能使用的 PinkCherry 基模及代码内默认文件名不同；脚本不会自动修改 API 配置，实际效果不等同于 PinkCherry。NVFP4 支持取决于 GPU、PyTorch 和 ComfyUI 版本；必须按硬件选择兼容环境。工作流的 KJNodes SageAttention `auto` 需要单独配置兼容的 SageAttention 和 CUDA 环境；本脚本不自动安装该包。VideoHelperSuite 视频输出还需系统 FFmpeg。安装节点依赖会修改指定的 ComfyUI Python 环境，请事先备份。尚未在目标 GPU 上执行端到端推理验证。
