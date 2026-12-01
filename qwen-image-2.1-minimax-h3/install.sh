#!/usr/bin/env bash
# Install Qwen-Image-2.1 and MiniMax H3 assets for an existing Vast.ai ComfyUI.
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash install.sh [--plan] [--comfyui-dir DIR] [--optional NAME]... [--optional-only]

Install Qwen-Image-2.1 and MiniMax H3 models and custom nodes.
Use --qwen-only or --minimax-only to select one workflow.
Use --models-only, --nodes-only, --skip-deps or --python PATH as needed.
The default includes the two LoRAs enabled by the image-edit workflow.
The default destination is /workspace/ComfyUI/models. Override it with
COMFYUI_DIR or --comfyui-dir. Set HF_TOKEN if Hugging Face requires authentication.
Civitai downloads prompt for a hidden API token when needed.
Set CIVITAI_API_TOKEN to skip the prompt or run without a terminal.
An existing verified copy in models/loras or QWEN21_MERGE_SOURCE
(file path or HTTPS URL) can also supply the 8-step LoRA.
Use --plan to list the download sources and destination paths.

Repeat --optional NAME to add any of these files:
  vagina-lora      Qwen 2.1 Vagina v2.0
  fineview-int8c   FineView STORY3 REDQW21 v2 TI2I, INT8C
  coachbate-lora   CoachBate Qwen Image 2.1 v1
Use --optional-only with --optional to install just the selected extras.
HELP
}

fail() {
    printf 'Error: %s\n' "$*" >&2
    exit 1
}

comfyui_dir="${COMFYUI_DIR:-/workspace/ComfyUI}"
plan=false
optional_only=false
models_only=false
nodes_only=false
skip_deps=false
qwen=true
minimax=true
comfy_python=""
declare -A selected=()
while (( $# )); do
    case "$1" in
        --comfyui-dir)
            (( $# >= 2 )) && [[ -n "$2" && "$2" != -* ]] || fail '--comfyui-dir requires a directory'
            comfyui_dir="$2"
            shift 2
            ;;
        --plan|--dry-run) plan=true; shift ;;
        --models-only) models_only=true; shift ;;
        --nodes-only) nodes_only=true; shift ;;
        --skip-deps) skip_deps=true; shift ;;
        --qwen-only) minimax=false; shift ;;
        --minimax-only) qwen=false; shift ;;
        --python)
            (( $# >= 2 )) && [[ -n "$2" && "$2" != -* ]] || fail '--python requires a path'
            comfy_python="$2"; shift 2 ;;
        --optional)
            case "${2:-}" in
                vagina-lora|fineview-int8c|coachbate-lora) selected["$2"]=yes ;;
                *) fail '--optional requires vagina-lora, fineview-int8c, or coachbate-lora' ;;
            esac
            shift 2
            ;;
        --optional-only) optional_only=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown argument: $1 (see --help)" ;;
    esac
done
if "$optional_only" && [[ -z "${selected[*]-}" ]]; then
    fail '--optional-only requires at least one --optional NAME'
fi

if ! "$qwen" && ! "$minimax"; then fail '--qwen-only and --minimax-only conflict'; fi
if ! "$qwen" && [[ ${#selected[@]} -gt 0 ]]; then fail '--optional selects Qwen models; cannot combine with --minimax-only'; fi
if "$models_only" && "$nodes_only"; then fail '--models-only and --nodes-only conflict'; fi
if "$nodes_only" && "$optional_only"; then fail '--nodes-only and --optional-only conflict'; fi
models_dir="$comfyui_dir/models"
if ! "$plan"; then
    [[ -d "$comfyui_dir" ]] || fail "ComfyUI directory not found: $comfyui_dir (use --comfyui-dir)"
    for program in curl flock sha256sum stat; do
        command -v "$program" >/dev/null || fail "Required command not found: $program"
    done
    mkdir -p -- "$models_dir"
    exec 9>>"$models_dir/.qwen21-download.lock"
    flock -n 9 || fail "Another Qwen-Image-2.1 installation is using $models_dir"
fi

matches() {
    local file="$1" bytes="$2" expected="$3" actual
    [[ -f "$file" && "$(stat -Lc '%s' -- "$file")" == "$bytes" ]] || return 1
    read -r actual _ < <(sha256sum < "$file")
    [[ "$actual" == "$expected" ]]
}

civitai_token="${CIVITAI_API_TOKEN:-}"

require_civitai_token() {
    [[ -z "$civitai_token" ]] || return 0

    local terminal status=0
    if ! { exec {terminal}<>/dev/tty; } 2>/dev/null; then
        fail 'Set CIVITAI_API_TOKEN for Civitai downloads without a terminal.'
    fi
    IFS= read -rsp 'Enter Civitai API token (hidden): ' civitai_token <&"$terminal" 2>&"$terminal" || status=$?
    printf '\n' >&"$terminal"
    exec {terminal}>&-
    (( status == 0 )) && [[ -n "$civitai_token" ]] || fail 'A Civitai API token is required.'
}

download() {
    local url="$1" partial="$2" token=''
    local -a options=(
        --fail --location --proto '=https' --proto-redir '=https'
        --connect-timeout 20 --speed-limit 1024 --speed-time 60
        --continue-at - --output "$partial" --progress-bar --show-error
    )
    case "$url" in
        https://huggingface.co/*) token="${HF_TOKEN:-}" ;;
        https://civitai.com/api/download/*|https://civitai.red/api/download/*)
            require_civitai_token
            token="$civitai_token"
            ;;
    esac
    if [[ -n "$token" ]]; then
        curl -q "${options[@]}" --header @- -- "$url" <<< "Authorization: Bearer $token"
    else
        curl -q "${options[@]}" -- "$url"
    fi
}

install_model() {
    local target="$1" bytes="$2" digest="$3" source="$4"
    local partial="${target%/*}/.${target##*/}.qwen21.part" attempt status

    if [[ -e "$target" || -L "$target" ]]; then
        matches "$target" "$bytes" "$digest" || fail "Existing model failed verification: $target"
        printf 'Already verified: %s\n' "$target"
        return
    fi

    mkdir -p -- "${target%/*}"
    [[ ! -L "$partial" && ( ! -e "$partial" || -f "$partial" ) ]] || fail "Invalid download path: $partial"
    if [[ "$source" != https://* ]]; then
        [[ -f "$source" ]] ||
            fail "Provide QWEN21_MERGE_SOURCE as a local file or HTTPS download URL for ${target##*/}."
        matches "$source" "$bytes" "$digest" || fail "Source model failed verification: $source"
        printf 'Copying: %s\n' "$target"
        if [[ ! "$source" -ef "$partial" ]]; then
            cp -- "$source" "$partial"
        fi
    fi

    for attempt in 1 2 3 4; do
        if [[ -f "$partial" ]] && (( $(stat -c '%s' -- "$partial") >= bytes )); then
            break
        fi
        printf 'Downloading: %s (%s/4)\n' "$target" "$attempt"
        status=0
        download "$source" "$partial" || status=$?
        if (( status == 0 )); then
            break
        fi
        if (( status == 33 )) && [[ -s "$partial" ]]; then
            printf 'Source does not support resuming %s; restarting this download.\n' "$target" >&2
            : > "$partial"
            if download "$source" "$partial"; then
                break
            fi
        fi
        if (( attempt < 4 )); then
            sleep "$((attempt * 2))"
        fi
    done

    [[ -f "$partial" ]] && (( $(stat -c '%s' -- "$partial") >= bytes )) ||
        fail "Download incomplete: $target. Run again to resume."
    if ! matches "$partial" "$bytes" "$digest"; then
        rm -- "$partial"
        fail "Download failed size or SHA-256 verification: $target. Run again to download a fresh copy."
    fi
    mv -nT -- "$partial" "$target"
    [[ ! -e "$partial" ]] || fail "Destination appeared during download: $target"
    printf 'Installed: %s\n' "$target"
}

process_model() {
    local relative_path="$1" bytes="$2" digest="$3" url="$4"
    local target="$models_dir/$relative_path" source="$url"
    if [[ "$relative_path" == loras/QwenImage_8Step_merge.safetensors ]]; then
        source="${QWEN21_MERGE_SOURCE:-$url}"
    fi
    if "$plan"; then
        if [[ "$source" != "$url" && "$source" == https://* ]]; then
            source='HTTPS URL from QWEN21_MERGE_SOURCE'
        fi
        printf '%s (%s bytes)\n  %s\n' "$target" "$bytes" "$source"
    else
        install_model "$target" "$bytes" "$digest" "$source"
    fi
}

if "$qwen" && ! "$optional_only" && ! "$nodes_only"; then
    while IFS='|' read -r relative_path bytes digest url; do
        process_model "$relative_path" "$bytes" "$digest" "$url"
    done <<'MODELS'
loras/QwenImage_8Step_merge.safetensors|637586048|3a18527010d95101746845d9ccf1a4bb7e5df090b144aefdaef1db6999f25f68|https://civitai.com/api/download/models/3362980?fileId=3250799
diffusion_models/NoctQ_V4_int8_convrot.safetensors|7256784368|4d92d5538253ab36e6a73b056cce5f697950f4303cb9e6686a3198d0ea13f9e8|https://huggingface.co/Noctaluna/Noct-Q-Uncensored-Qwen-Image-2.1/resolve/a81b9af51120a78e285e57906f2250a2a02080e9/NoctQ_V4_int8_convrot.safetensors
text_encoders/qwen3vl_8b_int8_convrot_heretic.safetensors|9350828392|f15ce4275428e04f42cdb59e3a253cb290cae5de99259527f01d3d2e51153653|https://huggingface.co/pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-int8-convrot/resolve/033b4bf23f8816b22c065309bc9b349953193978/qwen3vl_8b_int8_convrot_heretic.safetensors
text_encoders/qwen3.5_9b_uncensored_int8_convrot.safetensors|12341908719|273a01295787728011797cfec0a62b43a877e30ff237d87ee238758381d66a2a|https://civitai.com/api/download/models/3416420?fileId=3309482
vae/qwen_image_2.1_vae_bf16.safetensors|675509688|bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9|https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/aacf31a6d48e707f352ecba714cee0680da3479b/vae/qwen_image_2.1_vae_bf16.safetensors
loras/qwen_image_2.1_lightning_4step.safetensors|67144280|53c69320d4163da51032f90275074028cb098556039c72b45f8dce9f0f9e34a3|https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning/resolve/6b0a1176327c01522a44276c5da67331a025b6fc/pytorch_lora_weights.safetensors
loras/Qwen-Image-2.1 NSFW Image Edit.safetensors|83943552|9c143cbfe7b016efdce7499506c02d0bfa1842ae6524bb64e05888f2e325e67a|https://huggingface.co/mpasila/Qwen-Image-2.1-LoRAs/resolve/401c3423daed3d678eb7bb6477eb695ba0a01f4d/Qwen-Image-2.1%20NSFW%20Image%20Edit.safetensors
loras/pussyV2.safetensors|83943904|403121922c6dd013504e126baafa42e5afee49d85422c0cd122b29696063fa61|https://civitai.com/api/download/models/3377365?fileId=3265734
loras/qwen-image-2.1_penis_coachbate_preview1.safetensors|159436160|0f79fae880ba2b89960676e036dfee1fea6020f7acbf6d1a333dc14b477cdeeb|https://civitai.com/api/download/models/3344536?fileId=3232190
MODELS
fi

if "$minimax" && ! "$optional_only" && ! "$nodes_only"; then
    while IFS='|' read -r relative_path bytes digest url; do
        process_model "$relative_path" "$bytes" "$digest" "$url"
    done <<'MINIMAX_MODELS'
diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors|20970379616|e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|15687142551|35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
vae/minimax_h3_video_vae_fp16.safetensors|5207808496|7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_video_vae_fp16.safetensors
vae/minimax_h3_audio_vae_fp32.safetensors|605254808|8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/vae/minimax_h3_audio_vae_fp32.safetensors
loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors|1956193000|2339acdf19bfe123f46b971ea35d367a84adb85de43627e1eceafa5a5b2b111e|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/4b53a35191437de05370da548e59aeabe2a5a09a/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors
loras/M3_Unlocked_V3.1_B.safetensors|603106768|4aaf4a605d79a42f69507ab23268d6d19faad7b455f037592b140f10f7ae6744|https://huggingface.co/ddht123/h3/resolve/492df2cde95ef41aa3627e86bdf24261df3ad599/2925727/3478361/M3_Unlocked_V3.1_B.safetensors
MINIMAX_MODELS
fi

while IFS='|' read -r name relative_path bytes digest url; do
    if ! "$nodes_only" && [[ -n "${selected[$name]-}" ]]; then
        process_model "$relative_path" "$bytes" "$digest" "$url"
    fi
done <<'OPTIONAL_MODELS'
vagina-lora|loras/pussyV2.safetensors|83943904|403121922c6dd013504e126baafa42e5afee49d85422c0cd122b29696063fa61|https://civitai.com/api/download/models/3377365?fileId=3265734
fineview-int8c|diffusion_models/REDQW21-UNLOCKED-v2-INT8C-ComfyMCP-builtwithqwen.safetensors|7256795720|30532b445eabd4b84b108168b6b3fe720535ef400f6bf9d68bd551817d3531a3|https://civitai.com/api/download/models/3370753?fileId=3258922
coachbate-lora|loras/qwen-image-2.1_penis_coachbate_preview1.safetensors|159436160|0f79fae880ba2b89960676e036dfee1fea6020f7acbf6d1a333dc14b477cdeeb|https://civitai.com/api/download/models/3344536?fileId=3232190
OPTIONAL_MODELS

if ! "$models_only" && ! "$optional_only"; then
    while IFS='|' read -r name url revision; do
    if [[ "$name" != rgthree-comfy ]] && ! "$minimax"; then continue; fi
    node="$comfyui_dir/custom_nodes/$name"
    printf 'Custom node: %s (%s)\n' "$node" "$revision"
    if ! "$plan"; then
        command -v git >/dev/null || fail 'git is required for custom nodes'
        if [[ -e "$node" || -L "$node" ]]; then
            printf 'Existing node preserved; compatibility not verified: %s\n' "$node"
        else
            mkdir -p -- "$comfyui_dir/custom_nodes"
            git clone --no-checkout "$url" "$node"
            git -C "$node" checkout --detach "$revision"
        fi
        if ! "$skip_deps" && [[ -f "$node/requirements.txt" ]]; then
            if [[ -z "$comfy_python" ]]; then
                for candidate in "$comfyui_dir/.venv/bin/python" "$comfyui_dir/../comfyui-venv/bin/python" "$comfyui_dir/../venv/bin/python" /venv/main/bin/python; do
                    if [[ -x "$candidate" ]]; then comfy_python="$candidate"; break; fi
                done
            fi
            [[ -n "$comfy_python" && -x "$comfy_python" ]] || fail 'Cannot identify ComfyUI Python; use --python PATH or --skip-deps'
            "$comfy_python" -m pip install -r "$node/requirements.txt"
        fi
    fi
    done <<'NODES'
rgthree-comfy|https://github.com/rgthree/rgthree-comfy.git|bc48c6aaeca87bedbc14245d89f9bc6be37a630e
ComfyUI-KJNodes|https://github.com/kijai/ComfyUI-KJNodes.git|3775437db9f8ab0cca54d1afc79d589a9a27feb7
ComfyUI-VideoHelperSuite|https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git|775ae691ecbab6a6d09a2c186f95d130cf8a10d3
NODES
fi
if "$minimax" && ! "$optional_only"; then
    printf '%s\n' 'MiniMax API configuration (set in API environment, then restart API):' \
        'MINIMAX_UNET=minimax_h3_fl2va_pruned_int8_convrot.safetensors' \
        'MINIMAX_CLIP=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors' \
        'MINIMAX_VIDEO_VAE=minimax_h3_video_vae_fp16.safetensors' \
        'MINIMAX_AUDIO_VAE=minimax_h3_audio_vae_fp32.safetensors'
fi
if ! "$plan"; then
    printf 'Done. Restart ComfyUI after installing nodes. See README for MiniMax compatibility requirements.\n'
fi
