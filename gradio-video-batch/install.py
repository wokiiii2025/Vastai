#!/usr/bin/env python3
"""Install the current Gradio-Video-Batch workflow's ComfyUI assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

MANIFEST = Path(__file__).with_name('manifest.json')


def run(*args):
    print('+', ' '.join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def discover(explicit):
    if explicit:
        candidates = [Path(explicit).expanduser()]
    elif os.environ.get('COMFYUI_DIR'):
        candidates = [Path(os.environ['COMFYUI_DIR']).expanduser()]
    else:
        candidates = []
        proc = Path('/proc')
        for f in proc.glob('[0-9]*/cmdline'):
            try:
                args = f.read_bytes().split(b'\0')
                for arg in args:
                    p = Path(os.fsdecode(arg))
                    if p.is_absolute() and p.name == 'main.py' and (p.parent / 'comfy').is_dir():
                        candidates.append(p.parent)
            except (OSError, ValueError):
                continue
        candidates.extend([Path('/workspace/ComfyUI'), Path.home() / 'ComfyUI', Path('/opt/ComfyUI')])
    found = []
    for p in candidates:
        p = p.resolve()
        if (p / 'main.py').is_file() and (p / 'comfy').is_dir() and p not in found:
            found.append(p)
    if not found:
        raise RuntimeError('未找到 ComfyUI；请使用 --comfyui-dir 指定目录')
    if len(found) > 1 and not explicit and not os.environ.get('COMFYUI_DIR'):
        raise RuntimeError('找到多个 ComfyUI，请用 --comfyui-dir 明确选择：' + ', '.join(map(str, found)))
    return found[0]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def valid(path, item):
    return path.is_file() and path.stat().st_size == item['size'] and digest(path) == item['sha256']


def install_model(root, item, dry_run):
    dest = root / item['path']
    print('模型:', dest, flush=True)
    if dest.exists():
        if valid(dest, item):
            print('  校验通过，跳过')
            return
        raise RuntimeError(f'已有文件校验失败，不覆盖: {dest}')
    if dry_run:
        print('  将下载', item['url'])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_name(dest.name + '.part')
    if temp.exists() and not temp.is_file():
        raise RuntimeError(f'临时路径不是文件: {temp}')
    partial_size = temp.stat().st_size if temp.exists() else 0
    if partial_size > item['size']:
        raise RuntimeError(f'临时文件超过预期大小，请检查后手动删除: {temp}')
    if partial_size == item['size']:
        if not valid(temp, item):
            raise RuntimeError(f'完整临时文件校验失败，请检查后手动删除: {temp}')
        print('  已有完整临时文件，校验通过')
    else:
        if partial_size:
            print(f'  从 {partial_size} / {item["size"]} 字节继续下载', flush=True)
        # curl rejects HTTP servers that ignore the requested Range rather than
        # appending a second copy. The final SHA-256 protects against stale data.
        run('curl', '--fail', '--location', '--retry', '3', '--continue-at', '-', '--output', temp, item['url'])
        if not valid(temp, item):
            raise RuntimeError(f'下载文件校验失败，保留临时文件供排查: {temp}')
    if dest.exists():
        raise RuntimeError(f'下载期间目标已出现，不覆盖: {dest}')
    os.link(temp, dest)  # atomic no-clobber on the same filesystem
    temp.unlink()
    print('  校验通过')


def install_node(root, item, dry_run):
    dest = root / item['name']
    print('节点:', dest, flush=True)
    if dest.exists():
        print('  已存在，保留原版本和本地修改（未验证兼容性）')
        return dest
    if dry_run:
        print('  将安装', item['url'], item['revision'])
        return dest
    root.mkdir(parents=True, exist_ok=True)
    run('git', 'clone', '--no-checkout', item['url'], dest)
    run('git', '-C', dest, 'checkout', '--detach', item['revision'])
    return dest


def python_env(comfy, explicit):
    if explicit:
        p = Path(explicit).expanduser().absolute()
        if not p.is_file():
            raise RuntimeError(f'Python 不存在: {p}')
        return p
    candidates = [comfy / '.venv/bin/python', comfy.parent / 'comfyui-venv/bin/python', comfy.parent / 'venv/bin/python', Path('/venv/main/bin/python')]
    for p in candidates:
        if p.is_file():
            return p.absolute()
    raise RuntimeError('无法确定 ComfyUI 的 Python；请用 --python 指定，避免修改错误环境')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--comfyui-dir', help='ComfyUI 根目录，默认自动发现或使用 COMFYUI_DIR')
    p.add_argument('--python', help='ComfyUI 使用的 Python 可执行文件')
    p.add_argument('--dry-run', action='store_true', help='列出操作，不安装/下载')
    p.add_argument('--models-only', action='store_true', help='仅安装模型')
    p.add_argument('--nodes-only', action='store_true', help='仅安装节点和依赖')
    p.add_argument('--skip-deps', action='store_true', help='跳过节点 Python 依赖和 SageAttention')
    args = p.parse_args()
    if args.models_only and args.nodes_only:
        p.error('--models-only 与 --nodes-only 不能同时使用')
    comfy = discover(args.comfyui_dir)
    print('ComfyUI:', comfy, flush=True)
    data = json.loads(MANIFEST.read_text(encoding='utf-8'))
    if not args.nodes_only:
        for item in data['models']:
            install_model(comfy / 'models', item, args.dry_run)
    if not args.models_only:
        py = None if args.skip_deps else python_env(comfy, args.python)
        if py:
            print('依赖安装 Python:', py, flush=True)
        for item in data['nodes']:
            node = install_node(comfy / 'custom_nodes', item, args.dry_run)
            req = node / 'requirements.txt'
            if py and req.is_file() and not args.dry_run:
                run(py, '-m', 'pip', 'install', '-r', req)
        if py:
            print('SageAttention: 使用 auto 模式；需要 GPU/系统兼容的安装环境')
            if not args.dry_run:
                try:
                    subprocess.run([str(py), '-c', 'from sageattention import sageattn'], check=True)
                except subprocess.CalledProcessError:
                    run(py, '-m', 'pip', 'install', 'sageattention==1.0.6')
    print('完成。新增节点或依赖后需按原启动方式重启 ComfyUI。')
    print('远程 Ollama/图像理解服务、模型和访问配置不包含在此安装器中。')


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print('错误:', exc, file=sys.stderr)
        sys.exit(1)
