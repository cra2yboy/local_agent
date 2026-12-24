#!/usr/bin/env python3
"""为已启动的 llama-server 预留一部分 GPU 显存，防止被其他任务抢占。"""

from __future__ import annotations

import argparse
import signal
import time

import torch


_STOP = False


def stop_handler(_signum: int, _frame: object) -> None:
    """收到退出信号后让主循环释放显存并正常结束。"""

    global _STOP
    _STOP = True


def main() -> None:
    """分配指定大小的 CUDA 缓冲区并保持进程运行。"""

    parser = argparse.ArgumentParser(description="预留指定数量的 GPU 显存")
    parser.add_argument("--mib", type=int, default=38_000, help="要预留的显存大小，单位 MiB")
    args = parser.parse_args()
    if args.mib <= 0:
        raise SystemExit("--mib 必须大于 0")

    # CUDA_VISIBLE_DEVICES=4 时，进程内的 cuda:0 就是物理 4 号卡。
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    element_count = args.mib * 1024 * 1024 // torch.tensor([], dtype=torch.float16).element_size()

    # 使用 float16 让每个元素占 2 字节，分配结果会由 nvidia-smi 计入显存占用。
    reservation = torch.empty(element_count, dtype=torch.float16, device=device)
    torch.cuda.synchronize(device)
    print(f"已预留约 {args.mib} MiB GPU 显存", flush=True)

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    while not _STOP:
        time.sleep(30)

    # 删除引用后主动清理缓存，确保停止进程时显存及时归还。
    del reservation
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()
