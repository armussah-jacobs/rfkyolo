import os
import argparse
import torch
import multiprocessing as mp

from worker import run_worker
from blob_utils import list_videos


def _parse_args():
    p = argparse.ArgumentParser(
        description="YOLO + ByteTrack batch video processing (GPU-parallel per node), Azure Batch + Blob-ready."
    )

    # Azure Blob Storage
    p.add_argument("--account-url", default=os.getenv("AZURE_STORAGE_ACCOUNT_URL", ""))  # e.g. https://<acct>.blob.core.windows.net
    p.add_argument("--connection-string", default=os.getenv("AZURE_STORAGE_CONNECTION_STRING", ""))
    p.add_argument("--input-container", default=os.getenv("INPUT_CONTAINER", "input-videos"))
    p.add_argument("--input-prefix", default=os.getenv("INPUT_PREFIX", ""))

    p.add_argument("--output-container", default=os.getenv("OUTPUT_CONTAINER", "outputs"))
    p.add_argument("--output-prefix", default=os.getenv("OUTPUT_PREFIX", "results/"))

    # Work partitioning across nodes (shards) to prevent duplicate processing
    p.add_argument("--shard-id", type=int, default=int(os.getenv("SHARD_ID", "0")))
    p.add_argument("--num-shards", type=int, default=int(os.getenv("NUM_SHARDS", "1")))

    # Optional manifest file (one blob name per line). Overrides list_videos.
    p.add_argument("--manifest", default=os.getenv("VIDEO_MANIFEST", ""))

    # Durable checkpoints (blob)
    p.add_argument("--checkpoint-prefix", default=os.getenv("CHECKPOINT_PREFIX", ""))  # default computed if empty

    return p.parse_args()


def _load_video_list(args) -> list[str]:
    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    return list_videos(
        account_url=args.account_url,
        connection_string=args.connection_string,
        container=args.input_container,
        prefix=args.input_prefix,
    )


def _apply_shard(keys: list[str], shard_id: int, num_shards: int) -> list[str]:
    if num_shards <= 1:
        return keys
    if shard_id < 0 or shard_id >= num_shards:
        raise ValueError(f"Invalid shard-id={shard_id}; must be in [0, {num_shards-1}]")
    return [k for i, k in enumerate(keys) if (i % num_shards) == shard_id]


def main():
    args = _parse_args()

    num_gpus = torch.cuda.device_count()
    assert num_gpus > 0, "No GPUs detected"

    keys = _apply_shard(_load_video_list(args), args.shard_id, args.num_shards)
    if not keys:
        print(f"[main] shard {args.shard_id}/{args.num_shards}: no videos to process. Exiting.")
        return

    chunks = [keys[i::num_gpus] for i in range(num_gpus)]

    print(
        f"[main] GPUs={num_gpus} | total_keys={len(keys)} | shard={args.shard_id}/{args.num_shards} | "
        f"input={args.input_container}/{args.input_prefix} | output={args.output_container}/{args.output_prefix}"
    )

    mp.spawn(
        run_worker,
        args=(
            chunks,
            # storage auth
            args.account_url,
            args.connection_string,
            # containers/prefixes
            args.input_container,
            args.output_container,
            args.output_prefix,
            args.checkpoint_prefix,
        ),
        nprocs=num_gpus,
        join=True,
    )


if __name__ == "__main__":
    main()
