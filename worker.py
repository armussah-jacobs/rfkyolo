import os
import time
import cv2
import torch
from ultralytics import YOLO
from tqdm import tqdm

from blob_utils import (
    download_video,
    upload_results,
    checkpoint_exists,
    write_checkpoint,
)

CONF = float(os.getenv("CONF", "0.25"))

_target = os.getenv("TARGET_CLASS_IDS", "")
TARGET_CLASS_IDS = [int(x) for x in _target.split(",") if x.strip().isdigit()] if _target else [0, 1, 2, 3, 5, 7]


def run_worker(
    rank,
    video_chunks,
    account_url,
    connection_string,
    input_container,
    output_container,
    output_prefix,
    checkpoint_prefix="",
):
    torch.cuda.set_device(rank)
    device = f"cuda:{rank}"

    model_path = os.getenv("MODEL_PATH", "yolov8s.pt")
    tracker_cfg = os.getenv("TRACKER_CFG", "bytetrack.yaml")

    model = YOLO(model_path)
    model.to(device)
    try:
        model.fuse()
    except Exception:
        pass

    videos = video_chunks[rank]
    print(f"[GPU {rank}] starting: {len(videos)} videos | device={device} | model={model_path}")

    for idx, blob_name in enumerate(videos, start=1):
        video_id = os.path.basename(blob_name)
        local_path = ""

        try:
            if checkpoint_exists(
                account_url,
                connection_string,
                output_container,
                video_id=video_id,
                output_prefix=output_prefix,
                checkpoint_prefix=checkpoint_prefix,
            ):
                print(f"[GPU {rank}] ({idx}/{len(videos)}) skip (checkpoint): {video_id}")
                continue

            t0 = time.time()
            local_path = download_video(
                account_url,
                connection_string,
                input_container,
                blob_name,
                tag=f"gpu{rank}_pid{os.getpid()}",
            )

            results = track_video(model, local_path, device, tracker_cfg)

            upload_results(
                account_url,
                connection_string,
                output_container,
                output_prefix,
                video_id,
                results,
            )

            write_checkpoint(
                account_url,
                connection_string,
                output_container,
                video_id=video_id,
                output_prefix=output_prefix,
                checkpoint_prefix=checkpoint_prefix,
            )

            dt = time.time() - t0
            processed_frames = results[-1]["frame"] if results else 0
            eff_fps = (processed_frames / dt) if dt > 0 else 0.0
            print(f"[GPU {rank}] ({idx}/{len(videos)}) done: {video_id} | seconds={dt:.2f} | eff_fps={eff_fps:.2f}")

        except Exception as e:
            print(f"[GPU {rank}] ERROR processing {video_id}: {repr(e)}")
            raise
        finally:
            try:
                if local_path and os.path.exists(local_path):
                    os.remove(local_path)
            except Exception:
                pass


def track_video(model, video_path, device, tracker_cfg):
    cap = cv2.VideoCapture(video_path)
    frame_idx = 0
    outputs = []

    pbar = tqdm(desc=f"frames({os.path.basename(video_path)})", unit="frame", leave=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        pbar.update(1)

        results = model.track(
            frame,
            conf=CONF,
            classes=TARGET_CLASS_IDS,
            persist=True,
            device=device,
            half=True,
            tracker=tracker_cfg,
        )

        if not results or results[0].boxes.id is None:
            continue

        boxes = results[0].boxes
        for i in range(len(boxes)):
            outputs.append(
                {
                    "frame": frame_idx,
                    "track_id": int(boxes.id[i]),
                    "class_id": int(boxes.cls[i]),
                    "confidence": float(boxes.conf[i]),
                    "bbox": boxes.xyxy[i].tolist(),
                }
            )

    pbar.close()
    cap.release()
    return outputs
