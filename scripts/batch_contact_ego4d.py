#!/usr/bin/env python3
"""Batch HACO contact annotation for Ego4D videos.

Processes Ego4D videos with HACO to generate per-frame contact probabilities
for MANO 778 mesh vertices. Outputs NPZ files per video for integration with
VITRA's data pipeline.

Usage:
    python scripts/batch_contact_ego4d.py \
        --backbone hamer \
        --detector mediapipe \
        --checkpoint release_checkpoint/haco_neurips_hamer_checkpoint.ckpt \
        --input_dir /path/to/ego4d/videos \
        --output_dir /path/to/output \
        --num_workers 24 --worker_id 0 --gpu_id 0 --batch_size 32

Output format (per video):
    {video_uuid}.npz:
        contact:       float16, (N_detected, 778)  - sigmoid probabilities
        contact_joint: float16, (N_detected, 21)   - joint-level contact
        frame_indices: int32,   (N_detected,)       - video frame numbers
        detector:      str                          - "mediapipe" or "wilor"
"""

import os
import sys
import cv2
import torch
import argparse
import numpy as np
from tqdm import tqdm
import logging
import time


def get_balanced_assignments(video_files, input_dir, num_workers):
    """Assign videos to workers balanced by frame count (greedy bin-packing).

    Each worker runs this independently — the algorithm is deterministic,
    so all workers compute the same assignment.
    """
    # Get frame counts from video headers (no decoding, fast)
    frame_counts = {}
    for vf in tqdm(video_files, desc="Reading frame counts", leave=False):
        cap = cv2.VideoCapture(os.path.join(input_dir, vf))
        fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame_counts[vf] = max(fc, 0)

    # Sort by frame count descending (largest-first for better packing)
    sorted_videos = sorted(video_files, key=lambda v: frame_counts[v], reverse=True)

    # Greedy bin-packing: assign each video to the least-loaded worker
    worker_loads = [0] * num_workers
    worker_assignments = [[] for _ in range(num_workers)]

    for video in sorted_videos:
        min_worker = min(range(num_workers), key=lambda w: worker_loads[w])
        worker_assignments[min_worker].append(video)
        worker_loads[min_worker] += frame_counts[video]

    return worker_assignments, worker_loads, frame_counts


def detect_right_hand_mediapipe(orig_img, detector):
    """Detect right hand bbox using MediaPipe. Returns bbox [x,y,w,h] or None."""
    import mediapipe as mp
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=orig_img)
    result = detector.detect(mp_image)

    best_score = -1.0
    best_idx = -1

    for idx in range(len(result.hand_landmarks)):
        handedness = result.handedness[idx][0]
        if handedness.category_name == "Right" and handedness.score > best_score:
            best_score = handedness.score
            best_idx = idx

    if best_idx == -1:
        return None

    hand_landmarks = result.hand_landmarks[best_idx]
    height, width = orig_img.shape[:2]
    x_coords = [lm.x * width for lm in hand_landmarks]
    y_coords = [lm.y * height for lm in hand_landmarks]
    x_min, x_max = int(min(x_coords)), int(max(x_coords))
    y_min, y_max = int(min(y_coords)), int(max(y_coords))

    bb_c_x = (x_min + x_max) / 2
    bb_c_y = (y_min + y_max) / 2
    bb_width = x_max - x_min
    bb_height = y_max - y_min

    from lib.core.config import cfg
    expand_ratio = cfg.DATASET.ho_big_bbox_expand_ratio
    bb_width_expand = expand_ratio * bb_width
    bb_height_expand = expand_ratio * bb_height
    x_min_expand = bb_c_x - 0.5 * bb_width_expand
    y_min_expand = bb_c_y - 0.5 * bb_height_expand

    return [x_min_expand, y_min_expand, bb_width_expand, bb_height_expand]


def detect_right_hand_wilor(orig_img, detector):
    """Detect right hand bbox using WILoR/YOLO. Returns bbox [x,y,w,h] or None."""
    detections = detector(orig_img, conf=0.3, verbose=False, iou=0.3)[0]

    best_conf = 0.
    best_bbox = None

    for det in detections:
        Bbox = det.boxes.data.cpu().detach().squeeze().numpy()
        Conf = det.boxes.conf.data.cpu().detach()[0].numpy().reshape(-1).astype(np.float16)
        Side = det.boxes.cls.data.cpu().detach()

        if (Side.item() == 1.) and (Conf.item() > best_conf):
            best_conf = Conf.item()
            best_bbox = [Bbox[0], Bbox[1], Bbox[2] - Bbox[0], Bbox[3] - Bbox[1]]

    if best_bbox is None:
        return None

    # Expand bbox (same logic as vis_utils.draw_landmarks_on_image_simple)
    x_min = int(best_bbox[0])
    x_max = int(best_bbox[0] + best_bbox[2])
    y_min = int(best_bbox[1])
    y_max = int(best_bbox[1] + best_bbox[3])

    bb_c_x = (x_min + x_max) / 2
    bb_c_y = (y_min + y_max) / 2
    bb_width = x_max - x_min
    bb_height = y_max - y_min

    from lib.core.config import cfg
    expand_ratio = cfg.DATASET.ho_big_bbox_expand_ratio
    bb_width_expand = expand_ratio * bb_width
    bb_height_expand = expand_ratio * bb_height
    x_min_expand = bb_c_x - 0.5 * bb_width_expand
    y_min_expand = bb_c_y - 0.5 * bb_height_expand

    return [x_min_expand, y_min_expand, bb_width_expand, bb_height_expand]


def preprocess_frame(crop_img, backbone_type):
    """Convert cropped image to model input tensor."""
    from lib.core.config import cfg

    if backbone_type in ['handoccnet'] or 'resnet' in backbone_type or 'hrnet' in backbone_type:
        from torchvision import transforms
        img_tensor = transforms.ToTensor()(crop_img.astype(np.float32) / 255.0)
    elif backbone_type in ['hamer'] or 'vit' in backbone_type:
        from torchvision.transforms import Normalize
        normalize = Normalize(mean=cfg.MODEL.img_mean, std=cfg.MODEL.img_std)
        img_tensor = crop_img.transpose(2, 0, 1) / 255.0
        img_tensor = normalize(torch.from_numpy(img_tensor)).float()
    else:
        raise NotImplementedError(f"Unsupported backbone: {backbone_type}")

    return img_tensor


def run_batch_inference(model, batch_tensors, device):
    """Run HACO inference on a batch. Returns (contact_probs, joint_probs)."""
    batch = torch.stack(batch_tensors).to(device)
    with torch.no_grad():
        outputs = model({'input': {'image': batch}}, mode='test')
    contact_probs = outputs['contact_out'].sigmoid().cpu().numpy()       # (B, 778)
    joint_probs = outputs['contact_joint_out'].sigmoid().cpu().numpy()   # (B, 21)
    return contact_probs, joint_probs


def process_video(video_path, output_path, model, detect_fn, device, batch_size, backbone_type, detector_name):
    """Process a single video and save contact annotations as NPZ."""
    from lib.utils.preprocessing import augmentation_contact

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logging.warning(f"Cannot open video: {video_path}")
        return False

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    all_contacts = []
    all_joint_contacts = []
    all_frame_indices = []

    batch_tensors = []
    batch_frame_ids = []

    frame_idx = 0
    pbar = tqdm(total=total_frames, desc=os.path.basename(video_path), leave=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        orig_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bbox = detect_fn(orig_img)

        if bbox is not None:
            crop_img, _, _, _, _, _ = augmentation_contact(
                orig_img.copy(), bbox, 'test', enforce_flip=False, bkg_color='white'
            )
            img_tensor = preprocess_frame(crop_img, backbone_type)

            batch_tensors.append(img_tensor)
            batch_frame_ids.append(frame_idx)

            if len(batch_tensors) >= batch_size:
                contact_probs, joint_probs = run_batch_inference(
                    model, batch_tensors, device
                )
                all_contacts.append(contact_probs)
                all_joint_contacts.append(joint_probs)
                all_frame_indices.extend(batch_frame_ids)
                batch_tensors = []
                batch_frame_ids = []

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()

    # Process remaining batch
    if batch_tensors:
        contact_probs, joint_probs = run_batch_inference(
            model, batch_tensors, device
        )
        all_contacts.append(contact_probs)
        all_joint_contacts.append(joint_probs)
        all_frame_indices.extend(batch_frame_ids)

    # Save results (always save to mark video as processed for resume)
    if all_frame_indices:
        contact = np.concatenate(all_contacts).astype(np.float16)
        contact_joint = np.concatenate(all_joint_contacts).astype(np.float16)
        frame_indices = np.array(all_frame_indices, dtype=np.int32)
    else:
        contact = np.zeros((0, 778), dtype=np.float16)
        contact_joint = np.zeros((0, 21), dtype=np.float16)
        frame_indices = np.zeros((0,), dtype=np.int32)

    np.savez(
        output_path,
        contact=contact,
        contact_joint=contact_joint,
        frame_indices=frame_indices,
        detector=np.array(detector_name),
    )

    logging.info(
        f"{os.path.basename(video_path)}: {len(frame_indices)}/{total_frames} frames "
        f"({len(frame_indices)/max(total_frames,1)*100:.1f}% detected)"
    )
    return True


def main():
    parser = argparse.ArgumentParser(description='Batch HACO contact annotation for Ego4D')
    parser.add_argument('--backbone', type=str, default='hamer',
                        choices=['hamer', 'vit-l-16', 'vit-b-16', 'vit-s-16', 'handoccnet',
                                 'hrnet-w48', 'hrnet-w32', 'resnet-152', 'resnet-101',
                                 'resnet-50', 'resnet-34', 'resnet-18'])
    parser.add_argument('--detector', type=str, default='mediapipe',
                        choices=['wilor', 'mediapipe'])
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing Ego4D mp4 videos')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for NPZ files')
    parser.add_argument('--num_workers', type=int, default=1,
                        help='Total number of workers for sharding')
    parser.add_argument('--worker_id', type=int, default=0,
                        help='This worker ID (0-indexed)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for GPU inference')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='GPU device ID')
    args = parser.parse_args()

    # Set GPU before any CUDA operations
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format=f'[W{args.worker_id}] %(asctime)s %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
    )
    logging.info(f"Device: {device} (GPU {args.gpu_id})")

    # Load config
    from lib.core.config import cfg, update_config
    update_config(backbone_type=args.backbone, exp_dir='experiments_batch')

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Get video list, exclude already processed, then balance across workers
    all_videos = sorted([
        f for f in os.listdir(args.input_dir)
        if f.lower().endswith(('.mp4', '.avi', '.mov'))
    ])
    video_files = [
        f for f in all_videos
        if not os.path.exists(os.path.join(args.output_dir, os.path.splitext(f)[0] + '.npz'))
    ]
    logging.info(f"Total videos: {len(all_videos)}, remaining: {len(video_files)}")

    if not video_files:
        logging.info("All videos already processed.")
        return

    assignments, worker_loads, _ = get_balanced_assignments(
        video_files, args.input_dir, args.num_workers,
    )
    my_videos = assignments[args.worker_id]
    logging.info(
        f"Assigned {len(my_videos)} videos "
        f"({worker_loads[args.worker_id]} frames, "
        f"min={min(worker_loads)} max={max(worker_loads)})"
    )

    # Initialize detector
    if args.detector == 'mediapipe':
        from mediapipe.tasks.python import vision, BaseOptions
        base_options = BaseOptions(model_asset_path=cfg.MODEL.hand_landmarker_path)
        hand_options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
        detector = vision.HandLandmarker.create_from_options(hand_options)
        detect_fn = lambda img: detect_right_hand_mediapipe(img, detector)
    elif args.detector == 'wilor':
        from ultralytics import YOLO
        detector = YOLO('data/base_data/demo_data/wilor_detector.pt')
        detect_fn = lambda img: detect_right_hand_wilor(img, detector)

    # Load model
    from lib.models.model import HACO
    model = HACO().to(device)
    model.eval()
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['state_dict'])
    logging.info("Model loaded")

    # Process videos
    processed = 0
    failed = 0
    start_time = time.time()

    for video_name in tqdm(my_videos, desc=f"Worker {args.worker_id}"):
        video_uuid = os.path.splitext(video_name)[0]
        output_path = os.path.join(args.output_dir, f"{video_uuid}.npz")

        video_path = os.path.join(args.input_dir, video_name)

        try:
            success = process_video(
                video_path, output_path, model, detect_fn,
                device, args.batch_size, cfg.MODEL.backbone_type,
                args.detector,
            )
            if success:
                processed += 1
            else:
                failed += 1
        except Exception as e:
            logging.error(f"Failed on {video_name}: {e}", exc_info=True)
            failed += 1

    elapsed = time.time() - start_time
    logging.info(
        f"Done in {elapsed/3600:.1f}h. "
        f"Processed: {processed}, Failed: {failed}"
    )


if __name__ == '__main__':
    main()
