#!/bin/bash
#PBS -q R1538111
#PBS -P gch51606
#PBS -v RTYPE=rt_HF
#PBS -l select=1
#PBS -l walltime=72:00:00
#PBS -j oe
#PBS -o /home/acg17479bs/HACO_RELEASE/logs/batch_contact_ego4d.log
#PBS -N batch_contact_ego4d

cd /home/acg17479bs/HACO_RELEASE

eval "$(pixi shell-hook)"

# Configuration
INPUT_DIR="/groups/gch51606/dataset/vitra/Video/Ego4D_root"
OUTPUT_DIR="/groups/gch51606/dataset/vitra/Annotation/haco_contact"
CHECKPOINT="release_checkpoint/haco_neurips_hamer_checkpoint.ckpt"
NUM_WORKERS=24   # 3 workers per GPU x 8 GPUs
BATCH_SIZE=32

mkdir -p "${OUTPUT_DIR}"
mkdir -p logs

echo "============================================"
echo "Batch HACO Contact Annotation for Ego4D"
echo "Start: $(date)"
echo "Input:   ${INPUT_DIR}"
echo "Output:  ${OUTPUT_DIR}"
echo "Workers: ${NUM_WORKERS} (3 per GPU x 8 GPUs)"
echo "============================================"

# Launch workers (3 per GPU x 8 GPUs = 24 parallel processes)
for worker_id in $(seq 0 $((NUM_WORKERS - 1))); do
    gpu_id=$((worker_id % 8))
    CUDA_VISIBLE_DEVICES=${gpu_id} python scripts/batch_contact_ego4d.py \
        --backbone hamer \
        --detector mediapipe \
        --checkpoint "${CHECKPOINT}" \
        --input_dir "${INPUT_DIR}" \
        --output_dir "${OUTPUT_DIR}" \
        --num_workers ${NUM_WORKERS} \
        --worker_id ${worker_id} \
        --batch_size ${BATCH_SIZE} \
        --gpu_id ${gpu_id} \
        > "logs/worker_${worker_id}.log" 2>&1 &
    echo "Launched worker ${worker_id} on GPU ${gpu_id} (PID: $!)"
done

echo "All ${NUM_WORKERS} workers launched. Waiting for completion..."
wait
echo "All workers completed at $(date)"
