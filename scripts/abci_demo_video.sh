#!/bin/bash
#PBS -q R1538111
#PBS -P gch51606
#PBS -v RTYPE=rt_HG
#PBS -l select=1
#PBS -l walltime=01:00:00
#PBS -j oe
#PBS -o /home/acg17479bs/HACO_RELEASE/logs/demo_video.log
#PBS -N demo_video

cd /home/acg17479bs/HACO_RELEASE

eval "$(pixi shell-hook)"

python demo_video.py \
    --backbone hamer \
    --detector mediapipe \
    --checkpoint release_checkpoint/haco_neurips_hamer_checkpoint.ckpt \
    --input_path asset/example_videos_test/
