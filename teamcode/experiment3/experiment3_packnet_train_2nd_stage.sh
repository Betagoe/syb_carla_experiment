export CARLA_ROOT=/share/home/u19666033/djy/carla2
export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla/":${PYTHONPATH}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/share/apps/anaconda3/lib
source /share/apps/anaconda3/etc/profile.d/conda.sh
conda activate syb_garage_2
export OMP_NUM_THREADS=8  # Limits pytorch to spawn at most num cpus cores threads
export OPENBLAS_NUM_THREADS=1  # Shuts off numpy multithreading, to avoid threads spawning other threads.

LOG_DIR=/share/home/u19666033/zyb/syb_carla_garage/experiment_data/experiment_3/task_5_stage_2
mkdir -p "$LOG_DIR"
MASK_PATH=/share/home/u19666033/zyb/syb_carla_garage/experiment_data/experiment_3/packnet_mask.pt
mkdir -p "$(dirname "$MASK_PATH")"

torchrun --nnodes=1 --nproc_per_node=4 --max_restarts=0 --rdzv_id=$SLURM_JOB_ID --rdzv_backend=c10d \
    /share/home/u19666033/zyb/syb_carla_garage/team_code/experiment3_packnet_train.py --id bzy_train_e3_gw --use_disk_cache 0 --crop_image 1 --seed 0 --batch_size 16 --lr 3e-4 --setting all \
    --root_dir /share/home/u19666033/syb/pdm_dataset \
    --logdir "$LOG_DIR" \
    --packnet_stage1_epochs 30 --packnet_stage2_epochs 31 --packnet_prune_ratio 0.5 --packnet_mask_path "$MASK_PATH" \
    --use_controller_input_prediction 1 --use_wp_gru 0 --continue_epoch 0 --cpu_cores 32 --use_depth 0 --use_semantic 0 --detect_boxes 1 --freeze_backbone 0 --use_bev_semantic 1 \
    --image_architecture regnety_032 --lidar_architecture regnety_032 --load_file /share/home/u19666033/zyb/syb_carla_garage/experiment_data/experiment_3/task_4_stage_2/bzy_train_e3_ot/model_0060.pth