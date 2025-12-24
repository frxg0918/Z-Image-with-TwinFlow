export CUDA_VISIBLE_DEVICES=2
# *[Specify the WANDB API key]
export WANDB_BASE_URL=https://api.bandw.top
export WANDB_API_KEY='e93e9915028934cd0ecb2f0863386b4eb7b6abb9'

accelerate launch --main_process_port 51325 \
  ./train.py \
  --dataset_base_path data/example_image_dataset \
  --dataset_metadata_path data/example_image_dataset/metadata.csv \
  --height 512 \
  --width 512 \
  --dataset_repeat 2000 \
  --model_id_with_origin_paths "Tongyi-MAI/Z-Image-Turbo:transformer/*.safetensors,Tongyi-MAI/Z-Image-Turbo:text_encoder/*.safetensors,Tongyi-MAI/Z-Image-Turbo:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 4e-5 \
  --num_epochs 1 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./runs" \
  --lora_base_model "dit" \
  --lora_target_modules "all-linear" \
  --lora_checkpoint "./models/train/Z-Image-Turbo_lora/epoch-0.safetensors" \
  --lora_rank 64 \
  --dataset_num_workers 8 \
  --task "twinflow" \
  --max_grad_norm 1.0 \
  --weight_decay 0.0 \
  --batch_size 1 \
  # --wandb_project "Z-Image" \
  # --use_gradient_checkpointing \
  # --lora_target_modules "to_q,to_k,to_v,to_out.0,w1,w2,w3,t_embedder.mlp.*"
  # --max_pixels 262144 \
    # --output_path "./models/train/Z-Image-Turbo_lora" \
