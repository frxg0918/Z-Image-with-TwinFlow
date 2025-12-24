from diffsynth.pipelines.z_image import ZImagePipeline, ModelConfig
import torch
import os

pipe = ZImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="tokenizer/"),
)

# 配置选项 20251223-071713
model_path = "./runs/20251222-082458/models/epoch-0.safetensors"
model_paths = ["./runs/20251222-103748/models/epoch-0.safetensors"]
model_paths = ["./runs/20251223-071713/models/epoch-0.safetensors"]
model_paths = ["./runs/20251223-072144/models/epoch-0.safetensors"]
# prompt = "dog,white and brown dog, sitting on wall, under pink flowers"
prompt = "a dog"
seed = 42

for model_path in model_paths:
    pipe.load_lora(pipe.dit, model_path)

    save_dir = os.path.join(model_path.split("/")[0], model_path.split("/")[1], model_path.split("/")[2], "test_samples")
    os.makedirs(save_dir, exist_ok=True)
    steps_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 30]
    for steps in steps_list:
        image = pipe(prompt=prompt, seed=seed, rand_device="cuda", num_inference_steps=steps, height=512, width=512)
        image.save(os.path.join(save_dir, f"image_step{steps}.jpg"))
