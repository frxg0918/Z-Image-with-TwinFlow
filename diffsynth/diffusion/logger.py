import os, torch
from accelerate import Accelerator

import wandb
import copy
import json

@torch.no_grad()
def validate_model(self, accelerator: Accelerator, model: torch.nn.Module, num_inference_steps: int = 1):
    """
    在训练过程中验证模型，不干扰训练状态
    """
    # 获取模型和管道
    unwrapped_model = accelerator.unwrap_model(model)
    pipe = unwrapped_model.pipe
    
    # 创建独立的调度器实例用于测试，避免影响训练调度器
    test_scheduler = copy.deepcopy(pipe.scheduler)
    
    # 准备文本嵌入
    prompt = "a dog"
    negative_prompt = ""
    
    # 编码提示词
    pipe.load_models_to_device(['text_encoder'])
    prompt_embeds = pipe.units[1].encode_prompt(pipe, prompt, pipe.device)
    if negative_prompt:
        negative_prompt_embeds = pipe.units[1].encode_prompt(pipe, negative_prompt, pipe.device)
    else:
        negative_prompt_embeds = torch.zeros_like(prompt_embeds[0]).unsqueeze(0)
    
    # 使用测试调度器设置推理步数
    test_scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0)
    
    # 初始化 latents
    height, width = 512, 512
    latents = pipe.generate_noise((1, 16, height//8, width//8), seed=42, rand_device="cuda", rand_torch_dtype=pipe.torch_dtype)
    
    # 执行去噪步骤
    pipe.load_models_to_device(pipe.in_iteration_models)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    
    for progress_id, timestep in enumerate(test_scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        
        # 计算目标时间步
        if progress_id + 1 < len(test_scheduler.timesteps):
            target_timestep = test_scheduler.timesteps[progress_id + 1].unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        else:
            target_timestep = torch.zeros_like(timestep)
        
        # 模型前向传播
        noise_pred = pipe.cfg_guided_model_fn(
            pipe.model_fn, 1.0,  # cfg_scale=1.0
            {"latents": latents}, 
            {"prompt_embeds": prompt_embeds}, 
            {"prompt_embeds": negative_prompt_embeds},
            **models, timestep=timestep, progress_id=progress_id, target_timestep=target_timestep
        )
        
        # 执行一步去噪，使用测试调度器
        latents = pipe.step(test_scheduler, progress_id=progress_id, noise_pred=noise_pred, latents=latents)
    
    # 解码图像
    pipe.load_models_to_device(['vae_decoder'])
    image_tensor = pipe.vae_decoder(latents)
    image = pipe.vae_output_to_image(image_tensor)
    
    # 保存图像
    output_dir = os.path.join("./twinflow", "validation_samples")
    os.makedirs(output_dir, exist_ok=True)
    image_path = os.path.join(output_dir, f"test_valid_{self.num_steps}_step{num_inference_steps}.jpg")
    image.save(image_path)
    
    return image_path

class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x, args = None, accelerator: Accelerator = None):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0

        if accelerator.is_main_process:
            self.run_name = wandb.run.name
            self.output_dir = os.path.join(self.output_path, self.run_name)
            # os.makedirs(output_dir, exist_ok=True)
            self.validation_samples_dir = os.path.join(self.output_dir, "validation_samples")
            os.makedirs(self.validation_samples_dir, exist_ok=True)
            self.models_dir = os.path.join(self.output_dir, "models")
            os.makedirs(self.models_dir, exist_ok=True)

            # 如果提供了args，则保存配置
            if args is not None:
                self.save_args_config(args)
    def save_args_config(self, args):
        """
        保存命令行参数配置
        """
        # 将args对象转换为字典
        if hasattr(args, '__dict__'):
            args_dict = vars(args)
        else:
            args_dict = dict(args) if isinstance(args, dict) else {}
        
        # 保存配置到文件
        config_path = os.path.join(self.output_dir, "config.json")
        with open(config_path, 'w') as f:
            json.dump(args_dict, f, indent=2, default=str)
        
        # 如果有wandb，也记录到wandb
        if wandb.run is not None:
            wandb.run.config.update(args_dict)

    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, loss_components=None):
        accelerator.wait_for_everyone()
        self.num_steps += 1
        image_path = None
        if save_steps is not None and self.num_steps % save_steps == 0 and accelerator.is_main_process:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        if (self.num_steps-1) % 50 == 0 and accelerator.is_main_process:
            model.eval()
            num_inference_steps=1
            
            image = accelerator.unwrap_model(model).pipe(prompt="a dog", seed=42, rand_device="cuda", num_inference_steps=num_inference_steps, height=512, width=512)
            accelerator.unwrap_model(model).pipe.scheduler.set_timesteps(num_inference_steps=1000) # 重要！重新设置调度器步数，防止影响训练
            # image = infer_and_save(accelerator, model, prompt="a dog", seed=42, rand_device="cuda", num_inference_steps=num_inference_steps, height=512, width=512)
            # Create output directory if it doesn't exist

            # run_name = wandb.run.name
            # output_dir = os.path.join(self.output_path, run_name, "validation_samples")
            # os.makedirs(output_dir, exist_ok=True)
            
            image_path = os.path.join(self.validation_samples_dir, f"test_valid_{self.num_steps}_step{num_inference_steps}.jpg")
            image.save(image_path)
                
            model.train()
        
        # Log to wandb if available
        if accelerator.is_main_process and wandb.run is not None:
            log_dict = {
                "validation_sample": wandb.Image(image_path) if image_path is not None else None,
                "step": self.num_steps
            }
            # Add loss components if available
            if loss_components is not None:
                log_dict.update(loss_components)
            wandb.log(log_dict)



    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)

            path = os.path.join(self.models_dir, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
