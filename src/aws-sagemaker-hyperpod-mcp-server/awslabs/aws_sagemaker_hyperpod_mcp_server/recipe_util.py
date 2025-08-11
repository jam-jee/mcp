

class Recipe:
    def __init__(self, source: str, model: str, size: str, seq_length: int,
                 nodes: int, instance: str, accelerator: str, recipe_path: str,
                 script_path: str, task: str = "pre-training", method: str = None):
        self.source = source
        self.model = model
        self.size = size
        self.seq_length = seq_length
        self.nodes = nodes
        self.instance = instance
        self.accelerator = accelerator
        self.recipe_path = recipe_path
        self.script_path = script_path
        self.task = task
        self.method = method

def load_recipes():
    # Pre-training recipes
    pre_training = [
        # Llama 3.2 models
        Recipe("Hugging Face", "Llama 3.2", "11b", 8192, 4, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_2_11b_seq8k_gpu_p5x4_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_2_11b_seq8k_gpu_p5x4_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.2", "90b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_2_90b_seq8k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_2_90b_seq8k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.2", "1b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_2_1b_seq8k_gpu_p5x1_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_2_1b_seq8k_gpu_p5x1_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.2", "3b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_2_3b_seq8k_gpu_p5x1_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_2_3b_seq8k_gpu_p5x1_pretrain.sh"),

        # Llama 3.1 models
        Recipe("Hugging Face", "Llama 3.1", "70b", 16384, 32, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_70b_seq16k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq16k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "70b", 16384, 64, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_70b_seq16k_gpu_p5x64_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq16k_gpu_p5x64_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "70b", 16384, 128, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_70b_seq16k_gpu_p5x128_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq16k_gpu_p5x128_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "70b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_70b_seq8k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq8k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "70b", 8192, 64, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_70b_seq8k_gpu_p5x64_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq8k_gpu_p5x64_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "70b", 8192, 128, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_70b_seq8k_gpu_p5x128_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq8k_gpu_p5x128_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "8b", 16384, 16, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_8b_seq16k_gpu_p5x16_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq16k_gpu_p5x16_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "8b", 16384, 32, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_8b_seq16k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq16k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "8b", 8192, 16, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_8b_seq8k_gpu_p5x16_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_gpu_p5x16_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3.1", "8b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "llama/hf_llama3_8b_seq8k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_gpu_p5x32_pretrain.sh"),

        # Llama 3 models
        Recipe("Hugging Face", "Llama 3", "70b", 8192, 16, "ml.trn1.32xlarge", "TRN",
               "llama/hf_llama3_70b_seq8k_trn1x16_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq8k_trn1x16_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3", "8b", 8192, 4, "ml.trn1.32xlarge", "TRN",
               "llama/hf_llama3_8b_seq8k_trn1x4_pretrain.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_trn1x4_pretrain.sh"),
        Recipe("Hugging Face", "Llama 3", "70b", 8192, 1, "ml.p4d.24xlarge", "GPU A100",
               "llama/p4_hf_llama3_70b_seq8k_gpu.yaml",
               "launcher_scripts/llama/p4_run_hf_llama3_70b_seq8k_gpu.sh"),

        # Megatron
        Recipe("Megatron", "Llama 3.1", "8b", 8192, 16, "ml.p5.48xlarge", "GPU H100",
               "llama/megatron_llama3_1_8b_nemo.yaml", "-"),

        # Mistral models
        Recipe("Hugging Face", "Mistral", "7b", 16384, 16, "ml.p5.48xlarge", "GPU H100",
               "mistral/hf_mistral_7b_seq16k_gpu_p5x16_pretrain.yaml",
               "launcher_scripts/mistral/run_hf_mistral_7b_seq16k_gpu_p5x16_pretrain.sh"),
        Recipe("Hugging Face", "Mistral", "7b", 16384, 32, "ml.p5.48xlarge", "GPU H100",
               "mistral/hf_mistral_7b_seq16k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/mistral/run_hf_mistral_7b_seq16k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Mistral", "7b", 8192, 16, "ml.p5.48xlarge", "GPU H100",
               "mistral/hf_mistral_7b_seq8k_gpu_p5x16_pretrain.yaml",
               "launcher_scripts/mistral/run_hf_mistral_7b_seq8k_gpu_p5x16_pretrain.sh"),
        Recipe("Hugging Face", "Mistral", "7b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "mistral/hf_mistral_7b_seq8k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/mistral/run_hf_mistral_7b_seq8k_gpu_p5x32_pretrain.sh"),

        # Mixtral models
        Recipe("Hugging Face", "Mixtral", "22b", 16384, 32, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x22b_seq16k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x22b_seq16k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "22b", 16384, 64, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x22b_seq16k_gpu_p5x64_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x22b_seq16k_gpu_p5x64_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "22b", 16384, 128, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x22b_seq16k_gpu_p5x128_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x22b_seq16k_gpu_p5x128_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "22b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x22b_seq8k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x22b_seq8k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "22b", 8192, 64, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x22b_seq8k_gpu_p5x64_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x22b_seq8k_gpu_p5x64_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "22b", 8192, 128, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x22b_seq8k_gpu_p5x128_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x22b_seq8k_gpu_p5x128_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "7b", 16384, 16, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x7b_seq16k_gpu_p5x16_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x7b_seq16k_gpu_p5x16_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "7b", 16384, 32, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x7b_seq16k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x7b_seq16k_gpu_p5x32_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "7b", 8192, 16, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x7b_seq8k_gpu_p5x16_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x7b_seq8k_gpu_p5x16_pretrain.sh"),
        Recipe("Hugging Face", "Mixtral", "7b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "mixtral/hf_mixtral_8x7b_seq8k_gpu_p5x32_pretrain.yaml",
               "launcher_scripts/mixtral/run_hf_mixtral_8x7b_seq8k_gpu_p5x32_pretrain.sh"),
    ]

    # Fine-tuning recipes
    fine_tuning = [
        # Llama models
        Recipe("Hugging Face", "Llama 3", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_8b_seq8k_gpu_lora.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 3", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_8b_seq8k_gpu_fine_tuning.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "Llama 3", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_8b_seq8k_gpu_dpo.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_gpu_dpo.sh", "fine-tuning", "DPO"),
        Recipe("Hugging Face", "Llama 3", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_8b_seq8k_gpu_ppo.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq8k_gpu_ppo.sh", "fine-tuning", "PPO"),
        Recipe("Hugging Face", "Llama 3", "8b", 16384, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_8b_seq16k_gpu_lora.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq16k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 3", "8b", 16384, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_8b_seq16k_gpu_fine_tuning.yaml",
               "launcher_scripts/llama/run_hf_llama3_8b_seq16k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "Llama 3", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_70b_seq8k_gpu_lora.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 3", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_70b_seq8k_gpu_fine_tuning.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq8k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "Llama 3", "70b", 16384, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_70b_seq16k_gpu_lora.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq16k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 3", "70b", 16384, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_70b_seq16k_gpu_fine_tuning.yaml",
               "launcher_scripts/llama/run_hf_llama3_70b_seq16k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "Llama 3.3", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_3_70b_seq8k_gpu_lora.yaml",
               "launcher_scripts/llama/run_hf_llama3_3_70b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 3.3", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_3_70b_seq8k_gpu_fine_tuning.yaml",
               "launcher_scripts/llama/run_hf_llama3_3_70b_seq8k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "Llama 3.3", "70b", 16384, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_3_70b_seq16k_gpu_lora.yaml",
               "launcher_scripts/llama/run_hf_llama3_3_70b_seq16k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 3.3", "70b", 16384, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama3_3_70b_seq16k_gpu_fine_tuning.yaml",
               "launcher_scripts/llama/run_hf_llama3_3_70b_seq16k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "Llama 4", "17b", 8192, 4, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama4_17b_16e_seq8k_gpu_lora_text_to_text.yaml",
               "launcher_scripts/llama/run_hf_llama4_17b_16e_seq8k_gpu_lora_text_to_text.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 4", "17b", 8192, 4, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama4_17b_16e_seq8k_gpu_lora_multimodal_finetuning.yaml",
               "launcher_scripts/llama/run_hf_llama4_17b_16e_seq8k_gpu_lora_multimodal_finetuning.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 4", "17b", 4096, 4, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama4_17b_16e_seq4k_gpu_lora_text_to_text.yaml",
               "launcher_scripts/llama/run_hf_llama4_17b_16e_seq4k_gpu_lora_text_to_text.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Llama 4", "17b", 4096, 4, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/llama/hf_llama4_17b_16e_seq4k_gpu_lora_multimodal_finetuning.yaml",
               "launcher_scripts/llama/run_hf_llama4_17b_16e_seq4k_gpu_lora_multimodal_finetuning.sh", "fine-tuning", "LoRA"),

        # DeepSeek models
        Recipe("Hugging Face", "DeepSeek R1", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_8b_seq8k_gpu_lora.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_8b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "DeepSeek R1", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_8b_seq8k_gpu_fine_tuning.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_8b_seq8k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "DeepSeek R1", "8b", 16384, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_8b_seq16k_gpu_lora.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_8b_seq16k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "DeepSeek R1", "8b", 16384, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_8b_seq16k_gpu_fine_tuning.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_8b_seq16k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "DeepSeek R1", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_70b_seq8k_gpu_lora.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_70b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "DeepSeek R1", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_70b_seq8k_gpu_fine_tuning.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_70b_seq8k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "DeepSeek R1", "70b", 16384, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_70b_seq16k_gpu_lora.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_70b_seq16k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "DeepSeek R1", "70b", 16384, 8, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_distilled_llama_70b_seq16k_gpu_fine_tuning.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_distilled_llama_70b_seq16k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
        Recipe("Hugging Face", "DeepSeek R1", "671b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_671b_seq8k_gpu_qlora.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_671b_seq8k_gpu_qlora.sh", "fine-tuning", "QLoRA"),
        Recipe("Hugging Face", "DeepSeek R1", "671b", 8192, 32, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/deepseek/hf_deepseek_r1_671b_seq8k_gpu_lora.yaml",
               "launcher_scripts/deepseek/run_hf_deepseek_r1_671b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),

        # Nova models
        Recipe("Hugging Face", "Nova Micro", "1.8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/nova/hf_nova_micro_1_8b_seq8k_gpu_lora.yaml",
               "launcher_scripts/nova/run_hf_nova_micro_1_8b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Nova Lite", "7b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/nova/hf_nova_lite_7b_seq8k_gpu_lora.yaml",
               "launcher_scripts/nova/run_hf_nova_lite_7b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Nova Pro", "12b", 8192, 2, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/nova/hf_nova_pro_12b_seq8k_gpu_lora.yaml",
               "launcher_scripts/nova/run_hf_nova_pro_12b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),

        # Mistral models
        Recipe("Hugging Face", "Mistral", "7b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/mistral/hf_mistral_7b_seq8k_gpu_lora.yaml",
               "launcher_scripts/mistral/run_hf_mistral_7b_seq8k_gpu_lora.sh", "fine-tuning", "LoRA"),
        Recipe("Hugging Face", "Mistral", "7b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "fine-tuning/mistral/hf_mistral_7b_seq8k_gpu_fine_tuning.yaml",
               "launcher_scripts/mistral/run_hf_mistral_7b_seq8k_gpu_fine_tuning.sh", "fine-tuning", "Full"),
    ]

    # Evaluation recipes
    evaluation = [
        # Llama models
        Recipe("Hugging Face", "Llama 3", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "evaluation/llama/hf_llama3_8b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_llama3_8b_seq8k_gpu_eval.sh", "evaluation"),
        Recipe("Hugging Face", "Llama 3", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "evaluation/llama/hf_llama3_70b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_llama3_70b_seq8k_gpu_eval.sh", "evaluation"),
        Recipe("Hugging Face", "Llama 4", "17b", 8192, 4, "ml.p5.48xlarge", "GPU H100",
               "evaluation/llama/hf_llama4_17b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_llama4_17b_seq8k_gpu_eval.sh", "evaluation"),

        # DeepSeek models
        Recipe("Hugging Face", "DeepSeek R1", "8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "evaluation/deepseek/hf_deepseek_r1_8b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_deepseek_r1_8b_seq8k_gpu_eval.sh", "evaluation"),
        Recipe("Hugging Face", "DeepSeek R1", "70b", 8192, 8, "ml.p5.48xlarge", "GPU H100",
               "evaluation/deepseek/hf_deepseek_r1_70b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_deepseek_r1_70b_seq8k_gpu_eval.sh", "evaluation"),

        # Mistral models
        Recipe("Hugging Face", "Mistral", "7b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "evaluation/mistral/hf_mistral_7b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_mistral_7b_seq8k_gpu_eval.sh", "evaluation"),

        # Nova models
        Recipe("Hugging Face", "Nova Micro", "1.8b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "evaluation/nova/hf_nova_micro_1_8b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_nova_micro_1_8b_seq8k_gpu_eval.sh", "evaluation"),
        Recipe("Hugging Face", "Nova Lite", "7b", 8192, 1, "ml.p5.48xlarge", "GPU H100",
               "evaluation/nova/hf_nova_lite_7b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_nova_lite_7b_seq8k_gpu_eval.sh", "evaluation"),
        Recipe("Hugging Face", "Nova Pro", "12b", 8192, 2, "ml.p5.48xlarge", "GPU H100",
               "evaluation/nova/hf_nova_pro_12b_seq8k_gpu_eval.yaml",
               "launcher_scripts/evaluation/run_hf_nova_pro_12b_seq8k_gpu_eval.sh", "evaluation"),
    ]

    return pre_training + fine_tuning + evaluation