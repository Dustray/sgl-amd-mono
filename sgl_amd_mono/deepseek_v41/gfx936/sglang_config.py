# SPDX-License-Identifier: Apache-2.0
"""Process-local config registration for the DTK SGLang loader."""

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


class DeepseekV41TextConfig(PretrainedConfig):
    model_type = "deepseek_v41_text"
    base_config_key = "text_config"
    rope_parameters = None

    def __init__(self, max_position_embeddings=None, **kwargs):
        # Transformers standardizes YaRN before assigning the remaining kwargs.
        self.max_position_embeddings = max_position_embeddings
        super().__init__(**kwargs)


class DeepseekV41VisionConfig(PretrainedConfig):
    model_type = "deepseek_v41_vision"
    base_config_key = "vision_config"


class DeepseekV41Config(PretrainedConfig):
    model_type = "deepseek_v41"
    sub_configs = {
        "text_config": DeepseekV41TextConfig,
        "vision_config": DeepseekV41VisionConfig,
    }

    def __init__(self, text_config=None, vision_config=None, **kwargs):
        super().__init__(**kwargs)
        self.text_config = (
            DeepseekV41TextConfig(**text_config)
            if isinstance(text_config, dict)
            else text_config
        )
        self.vision_config = (
            DeepseekV41VisionConfig(**vision_config)
            if isinstance(vision_config, dict)
            else vision_config
        )


def register_config() -> None:
    """Call before SGLang's get_config in each process that reads the checkpoint."""
    if DeepseekV41Config.model_type not in CONFIG_MAPPING:
        AutoConfig.register(DeepseekV41Config.model_type, DeepseekV41Config)
