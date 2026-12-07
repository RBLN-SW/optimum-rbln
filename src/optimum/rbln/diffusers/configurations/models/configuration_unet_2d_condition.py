# Copyright 2025 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

from ....configuration_utils import RBLNModelConfig


class RBLNUNet2DConditionModelConfig(RBLNModelConfig):
    """
    Configuration class for RBLN UNet2DCondition models.

    This class inherits from RBLNModelConfig and provides specific configuration options
    for UNet2DCondition models used in diffusion-based image generation.
    """

    subclass_non_save_attributes = ["_batch_size_is_specified", "nested_compile_region"]

    def __init__(
        self,
        batch_size: int | None = None,
        sample_size: tuple[int, int] | None = None,
        in_channels: int | None = None,
        cross_attention_dim: int | None = None,
        use_additional_residuals: bool | None = None,
        max_seq_len: int | None = None,
        in_features: int | None = None,
        text_model_hidden_size: int | None = None,
        image_model_hidden_size: int | None = None,
        nested_compile_region: bool = False,
        **kwargs: Any,
    ):
        """
        Args:
            batch_size (int | None): The batch size for inference. Defaults to 1.
            sample_size (tuple[int, int] | None): The spatial dimensions (height, width) of the generated samples.
                If an integer is provided, it's used for both height and width.
            in_channels (int | None): Number of input channels for the UNet.
            cross_attention_dim (int | None): Dimension of the cross-attention features.
            use_additional_residuals (bool | None): Whether to use additional residual connections in the model.
            max_seq_len (int | None): Maximum sequence length for text inputs when used with cross-attention.
            in_features (int | None): Number of input features for the model.
            text_model_hidden_size (int | None): Hidden size of the text encoder model.
            image_model_hidden_size (int | None): Hidden size of the image encoder model.
            nested_compile_region (bool): Preserve repeated blocks as nested compile regions using strict export.
                Only transformer blocks in a stack of at least 10 (e.g. SDXL) are marked; models without
                such a stack compile with the default trace. Defaults to False. This compile-time option is not saved in `rbln_config.json`
                and does not guarantee that the compiler forms a loop.
            kwargs: Additional arguments passed to the parent RBLNModelConfig.

        Raises:
            ValueError: If batch_size is not a positive integer.
        """
        super().__init__(**kwargs)
        self.nested_compile_region = nested_compile_region
        self._batch_size_is_specified = batch_size is not None

        self.batch_size = batch_size or 1
        if not isinstance(self.batch_size, int) or self.batch_size < 0:
            raise ValueError(f"batch_size must be a positive integer, got {self.batch_size}")

        self.in_channels = in_channels
        self.cross_attention_dim = cross_attention_dim
        self.use_additional_residuals = use_additional_residuals
        self.max_seq_len = max_seq_len
        self.in_features = in_features
        self.text_model_hidden_size = text_model_hidden_size
        self.image_model_hidden_size = image_model_hidden_size

        self.sample_size = sample_size
        if isinstance(sample_size, int):
            self.sample_size = (sample_size, sample_size)

    @property
    def batch_size_is_specified(self):
        return self._batch_size_is_specified


__all__ = [
    "RBLNUNet2DConditionModelConfig",
]
