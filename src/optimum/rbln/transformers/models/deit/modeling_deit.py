# Copyright 2026 Rebellions Inc. All rights reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at:

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from transformers.modeling_outputs import ImageClassifierOutput
from transformers.models.deit.modeling_deit import DeiTForImageClassificationWithTeacherOutput

from ...configuration_generic import RBLNImageModelConfig
from ...modeling_generic import RBLNModelForImageClassification


if TYPE_CHECKING:
    from transformers import PretrainedConfig, PreTrainedModel

    from ....modeling_base import Preprocessor


class RBLNDeiTForImageClassification(RBLNModelForImageClassification):
    """
    RBLN optimized Data-efficient Image Transformer (DeiT) model for image classification tasks.

    This class provides hardware-accelerated inference for DeiT models on RBLN devices,
    classifying images from the final hidden state of the class token.
    """

    # Processors resize to `size` then center-crop to `crop_size`; the model only accepts the cropped
    # resolution (position embeddings are not interpolated), so prefer `crop_size` over `size`.
    @classmethod
    def _update_rbln_config(
        cls,
        preprocessors: Sequence["Preprocessor"] | None,
        model: "PreTrainedModel",
        model_config: "PretrainedConfig",
        rbln_config: RBLNImageModelConfig,
    ) -> RBLNImageModelConfig:
        if rbln_config.image_size is None:
            for processor in preprocessors or []:
                crop_size = getattr(processor, "crop_size", None)
                if getattr(processor, "do_center_crop", False) and crop_size is not None:
                    if all(key in crop_size and crop_size[key] is not None for key in ["height", "width"]):
                        rbln_config.image_size = (crop_size["height"], crop_size["width"])
                        break

        return super()._update_rbln_config(
            preprocessors=preprocessors,
            model=model,
            model_config=model_config,
            rbln_config=rbln_config,
        )

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> ImageClassifierOutput | tuple:
        """
        Forward pass for the RBLN-optimized DeiT model for image classification.

        Args:
            pixel_values (torch.FloatTensor of shape (batch_size, channels, height, width)):
                The tensors corresponding to the input images.

        Returns:
            The model outputs. If return_dict=False is passed, returns a tuple of tensors. Otherwise, returns an ImageClassifierOutput object.
        """
        return super().forward(pixel_values, **kwargs)


class RBLNDeiTForImageClassificationWithTeacher(RBLNDeiTForImageClassification):
    """
    RBLN optimized distilled Data-efficient Image Transformer (DeiT) model for image classification tasks.

    This class provides hardware-accelerated inference for distilled DeiT models on RBLN devices.
    The prediction is the average of the class-token head and the distillation-token head.
    """

    def forward(self, pixel_values: torch.Tensor, **kwargs) -> DeiTForImageClassificationWithTeacherOutput | tuple:
        """
        Forward pass for the RBLN-optimized distilled DeiT model for image classification.

        Args:
            pixel_values (torch.FloatTensor of shape (batch_size, channels, height, width)):
                The tensors corresponding to the input images.

        Returns:
            The model outputs. If return_dict=False is passed, returns a tuple of tensors. Otherwise, returns a
            DeiTForImageClassificationWithTeacherOutput object with `logits`, `cls_logits` and `distillation_logits`.
        """
        return super().forward(pixel_values, **kwargs)


__all__ = [
    "RBLNDeiTForImageClassification",
    "RBLNDeiTForImageClassificationWithTeacher",
]
