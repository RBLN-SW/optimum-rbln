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

from ...configuration_generic import RBLNModelForImageClassificationConfig


class RBLNDeiTForImageClassificationConfig(RBLNModelForImageClassificationConfig):
    """
    Configuration class for RBLNDeiTForImageClassification.

    This configuration class stores the configuration parameters specific to
    RBLN-optimized Data-efficient Image Transformer (DeiT) models for image classification tasks.
    """


class RBLNDeiTForImageClassificationWithTeacherConfig(RBLNDeiTForImageClassificationConfig):
    """
    Configuration class for RBLNDeiTForImageClassificationWithTeacher.

    This configuration class stores the configuration parameters specific to
    RBLN-optimized distilled Data-efficient Image Transformer (DeiT) models for image classification tasks.
    """


__all__ = [
    "RBLNDeiTForImageClassificationConfig",
    "RBLNDeiTForImageClassificationWithTeacherConfig",
]
