from transformers import DeiTConfig, DeiTImageProcessor

from optimum.rbln import RBLNDeiTForImageClassificationWithTeacher, RBLNDeiTForImageClassificationWithTeacherConfig


def _image_size(processor, rbln_config=None):
    rbln_config = rbln_config or RBLNDeiTForImageClassificationWithTeacherConfig()
    config = DeiTConfig(image_size=384)
    rbln_config = RBLNDeiTForImageClassificationWithTeacher._update_rbln_config(
        preprocessors=[processor], model=None, model_config=config, rbln_config=rbln_config
    )
    return rbln_config.image_size


def test_image_size_prefers_center_crop_size():
    # Mirrors facebook/deit-base-distilled-patch16-384: resize to 438, then center-crop to 384.
    processor = DeiTImageProcessor(size={"height": 438, "width": 438}, crop_size={"height": 384, "width": 384})
    assert _image_size(processor) == (384, 384)


def test_image_size_uses_size_without_center_crop():
    processor = DeiTImageProcessor(
        size={"height": 224, "width": 224}, crop_size={"height": 192, "width": 192}, do_center_crop=False
    )
    assert _image_size(processor) == (224, 224)


def test_explicit_image_size_is_kept():
    processor = DeiTImageProcessor(size={"height": 438, "width": 438}, crop_size={"height": 384, "width": 384})
    rbln_config = RBLNDeiTForImageClassificationWithTeacherConfig(image_size=320)
    assert _image_size(processor, rbln_config) == 320
