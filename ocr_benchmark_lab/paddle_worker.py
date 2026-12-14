import gc, os, sys
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")
import paddle
from paddlex.inference.models.doc_vlm.modeling import PaddleOCRVLForConditionalGeneration
from paddleocr import PaddleOCRVL

# Stage weight loading on CPU before moving to GPU so PaddleOCR-VL-1.8 fits in 6 GB VRAM
# (avoids PaddleX holding duplicate model + state_dict + fp32 cast buffers on GPU during load).
_orig_from_pretrained = PaddleOCRVLForConditionalGeneration.from_pretrained.__func__
@classmethod
def _cpu_staged_from_pretrained(cls, *args, **kwargs):
    cur = paddle.device.get_device()
    paddle.device.set_device("cpu")
    try:
        model = _orig_from_pretrained(cls, *args, **kwargs)
    finally:
        paddle.device.set_device(cur)
    model = model.to(cur)
    gc.collect()
    paddle.device.synchronize()
    return model
PaddleOCRVLForConditionalGeneration.from_pretrained = _cpu_staged_from_pretrained

pipeline=PaddleOCRVL(pipeline_version='v1.8',device='gpu:0',use_queues=False)
for result in pipeline.predict(input=sys.argv[1]):
    result.save_to_markdown(save_path=sys.argv[2])
