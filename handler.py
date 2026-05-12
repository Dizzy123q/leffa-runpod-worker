import runpod
import base64
import io
import numpy as np
from PIL import Image
from leffa.transform import LeffaTransform
from leffa.model import LeffaModel
from leffa.inference import LeffaInference
from leffa_utils.utils import resize_and_center, get_agnostic_mask_hd
from preprocess.humanparsing.run_parsing import Parsing
from preprocess.openpose.run_openpose import OpenPose
from leffa_utils.densepose_predictor import DensePosePredictor

predictor = None

class LeffaPredictor:
    def __init__(self):
        self.parsing = Parsing(
            atr_path="./ckpts/humanparsing/parsing_atr.onnx",
            lip_path="./ckpts/humanparsing/parsing_lip.onnx",
        )
        self.openpose = OpenPose(
            body_model_path="./ckpts/openpose/body_pose_model.pth",
        )
        self.densepose_predictor = DensePosePredictor(
            config_path="./ckpts/densepose/densepose_rcnn_R_50_FPN_s1x.yaml",
            weights_path="./ckpts/densepose/model_final_162be9.pkl",
        )
        vt_model = LeffaModel(
            pretrained_model_name_or_path="./ckpts/stable-diffusion-inpainting",
            pretrained_model="./ckpts/virtual_tryon.pth",
            dtype="float16",
        )
        self.vt_inference = LeffaInference(model=vt_model)

    def predict(self, person_image: Image.Image, garment_image: Image.Image, category: str = "upper_body") -> Image.Image:
        src_image = resize_and_center(person_image, 768, 1024)
        ref_image = resize_and_center(garment_image, 768, 1024)
        src_image_array = np.array(src_image)

        src_image = src_image.convert("RGB")
        model_parse, _ = self.parsing(src_image.resize((384, 512)))
        keypoints = self.openpose(src_image.resize((384, 512)))
        mask = get_agnostic_mask_hd(model_parse, keypoints, category)
        mask = mask.resize((768, 1024))

        src_image_seg_array = self.densepose_predictor.predict_seg(src_image_array)[:, :, ::-1]
        densepose = Image.fromarray(src_image_seg_array)

        transform = LeffaTransform()
        data = {
            "src_image": [src_image],
            "ref_image": [ref_image],
            "mask": [mask],
            "densepose": [densepose],
        }
        data = transform(data)
        output = self.vt_inference(data, num_inference_steps=30, guidance_scale=2.5, seed=42)
        return output["generated_image"][0]

def load_predictor():
    global predictor
    if predictor is None:
        predictor = LeffaPredictor()

def base64_to_image(b64: str) -> Image.Image:
    data = base64.b64decode(b64)
    return Image.open(io.BytesIO(data)).convert("RGB")

def image_to_base64(img: Image.Image) -> str:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

def handler(job):
    input_data = job["input"]
    person_image = base64_to_image(input_data["user_photo"])
    garment_image = base64_to_image(input_data["garment_photo"])
    category = input_data.get("category", "upper_body")
    load_predictor()
    result = predictor.predict(person_image, garment_image, category)
    return {"image": image_to_base64(result)}

runpod.serverless.start({"handler": handler})
