import runpod
import base64
import io
import os
import torch
from PIL import Image, ImageOps
from vllm import LLM, SamplingParams
from vllm.model_executor.models.registry import ModelRegistry
from pdf_utils import pdf_to_images

os.environ["VLLM_USE_V1"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"

print("Registering custom model...")
from deepseek_ocr2 import DeepseekOCR2ForCausalLM
ModelRegistry.register_model("DeepseekOCR2ForCausalLM", DeepseekOCR2ForCausalLM)
print("Model registered successfully")

engine = None

def initialize_engine():
    global engine
    if engine is not None:
        return engine

    print("Initializing vLLM engine...")
    engine = LLM(
        model="deepseek-ai/deepseek-ocr-2",
        hf_overrides={"architectures": ["DeepseekOCR2ForCausalLM"]},
        dtype="bfloat16",
        max_model_len=8192,
        enforce_eager=False,
        trust_remote_code=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.75,
    )
    print("Engine initialized successfully")
    return engine

def load_image_from_base64(image_data):
    if image_data.startswith("data:image"):
        image_data = image_data.split(",")[1]

    image_bytes = base64.b64decode(image_data)
    image = Image.open(io.BytesIO(image_bytes))

    corrected_image = ImageOps.exif_transpose(image)

    return corrected_image.convert("RGB")

def load_pdf_from_base64(pdf_data, dpi=144):
    if pdf_data.startswith("data:application/pdf"):
        pdf_data = pdf_data.split(",")[1]

    pdf_bytes = base64.b64decode(pdf_data)
    images = pdf_to_images(pdf_bytes, dpi=dpi)
    
    return images

def generate(prompt, image, sampling_params):
    llm = initialize_engine()

    from process.image_process import DeepseekOCR2Processor

    processor = DeepseekOCR2Processor()

    crop_mode = True
    if '<image>' in prompt:
        image_features = processor.tokenize_with_images(
            images=[image],
            bos=True,
            eos=True,
            cropping=crop_mode
        )

        request = {
            "prompt": prompt,
            "multi_modal_data": {"image": image_features}
        }
    else:
        request = {"prompt": prompt}

    outputs = llm.generate(
        request,
        sampling_params=sampling_params
    )

    if outputs and len(outputs) > 0 and outputs[0].outputs:
        return outputs[0].outputs[0].text
    return ""

def generate_batch(prompt, images, sampling_params):
    llm = initialize_engine()

    from process.image_process import DeepseekOCR2Processor

    processor = DeepseekOCR2Processor()

    crop_mode = True
    
    batch_inputs = []
    for image in images:
        if '<image>' in prompt:
            image_features = processor.tokenize_with_images(
                images=[image],
                bos=True,
                eos=True,
                cropping=crop_mode
            )

            request = {
                "prompt": prompt,
                "multi_modal_data": {"image": image_features}
            }
        else:
            request = {"prompt": prompt}
        
        batch_inputs.append(request)

    outputs_list = llm.generate(
        batch_inputs,
        sampling_params=sampling_params
    )

    results = []
    for output in outputs_list:
        if output and output.outputs:
            results.append(output.outputs[0].text)
        else:
            results.append("")
    
    return results

def handler(job):
    job_input = job.get("input", {})

    prompt = job_input.get("prompt", "<image>\n<|grounding|>Convert the document to markdown.")
    image_b64 = job_input.get("image")
    pdf_b64 = job_input.get("pdf")

    if not image_b64 and not pdf_b64:
        return {"error": "No image or PDF provided", "status": "failed"}

    try:
        sampling_params_dict = job_input.get("sampling_params", {})

        from process.ngram_norepeat import NoRepeatNGramLogitsProcessor

        logits_processors = [
            NoRepeatNGramLogitsProcessor(
                ngram_size=20,
                window_size=90,
                whitelist_token_ids={128821, 128822}
            )
        ]

        sampling_params = SamplingParams(
            temperature=sampling_params_dict.get("temperature", 0.0),
            max_tokens=sampling_params_dict.get("max_tokens", 8192),
            skip_special_tokens=sampling_params_dict.get("skip_special_tokens", False),
            logits_processors=logits_processors,
        )

        if pdf_b64:
            dpi = job_input.get("dpi", 144)
            images = load_pdf_from_base64(pdf_b64, dpi=dpi)
            
            results = generate_batch(prompt, images, sampling_params)
            
            combined_result = ""
            for i, result in enumerate(results):
                if result:
                    combined_result += result
                    if i < len(results) - 1:
                        combined_result += "\n\n<--- Page Split --->\n\n"
            
            return {
                "result": combined_result,
                "pages": len(images),
                "status": "success"
            }
        else:
            image = load_image_from_base64(image_b64)
            result = generate(prompt, image, sampling_params)
            return {"result": result, "status": "success"}

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"Error: {error_trace}")
        return {"error": str(e), "traceback": error_trace, "status": "failed"}

if __name__ == "__main__":
    print("Starting RunPod Serverless Handler...")
    initialize_engine()
    runpod.serverless.start({"handler": handler})
