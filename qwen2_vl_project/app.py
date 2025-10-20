from transformers import AutoProcessor, AutoModelForVision2Seq
from PIL import Image
import torch
import os
import cv2
from preprocess_fullpage import process  # import your preprocessing pipeline

# -----------------------------
# 1. Settings
# -----------------------------
model_name = "Qwen/Qwen2-VL-7B-Instruct"
offload_dir = "offload"
os.makedirs(offload_dir, exist_ok=True)

# -----------------------------
# 2. Load Model + Processor
# -----------------------------
print("🔄 Loading model (this may take a few minutes)...")

processor = AutoProcessor.from_pretrained(model_name)
model = AutoModelForVision2Seq.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    offload_folder=offload_dir,
)

# -----------------------------
# 3. Preprocess Image
# -----------------------------
image_path = "img1.jpg"  # change this to your input image
output_prefix = "out/preprocessed"

print(f"🧹 Preprocessing image: {image_path} ...")
processed_img = process(image_path, output_prefix, debug=False)

# The process() function saves images to disk (like *_vlm.png)
# But we can also use the returned image (already processed)
processed_img_path = f"{output_prefix}_vlm.png"

if not os.path.exists(processed_img_path):
    raise FileNotFoundError(f"❌ Processed image not found: {processed_img_path}")

# -----------------------------
# 4. Run Model on Processed Image
# -----------------------------
image = Image.open(processed_img_path).convert("RGB")
prompt = "Read the text in this prescription clearly and accurately."

inputs = processor(prompt, images=image, return_tensors="pt").to(model.device)

print("🧠 Generating model response...")
generated_ids = model.generate(**inputs, max_new_tokens=300)
output = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

# -----------------------------
# 5. Display Output
# -----------------------------
print("\n✅ MODEL OUTPUT:")
print(output)
