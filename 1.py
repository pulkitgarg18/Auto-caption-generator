from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch


processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base",use_fast=False)
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")


img_path ="spiderman2.jpeg"   
image = Image.open(img_path).convert("RGB")


inputs = processor(image, return_tensors="pt")


with torch.no_grad():
    output = model.generate(**inputs, max_new_tokens=20)

caption = processor.decode(output[0], skip_special_tokens=True)

print("Generated Caption:")
print(caption)