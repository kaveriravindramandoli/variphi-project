from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def get_image_embedding(frame):
    image = Image.fromarray(frame)
    inputs = processor(images=image, return_tensors="pt")
    
    with torch.no_grad():
        emb = model.get_image_features(**inputs)

    return emb[0].numpy()

def get_text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt")
    
    with torch.no_grad():
        emb = model.get_text_features(**inputs)

    return emb[0].numpy()