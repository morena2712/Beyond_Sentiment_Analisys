import json
import pandas as pd
import gc
from transformers import AutoTokenizer, AutoModel
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import numpy as np

# ==========================================
# 1. EXTRACT DATA FROM TEXTUAL MODEL
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATHS = {
    "bopos": "huggingface/finetuned_BoPos/final",
    "fashion": "huggingface/finetuned_fashion/final",
    "fitness": "huggingface/finetuned_fitness/final",
    "food": "huggingface/finetuned_food/final"
}

def extract_text_features(text, tokenizer, model):
    if pd.isna(text) or not str(text).strip():
        return torch.zeros(128, 768), torch.zeros(768)
        
    inputs = tokenizer(
        str(text), 
        return_tensors="pt", 
        truncation=True, 
        padding="max_length", 
        max_length=128
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.last_hidden_state

    v_seq = hidden_states.squeeze(0).cpu()
    v_cls = hidden_states[0, 0, :].cpu()
    return v_seq, v_cls

def encode_sentiment(sentiment_str, confidence):
    conf = float(confidence) if not pd.isna(confidence) else 0.0
    if sentiment_str == "Negative":
        return torch.tensor([conf, 0.0, 0.0], dtype=torch.float32)
    elif sentiment_str == "Positive":
        return torch.tensor([0.0, 0.0, conf], dtype=torch.float32)
    else:
        return torch.tensor([0.0, conf, 0.0], dtype=torch.float32)

extracted_text_dataset = []

for domain, model_path in MODEL_PATHS.items():
    domain_df = df_master[df_master["domain"] == domain]
    if domain_df.empty:
        continue
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        text_model = AutoModel.from_pretrained(model_path).to(device)
        text_model.eval()
    except Exception as e:
        continue
    
    for idx, row in domain_df.iterrows():
        v_comm_seq, v_comm_cls = extract_text_features(row["comment_text"], tokenizer, text_model)
      
        _, v_capt_cls = extract_text_features(row["caption"], tokenizer, text_model)

        v_sent = encode_sentiment(row["predicted_sentiment"], row["confidence_score"])
        
        extracted_text_dataset.append({
            "post_id": str(row["post_id"]),
            "comment_id": str(row["comment_id"]),
            "domain": domain,
            "influencer_type": row["influencer_type"],
            "comment_text": row["comment_text"],
            "predicted_sentiment": row["predicted_sentiment"],
            
            "v_comm_seq": v_comm_seq,
            "v_comm_cls": v_comm_cls,
            "v_capt_cls": v_capt_cls,
            "v_sent": v_sent
        })
        
    del text_model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

save_path = "text_features_cache.pt"
torch.save(extracted_text_dataset, save_path)

# ==========================================
# 2. EXTRACT DATA FROM FEATURES EXTRACTION MODEL
# ==========================================

base_dir = Path("/home/jovyan")

DOMAIN_FOLDERS = {
    "bopos": "full_BoPos_media",
    "fashion": "full_fashion_media",
    "fitness": "full_fitness_media",
    "food": "full_food_media"
}

image_data = []
valid_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')

for domain, folder_name in DOMAIN_FOLDERS.items():
    folder_path = base_dir / folder_name
    
    if folder_path.exists() and folder_path.is_dir():
        for file_path in folder_path.iterdir():
            if file_path.is_file() and str(file_path).lower().endswith(valid_extensions):

                post_id_reale = file_path.name.split('_')[0]
                
                image_data.append({
                    "post_id": post_id_reale,
                    "domain": domain,
                    "full_path": str(file_path.absolute()), 
                    "filename": file_path.name
                })

df_images = pd.DataFrame(image_data)

output_csv = "all_images_metadata.csv"
df_images.to_csv(output_csv, index=False)

display(df_images.head())

# ==========================================
# 3. INFERENCE DATASET
# ==========================================
class MSREInferenceDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(row["full_path"])
        post_id = str(row["post_id"])
        
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
            
        return image, post_id

class LightweightMultiTaskCNN(nn.Module):
    def __init__(self):
        super(LightweightMultiTaskCNN, self).__init__()
        
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
            
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        self.person_gate  = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
        self.scene_head   = nn.Sequential(nn.Linear(64, 4))
        self.framing_head = nn.Sequential(nn.Linear(64, 4))
        self.skin_head    = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
        self.bmi_head     = nn.Sequential(nn.Linear(64, 5)) 
        self.kin_head     = nn.Sequential(nn.Linear(64, 4))
        self.garment_head = nn.Sequential(nn.Linear(64, 5))
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        feat = self.backbone(x)
        return (
            self.person_gate(feat),
            self.scene_head(feat),
            self.framing_head(feat),
            self.skin_head(feat),
            self.bmi_head(feat),
            self.kin_head(feat),
            self.garment_head(feat)
        )
        
# ==========================================
# 4. HYBRID EXTRACTION FUNCTION (CMA + Meta-Data)
# ==========================================
def extract_hybrid_image_features(model, csv_file, save_path="hybrid_image_features.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    activation = {}
    def get_activation(name):
        def hook(model, input, output):
            activation[name] = output.detach()
        return hook

    hook_handle = model.backbone[14].register_forward_hook(get_activation('spatial_map'))
    
    dataset = MSREInferenceDataset(csv_file, transform=test_transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False) 
    
    extracted_features = {}
    print(f"Inizio estrazione ibrida su {len(dataset)} immagini...")
    
    with torch.no_grad():
        for images, post_ids in loader:
            images = images.to(device)
            
            o_p, o_s, o_f, o_skin, o_bmi, o_kin, o_garm = model(images)

            spatial_map = activation['spatial_map']

            prob_person  = o_p
            prob_scene   = F.softmax(o_s, dim=1)
            prob_framing = F.softmax(o_f, dim=1)
            prob_skin    = o_skin
            prob_bmi     = torch.sigmoid(o_bmi)
            prob_kin     = F.softmax(o_kin, dim=1)
            prob_garm    = torch.sigmoid(o_garm)

            batch_v_meta = torch.cat([
                prob_person, prob_scene, prob_framing, prob_skin, 
                prob_bmi, prob_kin, prob_garm
            ], dim=1)

            for i, pid in enumerate(post_ids):
                sample_seq = spatial_map[i].view(128, -1).permute(1, 0).cpu()
                
                extracted_features[pid] = {
                    "v_img_seq": sample_seq,
                    "v_img_meta": batch_v_meta[i].cpu()
                }

    hook_handle.remove()
    torch.save(extracted_features, save_path)
    return extracted_features

# ==========================================
# 5. RUNNING CODE
# ==========================================

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    modello_caricato = LightweightMultiTaskCNN().to(device)

    ft_model_path = "modello_cnn_pesi.pth"
    modello_caricato.load_state_dict(torch.load(ft_model_path, map_location=device))

    features_dict = extract_hybrid_image_features(
        model=modello_caricato, 
        csv_file="all_images_metadata.csv"
    )

# ==========================================
# 6. TEXT+IMAGE DATASET
# ==========================================

class HybridFeaturesDataset(Dataset):
    def __init__(self, text_features_file, image_features_file):
        self.text_data = torch.load(text_features_file)
        self.image_data = torch.load(image_features_file)

        self.valid_data = []
        for item in self.text_data:
            pid = str(item["post_id"])
            if pid in self.image_data:
                item["v_img_seq"] = self.image_data[pid]["v_img_seq"]
                item["v_img_meta"] = self.image_data[pid]["v_img_meta"]
                self.valid_data.append(item)

    def __len__(self):
        return len(self.valid_data)

    def __getitem__(self, idx):
        return self.valid_data[idx]

# ==========================================
# 7. HYBRID MODEL ARCHITECTURE
# ==========================================

class HybridHateSpeechModel(nn.Module):
    def __init__(self, txt_dim=768, img_seq_dim=128, img_meta_dim=24, embed_dim=256, num_classes=3):
        super(HybridHateSpeechModel, self).__init__()

        self.text_proj = nn.Linear(txt_dim, embed_dim)
        self.img_proj = nn.Linear(img_seq_dim, embed_dim)

        self.cma = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True, dropout=0.2)

        total_fusion_dim = embed_dim + txt_dim + txt_dim + img_meta_dim + 3

        self.classifier = nn.Sequential(
            nn.Linear(total_fusion_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.4),
            
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, num_classes)
        )

    def forward(self, v_comm_seq, v_img_seq, v_comm_cls, v_capt_cls, v_img_meta, v_sent):
        Q = self.text_proj(v_comm_seq)
        K = self.img_proj(v_img_seq)
        V = K

        cma_out, _ = self.cma(Q, K, V)

        cma_pooled, _ = torch.max(cma_out, dim=1) 

        fused = torch.cat([
            cma_pooled,
            v_comm_cls,
            v_capt_cls,
            v_img_meta,
            v_sent
        ], dim=1)

        return self.classifier(fused)
