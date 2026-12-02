import pandas as pd
import os
import ipywidgets as widgets
from IPython.display import display, clear_output
import copy
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    roc_auc_score, 
    mean_squared_error, 
    accuracy_score
)

folder_1 = "/home/jovyan/full_food_media"
folder_2 = "/home/jovyan/full_fitness_media"
folder_3 = "/home/jovyan/full_BoPos_media"
folder_4 = "/home/jovyan/full_fashion_media"

folders = [folder_1, folder_2, folder_3, folder_4]
valid_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
your_images_data = []

for folder_path in folders:
    if os.path.exists(folder_path):
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(valid_extensions):
                post_id = os.path.splitext(filename)[0]
                
                your_images_data.append({
                    "post_id": post_id,
                    "image_filename": filename,
                    "folder_path": folder_path,
                    "full_path": os.path.join(folder_path, filename)
                })
    else:
        print(f"Warning: Folder '{folder_path}' does not exist.")

df_current = pd.DataFrame(your_images_data)

df_train = df_current.sample(frac=0.8, random_state=42).copy().reset_index(drop=True)
df_test = df_current.drop(df_current.sample(frac=0.8, random_state=42).index).copy().reset_index(drop=True)
label_columns = ["is_person", "scene", "skin_ratio", "bmi", "kinesics", "garments"]
for col in label_columns:
    df_train[col] = ""
    df_test[col] = ""

df_train.to_csv("cnn_train.csv", index=False)
df_test.to_csv("cnn_test.csv", index=False)

CSV_FILE = "cnn_train.csv"
df = pd.read_csv(CSV_FILE)
unlabeled_indices = df[df['is_person'].isna() | (df['is_person'] == "")].index
current_idx = unlabeled_indices[0] if len(unlabeled_indices) > 0 else 0

# ==========================================
# 2. DEFINE THE WIDGETS
# ==========================================

image_view = widgets.Image(format='jpeg', width=400, height=400)
w_is_person = widgets.Checkbox(value=True, description='1. Is Person in Image?', indent=False)
w_scene = widgets.ToggleButtons(
    options=[('Landscape', 0), ('Food', 1), ('Text', 2), ('Other', 3)],
    description='2. Scene:', style={'button_width': '100px'}
)
w_framing = widgets.ToggleButtons(
    options=[('Full body', 0), ('Selfie', 1), ('Upper body', 2), ('Close-up', 3)],
    description='3. Framing:', style={'button_width': '100px'}
)
w_skin = widgets.FloatSlider(
    value=0.0, min=0.0, max=1.0, step=0.05,
    description='4. Skin Ratio:', readout_format='.2f'
)
bmi_names = ['Underweight', 'Average', 'Overweight', 'Obese', 'Fit']
w_bmi = [widgets.Checkbox(value=False, description=b, indent=False) for b in bmi_names]
w_bmi_box = widgets.VBox([widgets.Label("5. BMI:")] + w_bmi)
w_kin = widgets.ToggleButtons(
    options=[('Standing', 0), ('Sitting', 1), ('Working Out', 2), ('Posing', 3)],
    description='6. Kinesics:', style={'button_width': '100px'}
)
garment_names = ['Lingerie/Underwear', 'Beachwear', 'Sportswear', 'Casual/Winter/Elegant', 'Shirtless/Nude']
w_garments = [widgets.Checkbox(value=False, description=g, indent=False) for g in garment_names]
w_garments_box = widgets.VBox([widgets.Label("7. Garments:")] + w_garments)

human_features = [w_framing, w_skin, w_kin] + w_bmi + w_garments

btn_save = widgets.Button(description="💾 Save & Next", button_style='success', icon='check')
progress_label = widgets.Label(value="")
status_output = widgets.Output()

def on_person_toggle(change):
    is_person = change['new']
    for widget in human_features:
        widget.disabled = not is_person
    if not is_person:
        w_framing.value = 0
        w_skin.value = 0.0
        for w_b in w_bmi:
            w_b.value = False
        w_kin.value = 0
        for w_g in w_garments:
            w_g.value = False

w_is_person.observe(on_person_toggle, names='value')

def load_image(idx):
    """Loads the image and updates the UI for the current row."""
    if idx >= len(df):
        with status_output:
            clear_output(wait=True)
            print("🎉 ALL DONE! You have labeled all images in this CSV.")
        return   
    row = df.iloc[idx]
    progress_label.value = f"Image {idx + 1} of {len(df)} | ID: {row['post_id']}"
    
    img_path = str(row['full_path'])
    if os.path.exists(img_path):
        with open(img_path, "rb") as f:
            image_view.value = f.read()
    else:
        image_view.value = b""
        print(f"Warning: Image not found at {img_path}")
        
    w_is_person.value = True
    w_scene.value = 0
    w_framing.value = 0
    w_skin.value = 0.0
    for w_b in w_bmi:
        w_b.value = False
    w_kin.value = 0
    for w_g in w_garments:
        w_g.value = False

def save_and_next(b):
    """Saves current widget values to the DataFrame and CSV, then loads next image."""
    global current_idx
  
    garments_str = ",".join(["1" if g.value else "0" for g in w_garments])
    bmi_str = ",".join(["1" if b.value else "0" for b in w_bmi])

    df.at[current_idx, 'is_person'] = 1 if w_is_person.value else 0
    df.at[current_idx, 'scene'] = w_scene.value
    df.at[current_idx, 'framing'] = w_framing.value
    df.at[current_idx, 'skin_ratio'] = w_skin.value
    df.at[current_idx, 'bmi'] = bmi_str
    df.at[current_idx, 'kinesics'] = w_kin.value
    df.at[current_idx, 'garments'] = garments_str
    df.to_csv(CSV_FILE, index=False)
  
    current_idx += 1
    load_image(current_idx)

btn_save.on_click(save_and_next)

controls = widgets.VBox([
    progress_label,
    widgets.HTML("<hr>"),
    w_is_person,
    w_scene,
    w_framing,
    widgets.HTML("<hr>"),
    w_skin,
    w_bmi_box,
    widgets.HTML("<hr>"),
    w_kin,
    w_garments_box,
    widgets.HTML("<hr>"),
    btn_save
])
ui = widgets.HBox([image_view, controls])

display(status_output)
with status_output:
    display(ui)
    load_image(current_idx)

# ==========================================
# 3. TRAIN AND TEST SET CREATION
# ==========================================

df_labeled = pd.read_csv("cnn_train.csv")
df_labeled = df_labeled.dropna(subset=['is_person']).reset_index(drop=True)
df_train_poc = df_labeled.sample(frac=0.8, random_state=42).copy().reset_index(drop=True)
test_indices = list(set(df_labeled.index) - set(df_labeled.sample(frac=0.8, random_state=42).index))
df_test_poc = df_labeled.iloc[test_indices].copy().reset_index(drop=True)

df_train_poc.to_csv("cnn_train_poc.csv", index=False)
df_test_poc.to_csv("cnn_test_poc.csv", index=False)

# ==========================================
# 4. DATA AUGMENTATION
# ==========================================

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

class MSREPilotDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        df = pd.read_csv(csv_file)
        self.df = df.dropna(subset=['is_person']).reset_index(drop=True)
        self.transform = transform
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(row["full_path"])
        image = Image.open(img_path).convert("RGB")       
        if self.transform:
            image = self.transform(image)           
        labels = {
            "is_person": torch.tensor(float(row["is_person"]), dtype=torch.float32),
            "scene": torch.tensor(int(row["scene"]), dtype=torch.long),
            "framing": torch.tensor(int(row["framing"]), dtype=torch.long), # <-- NUOVO: Aggiunto Framing
            "skin": torch.tensor(float(row["skin_ratio"]), dtype=torch.float32),
            "bmi": torch.tensor([float(x) for x in str(row["bmi"]).split(",")], dtype=torch.float32),
            "kin": torch.tensor(int(row["kinesics"]), dtype=torch.long),
            "garm": torch.tensor([float(x) for x in str(row["garments"]).split(",")], dtype=torch.float32)
        }
        return image, labels

# ==========================================
# 5. LIGHTWEIGHT CNN ARCHITECTURE
# ==========================================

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
        self.framing_head = nn.Sequential(nn.Linear(64, 4)) # <-- NUOVO: Framing a 4 classi
        self.skin_head    = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
        self.bmi_head     = nn.Sequential(nn.Linear(64, 5)) 
        self.kin_head     = nn.Sequential(nn.Linear(64, 4)) # <-- AGGIORNATO: Passato da 3 a 4 classi
        self.garment_head = nn.Sequential(nn.Linear(64, 5)) # <-- AGGIORNATO: Passato da 6 a 5 classi
        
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
# 6. TRAINING & EVALUATION
# ==========================================

def train_and_test_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    train_ds = MSREPilotDataset("cnn_train_poc.csv", transform=train_transform)
    test_ds = MSREPilotDataset("cnn_test_poc.csv", transform=test_transform)
    
    if len(train_ds) == 0 or len(test_ds) == 0:
        print("🚨 ERRORE: Uno dei dataset è vuoto!")
        return
        
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    df_train = train_ds.df
    human_df = df_train[df_train['is_person'] == 1.0]

    def calc_ce_weights_soft(series, num_classes):
        counts = series.value_counts().to_dict()
        w = [len(series) / (num_classes * counts.get(i, 1e-5)) for i in range(num_classes)]
        w_soft = np.sqrt(w)
        w_soft = np.clip(w_soft, 0.1, 10.0)
        return torch.tensor(w_soft, dtype=torch.float32).to(device)
      
    def calc_bce_pos_weights_soft(matrix):
        pos_counts = matrix.sum(axis=0)
        neg_counts = len(matrix) - pos_counts
        w = neg_counts / (pos_counts + 1e-5)
        w_soft = np.sqrt(w)
        w_soft = np.clip(w_soft, 0.1, 10.0) 
        return torch.tensor(w_soft, dtype=torch.float32).to(device)

    num_p = len(human_df)
    person_pos_weight = np.sqrt((len(df_train) - num_p) / (num_p + 1e-5))
    person_pos_weight = np.clip(person_pos_weight, 0.1, 10.0)
    
    scene_weights = calc_ce_weights_soft(df_train['scene'], 4)
    framing_weights = calc_ce_weights_soft(df_train['framing'], 4)
    kin_weights = calc_ce_weights_soft(human_df['kinesics'], 4)
    
    bmi_matrix = np.array([list(map(float, str(x).split(','))) for x in human_df['bmi']])
    bmi_weights = calc_bce_pos_weights_soft(bmi_matrix)
    
    garm_matrix = np.array([list(map(float, str(x).split(','))) for x in human_df['garments']])
    garm_weights = calc_bce_pos_weights_soft(garm_matrix)

    ce_loss_scene = nn.CrossEntropyLoss(weight=scene_weights, reduction='none')
    ce_loss_framing = nn.CrossEntropyLoss(weight=framing_weights, reduction='none')
    ce_loss_kin = nn.CrossEntropyLoss(weight=kin_weights, reduction='none')
    
    bce_logits_bmi = nn.BCEWithLogitsLoss(pos_weight=bmi_weights, reduction='none')
    bce_logits_garm = nn.BCEWithLogitsLoss(pos_weight=garm_weights, reduction='none')
    bce_loss = nn.BCELoss(reduction='none') 
    
    model = LightweightMultiTaskCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best_loss = float('inf')
    patience, wait = 10, 0
    best_model_state = None
    
    for epoch in range(50):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = {k: v.to(device) for k, v in labels.items()}
            is_p = labels["is_person"]  
            optimizer.zero_grad()
            
            out_person, out_scene, out_framing, out_skin, out_bmi, out_kin, out_garm = model(images)
            out_person = out_person.squeeze(1)
            out_skin = out_skin.squeeze(1)
            
            loss_person_raw = bce_loss(out_person, is_p)
            weight_mask = torch.where(is_p == 1.0, torch.tensor(person_pos_weight).to(device), torch.tensor(1.0).to(device))
            loss_person = (loss_person_raw * weight_mask).mean()
            
            loss_scene = ce_loss_scene(out_scene, labels["scene"]).mean()
            loss_framing = ce_loss_framing(out_framing, labels["framing"]).mean()
            
            loss_skin = (bce_loss(out_skin, labels["skin"]) * is_p).mean()
            loss_bmi = (bce_logits_bmi(out_bmi, labels["bmi"]).mean(dim=1) * is_p).mean()
            loss_kin = (ce_loss_kin(out_kin, labels["kin"]) * is_p).mean()
            loss_garm = (bce_logits_garm(out_garm, labels["garm"]).mean(dim=1) * is_p).mean()
            
            total_loss = loss_person + loss_scene + loss_framing + loss_skin + loss_bmi + loss_kin + loss_garm
            
            total_loss.backward()
            optimizer.step()
            train_loss += total_loss.item()

      
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = {k: v.to(device) for k, v in labels.items()}
                is_p = labels["is_person"]
                out_person, out_scene, out_framing, out_skin, out_bmi, out_kin, out_garm = model(images)
                
                loss_person_raw = bce_loss(out_person.squeeze(1), is_p)
                w_mask = torch.where(is_p == 1.0, torch.tensor(person_pos_weight).to(device), torch.tensor(1.0).to(device))
                
                v_loss = (
                    (loss_person_raw * w_mask).mean() +
                    ce_loss_scene(out_scene, labels["scene"]).mean() +
                    ce_loss_framing(out_framing, labels["framing"]).mean() +
                    (bce_loss(out_skin.squeeze(1), labels["skin"]) * is_p).mean() +
                    (bce_logits_bmi(out_bmi, labels["bmi"]).mean(dim=1) * is_p).mean() +
                    (ce_loss_kin(out_kin, labels["kin"]) * is_p).mean() +
                    (bce_logits_garm(out_garm, labels["garm"]).mean(dim=1) * is_p).mean()
                )
                val_loss += v_loss.item()
                
        avg_val_loss = val_loss / len(test_loader)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:02d} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {avg_val_loss:.4f}")
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            wait = 0
            best_model_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping triggered at epoch {epoch+1}!")
                break
                
    model.load_state_dict(best_model_state)
    model.eval()
    
    c_person, c_scene, c_framing, c_bmi, c_kin, c_garm = 0, 0, 0, 0, 0, 0
    total_images = len(test_ds)
    human_count = 0 
    skin_error = 0.0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = {k: v.to(device) for k, v in labels.items()}
            is_p = labels["is_person"]
            
            o_p, o_s, o_f, o_skin, o_bmi, o_kin, o_garm = model(images)
            
            pred_person = (o_p.squeeze(1) > 0.5).float()
            c_person += (pred_person == is_p).sum().item()
            c_scene += (torch.argmax(o_s, dim=1) == labels["scene"]).sum().item()
            c_framing += (torch.argmax(o_f, dim=1) == labels["framing"]).sum().item()
            
            for i in range(len(is_p)):
                if is_p[i].item() == 1.0:
                    human_count += 1
                    skin_error += abs(o_skin[i].squeeze().item() - labels["skin"][i].item())
                    c_kin += 1 if torch.argmax(o_kin[i]) == labels["kin"][i] else 0
                    
                    pred_bmi = (torch.sigmoid(o_bmi[i]) > 0.5).float()
                    c_bmi += (pred_bmi == labels["bmi"][i]).sum().item() / 5.0
                    
                    pred_garm = (torch.sigmoid(o_garm[i]) > 0.5).float()
                    c_garm += (pred_garm == labels["garm"][i]).sum().item() / 5.0 # Su 5 classi

    print("==================================================")
    print("      MULTI-TASK CNN PERFORMANCE REPORT          ")
    print("==================================================")
    print(f"Total Test Images: {total_images} | Images with People: {human_count}")
    print(f"• Person Detection Accuracy:  {c_person / total_images * 100:.1f}%")
    print(f"• Scene Classification Acc:   {c_scene / total_images * 100:.1f}%")
    print(f"• Framing Classification Acc: {c_framing / total_images * 100:.1f}%")
    
    if human_count > 0:
        print(f"• Skin Ratio MAE (Error):     {skin_error / human_count:.3f} (Closer a 0 è meglio)")
        print(f"• BMI Multi-Label Acc:        {c_bmi / human_count * 100:.1f}%")
        print(f"• Kinesics Stance Accuracy:   {c_kin / human_count * 100:.1f}%")
        print(f"• Garments Multi-Label Acc:   {c_garm / human_count * 100:.1f}%")
    print("==================================================")
    
    return model

modello_addestrato = train_and_test_model()
ft_model_path = "modello_cnn_pesi.pth"
torch.save(modello_addestrato.state_dict(), ft_model_path)

# ==========================================
# 6. PERFORMANCE REPORT
# ==========================================

def evaluate_advanced_metrics(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    y_true_person, y_pred_person, y_prob_person = [], [], []
    y_true_scene, y_pred_scene = [], []
    y_true_framing, y_pred_framing = [], []

    y_true_skin, y_pred_skin = [], []
    y_true_bmi, y_pred_bmi = [], []
    y_true_kin, y_pred_kin = [], []
    y_true_garm, y_pred_garm = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            is_p_true = labels["is_person"].cpu().numpy()
            
            o_p, o_s, o_f, o_skin, o_bmi, o_kin, o_garm = model(images)
            
            prob_p = torch.sigmoid(o_p).squeeze(1).cpu().numpy()
            pred_p = (prob_p > 0.5).astype(float)
            y_true_person.extend(is_p_true)
            y_pred_person.extend(pred_p)
            y_prob_person.extend(prob_p)
            
            y_true_scene.extend(labels["scene"].cpu().numpy())
            y_pred_scene.extend(torch.argmax(o_s, dim=1).cpu().numpy())
            
            y_true_framing.extend(labels["framing"].cpu().numpy())
            y_pred_framing.extend(torch.argmax(o_f, dim=1).cpu().numpy())
            
            for i in range(len(is_p_true)):
                if is_p_true[i] == 1.0:
                    y_true_skin.append(labels["skin"][i].item())
                    y_pred_skin.append(torch.sigmoid(o_skin[i]).item())
                    
                    y_true_bmi.append(labels["bmi"][i].cpu().numpy())
                    y_pred_bmi.append((torch.sigmoid(o_bmi[i]) > 0.5).cpu().numpy().astype(float))
                    
                    y_true_kin.append(labels["kin"][i].item())
                    y_pred_kin.append(torch.argmax(o_kin[i]).item())
                    
                    y_true_garm.append(labels["garm"][i].cpu().numpy())
                    y_pred_garm.append((torch.sigmoid(o_garm[i]) > 0.5).cpu().numpy().astype(float))

  
    print("\n" + "="*60)
    print(" 📊 STATISTICAL REPORT MULTI-TASK CNN")
    print("="*60)
  
    scene_names = ['Landscape', 'Food', 'Text', 'Other']
    framing_names = ['Full body', 'Selfie', 'Upper body', 'Close-up']
    kin_names = ['Standing', 'Sitting', 'Working Out', 'Posing']
    bmi_names = ['Underweight', 'Average', 'Overweight', 'Obese', 'Fit']
    garm_names = ['Lingerie/Underwear', 'Beachwear', 'Sportswear', 'Casual/Winter', 'Shirtless/Nude']

    print("\n[1] PERSON DETECTION")
    print("-" * 30)
    print(classification_report(y_true_person, y_pred_person, target_names=['No Person', 'Person']))
    roc_auc = roc_auc_score(y_true_person, y_prob_person)
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    print("\n[2] SCENE CLASSIFICATION")
    print("-" * 30)
    print(classification_report(y_true_scene, y_pred_scene, target_names=scene_names, zero_division=0))

    print("\n[3] FRAMING CLASSIFICATION")
    print("-" * 30)
    print(classification_report(y_true_framing, y_pred_framing, target_names=framing_names, zero_division=0))

    print("\n[4] SKIN RATIO")
    print("-" * 30)
    rmse = np.sqrt(mean_squared_error(y_true_skin, y_pred_skin))
    mae = np.mean(np.abs(np.array(y_true_skin) - np.array(y_pred_skin)))
    print(f"MAE (Errore Medio):  {mae:.4f}")
    print(f"RMSE (Errori Gravi): {rmse:.4f}")

    print("\n[5] KINESICS / POSTURA")
    print("-" * 30)
    print(classification_report(y_true_kin, y_pred_kin, target_names=kin_names, zero_division=0))

    print("\n[6] BMI")
    print("-" * 30)
    print(classification_report(y_true_bmi, y_pred_bmi, target_names=bmi_names, zero_division=0))
    exact_match_bmi = accuracy_score(y_true_bmi, y_pred_bmi)
    print(f"Exact Match Ratio: {exact_match_bmi:.4f}")

    print("\n[7] GARMENTS / VESTITI")
    print("-" * 30)
    print(classification_report(y_true_garm, y_pred_garm, target_names=garm_names, zero_division=0))
    exact_match_garm = accuracy_score(y_true_garm, y_pred_garm)
    print(f"Exact Match Ratio: {exact_match_garm:.4f}")
    print("="*60)


test_ds = MSREPilotDataset("cnn_test_poc.csv", transform=test_transform)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
evaluate_advanced_metrics(modello_addestrato, test_loader)
