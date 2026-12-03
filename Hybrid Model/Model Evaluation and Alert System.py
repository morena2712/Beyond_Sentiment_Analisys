import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from torch.utils.data import random_split
from sklearn.metrics import classification_report, multilabel_confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PREPARAZIONE DATI E SPLITTING
# ==========================================
def prepare_datasets(full_dataset, file_annotato_1, file_annotato_2):
    try:
        # Uniamo i due file annotati (rimuovendo eventuali duplicati accidentali)
        df1 = pd.read_csv(file_annotato_1)
        df2 = pd.read_csv(file_annotato_2)
        df_gt = pd.concat([df1, df2]).drop_duplicates(subset=['comment_id'])

        gt_dict = {
            str(row['comment_id']): [row['Hate_Speech'], row['Body_Shaming'], row['Sexism']] 
            for _, row in df_gt.iterrows()
        }
    except FileNotFoundError:
        print("⚠️ Uno o entrambi i file CSV non trovati. Controlla i nomi.")
        return [], full_dataset.valid_data
        
    train_data = []
    inference_data = []
    
    for item in full_dataset.valid_data:
        cid = str(item["comment_id"])
        if cid in gt_dict:
            item["labels"] = torch.tensor(gt_dict[cid], dtype=torch.float32)
            train_data.append(item)
        else:
            inference_data.append(item)
            
    print(f"📚 Dati di Addestramento (Base + Espansi): {len(train_data)}")
    print(f"🔮 Dati di Inferenza (Da moderare): {len(inference_data)}")
    
    return train_data, inference_data

def evaluate_hybrid_model(model, test_dataset, batch_size=16):
    """Calcola Precision, Recall, F1-Score e plotta la Matrice di Confusione."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    y_true, y_pred = [], []
    
    print("\n🔬 Valutazione sul Test Set in corso...")
    with torch.no_grad():
        for batch in test_loader:
            v_comm_seq = batch["v_comm_seq"].to(device)
            v_img_seq  = batch["v_img_seq"].to(device)
            v_comm = batch["v_comm_cls"].to(device)
            v_capt = batch["v_capt_cls"].to(device)
            v_img  = batch["v_img_meta"].to(device)
            v_sent = batch["v_sent"].to(device)
            labels = batch["labels"].to(device)
            
            logits = model(v_comm_seq, v_img_seq, v_comm, v_capt, v_img, v_sent)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int()
            
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    class_names = ['Hate Speech', 'Body Shaming', 'Sexism']
    
    # Stampa del report testuale
    print("\n" + "="*40)
    print("      REPORT DI CLASSIFICAZIONE")
    print("="*40)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    
    # Creazione dei grafici (Matrici di Confusione)
    mcm = multilabel_confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, (matrix, name) in enumerate(zip(mcm, class_names)):
        sns.heatmap(matrix, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['No', 'Sì'], yticklabels=['No', 'Sì'],
                    annot_kws={"size": 16}) # Numeri più grandi per la tesi
        axes[i].set_title(f'{name}', fontsize=16, fontweight='bold')
        axes[i].set_xlabel('Previsione del Modello', fontsize=12)
        axes[i].set_ylabel('Verità Manuale', fontsize=12)
        
    plt.tight_layout()
    plt.show()
    
# ==========================================
# 2. FUNZIONE DI TRAINING (Con pesatura classi rare)
# ==========================================
def train_hybrid_model(model, train_dataset, epochs=15, batch_size=16, lr=5e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # --- NOVITÀ: Calcolo dei Pesi (pos_weight) ---
    labels_stack = torch.stack([x['labels'] for x in train_dataset])
    pos_counts = labels_stack.sum(dim=0)
    neg_counts = len(train_dataset) - pos_counts
    
    # Calcoliamo quanto peserà ogni errore. Es: se ci sono pochi casi di Sessismo, il peso sarà alto
    pos_weights = (neg_counts / (pos_counts + 1e-5)).to(device) 
    print(f"⚖️ Pesi compensativi applicati [Hate, Body, Sex]: {pos_weights.cpu().numpy().round(2)}")

    # Inseriamo i pesi nella funzione di Loss
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    print("\n🚀 Inizio Addestramento Rete Ibrida (CMA + Late Fusion)...")
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for batch in train_loader:
            # Input aggiornati per la nuova architettura ibrida
            v_comm_seq = batch["v_comm_seq"].to(device)
            v_img_seq  = batch["v_img_seq"].to(device)
            v_comm = batch["v_comm_cls"].to(device)
            v_capt = batch["v_capt_cls"].to(device)
            v_img_meta = batch["v_img_meta"].to(device) # <-- Assicurati di estrarre questo
            v_sent = batch["v_sent"].to(device)         # <-- E questo
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass con le 4 modalità
            logits = model(v_comm_seq, v_img_seq, v_comm, v_capt, v_img_meta, v_sent)
            
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        avg_loss = running_loss / len(train_loader)
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoca [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), "best_hybrid_weights.pth")
            
    print("\n✅ Addestramento completato! Pesi migliori salvati in 'best_hybrid_weights.pth'")
    return model

# ==========================================
# 3. INFERENZA E CREAZIONE ALERT FINALI
# ==========================================
def generate_moderation_report(model, inference_dataset, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # Assicurati di non mischiare (shuffle=False) per mantenere l'ordine degli ID
    inference_loader = DataLoader(inference_dataset, batch_size=batch_size, shuffle=False)
    alerts = []

    print("\n🔍 Avvio Inferenza sui commenti non etichettati...")
    with torch.no_grad():
        for batch in inference_loader:
            v_comm_seq = batch["v_comm_seq"].to(device)
            v_img_seq  = batch["v_img_seq"].to(device)
            v_comm = batch["v_comm_cls"].to(device)
            v_capt = batch["v_capt_cls"].to(device)
            v_img  = batch["v_img_meta"].to(device) 
            v_sent = batch["v_sent"].to(device)

            logits = model(v_comm_seq, v_img_seq, v_comm, v_capt, v_img, v_sent)
            probs = torch.sigmoid(logits).cpu().numpy() # Convertiamo le previsioni in probabilità (0-100%)

            # Creazione degli alert per il batch corrente
            for j in range(len(probs)):
                # Soglia del 50% per far scattare l'allarme
                is_hate = 1 if probs[j][0] > 0.5 else 0
                is_body = 1 if probs[j][1] > 0.5 else 0
                is_sex  = 1 if probs[j][2] > 0.5 else 0

                if is_hate or is_body or is_sex:
                    alerts.append({
                        "comment_id": str(batch['comment_id'][j].item()) if isinstance(batch['comment_id'][j], torch.Tensor) else batch['comment_id'][j],
                        "prob_HateSpeech": f"{probs[j][0]*100:.1f}%",
                        "prob_BodyShaming": f"{probs[j][1]*100:.1f}%",
                        "prob_Sexism": f"{probs[j][2]*100:.1f}%",
                        "Alert_Hate": is_hate,
                        "Alert_Body": is_body,
                        "Alert_Sex": is_sex
                    })
                    
    df_alerts = pd.DataFrame(alerts)
    print(f"✅ Finito! Trovati {len(df_alerts)} commenti sospetti da moderare.")
    return df_alerts

# ==========================================
# 4. ESECUZIONE DEL FLUSSO COMPLETO
# ==========================================
# 1. Carica il dataset unificato generato dai file .pt (Mantenuto identico)
full_dataset = HybridFeaturesDataset(
    text_features_file="text_features_cache.pt", 
    image_features_file="hybrid_image_features.pt"
)

# 2. Dividi i dati usando i DUE file che hai generato
train_data, inference_data = prepare_datasets(
    full_dataset, 
    file_annotato_1="Ground_Truth_Custom_Annotated.csv", 
    file_annotato_2="Espansione_Globale_Annotata.csv"
)

test_size = int(0.2 * len(train_data))
train_size = len(train_data) - test_size
train_split, test_split = random_split(train_data, [train_size, test_size])

print(f"📊 Dati per l'Addestramento: {train_size} | Dati per il Test (Performance): {test_size}")

# 3. Inizializza il Modello Ibrido (la classe definita nel blocco precedente)
hybrid_model = HybridHateSpeechModel(txt_dim=768, img_seq_dim=128, img_meta_dim=24, embed_dim=256, num_classes=3)

# 4. Addestra (Usa i pos_weights per imparare dalle classi rare)
if len(train_split) > 0:
    hybrid_model = train_hybrid_model(hybrid_model, train_split, epochs=20, batch_size=16)

# 5. Ricarica il modello con la configurazione migliore
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hybrid_model.load_state_dict(torch.load("best_hybrid_weights.pth", map_location=device))

evaluate_hybrid_model(hybrid_model, test_split)

# 6. Lancia l'Inferenza finale e genera il report
df_report = generate_moderation_report(hybrid_model, inference_data)

# 7. Salva e visualizza
df_report.to_csv("Moderation_Alert_Report_Final.csv", index=False)
display(df_report.head())

def estrai_errori_qualitativi(model, test_dataset, batch_size=16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    
    # shuffle=False è obbligatorio qui per non perdere la corrispondenza con i testi
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    risultati = []
    class_names = ['Hate_Speech', 'Body_Shaming', 'Sexism']
    
    print("🔍 Avvio estrazione degli errori dal Test Set...")
    
    with torch.no_grad():
        for batch in test_loader:
            v_comm_seq = batch["v_comm_seq"].to(device)
            v_img_seq  = batch["v_img_seq"].to(device)
            v_comm = batch["v_comm_cls"].to(device)
            v_capt = batch["v_capt_cls"].to(device)
            v_img  = batch["v_img_meta"].to(device)
            v_sent = batch["v_sent"].to(device)
            labels = batch["labels"].to(device)
            
            logits = model(v_comm_seq, v_img_seq, v_comm, v_capt, v_img, v_sent)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int()
            
            # Trasferiamo in numpy per facilitare la gestione
            labels_np = labels.cpu().numpy()
            preds_np = preds.cpu().numpy()
            probs_np = probs.cpu().numpy()
            
            # Ricostruiamo la riga per ogni commento nel batch
            for j in range(len(preds_np)):
                # Se i testi e i domini non sono passati dal DataLoader, 
                # usa il metodo get_text se disponibile o assicurati che il dataset li includa.
                # Qui assumiamo che il tuo Dataset ritorni anche questi metadati testuali.
                testo = batch.get("comment_text", ["Testo non disponibile"] * len(preds_np))[j]
                dominio = batch.get("domain", ["Sconosciuto"] * len(preds_np))[j]
                cid = str(batch.get("comment_id", ["ID_N/A"] * len(preds_np))[j].item() if isinstance(batch.get("comment_id", ["ID_N/A"] * len(preds_np))[j], torch.Tensor) else batch.get("comment_id", ["ID_N/A"] * len(preds_np))[j])
                
                row_data = {
                    "comment_id": cid,
                    "domain": dominio,
                    "testo_commento": testo
                }
                
                ha_sbagliato = False
                
                # Controlliamo gli errori per ogni singola classe
                for i, nome_classe in enumerate(class_names):
                    vero = int(labels_np[j][i])
                    predetto = int(preds_np[j][i])
                    probabilita = probs_np[j][i]
                    
                    row_data[f"Truth_{nome_classe}"] = vero
                    row_data[f"Pred_{nome_classe}"] = predetto
                    row_data[f"Prob_{nome_classe}"] = f"{probabilita*100:.1f}%"
                    
                    # Definiamo il tipo di errore
                    tipo_errore = "Corretto"
                    if predetto == 1 and vero == 0:
                        tipo_errore = "FALSO POSITIVO (Allarme a vuoto)"
                        ha_sbagliato = True
                    elif predetto == 0 and vero == 1:
                        tipo_errore = "FALSO NEGATIVO (Insulto mancato)"
                        ha_sbagliato = True
                        
                    row_data[f"Errore_{nome_classe}"] = tipo_errore
                
                # Salviamo SOLO i commenti dove il modello ha commesso almeno un errore
                if ha_sbagliato:
                    risultati.append(row_data)

    df_errori = pd.DataFrame(risultati)
    
    if len(df_errori) == 0:
        print("🎉 Incredibile! Il modello non ha commesso alcun errore sul Test Set.")
        return df_errori
        
    # Ordiniamo per dominio per facilitare la tua lettura
    df_errori = df_errori.sort_values(by="domain")
    
    # Salvataggio
    nome_file = "Analisi_Qualitativa_Errori.csv"
    df_errori.to_csv(nome_file, index=False)
        
    print(f"Trovati {len(df_errori)} commenti con almeno un errore di classificazione.")
    return df_errori

# ==========================================
# ESECUZIONE
# ==========================================

df_analisi = estrai_errori_qualitativi(hybrid_model, test_split)
display(df_analisi.head())
