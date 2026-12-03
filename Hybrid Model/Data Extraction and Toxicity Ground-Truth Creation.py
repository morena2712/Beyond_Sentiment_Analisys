import json
import random
import pandas as pd
import ipywidgets as widgets
from IPython.display import display, clear_output
import os
import torch
import torch.nn.functional as F

COMMENT_FILES = {
    "BoPos": "BoPos_analyzed.json", 
    "Fashion": "fashion_analyzed.json", 
    "Fitness": "fitness_analyzed.json", 
    "Food": "food_analyzed.json"
}

TARGET_PER_CATEGORIA = 200
dataset_finale = []

# ==========================================
# 1. DATA EXTRACTION E BALANCING
# ==========================================

for domain, file_name in COMMENT_FILES.items():
    negativi_categoria = []
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            commenti = json.load(f)
            for c in commenti:
                testo = str(c.get("text", "")).strip()
                sentiment = str(c.get("predicted_sentiment", "")).lower()
 
                if (sentiment in ["negative", "0", "0.0"]) and len(testo) > 0:
                    negativi_categoria.append({
                        "comment_id": c.get("id"),
                        "post_id": c.get("post_id"),
                        "domain": domain,
                        "testo_commento": testo
                    })

        if len(negativi_categoria) >= TARGET_PER_CATEGORIA:
            campione = random.sample(negativi_categoria, TARGET_PER_CATEGORIA)
        else:
            campione = negativi_categoria

        dataset_finale.extend(campione)
        
    except FileNotFoundError:
        print(f"File {file_name} non trovato. Assicurati di essere nella cartella giusta.")

# ==========================================
# 2. MIXING AND SAVING
# ==========================================

random.shuffle(dataset_finale)
df_sospetti = pd.DataFrame(dataset_finale)

df_sospetti["Hate_Speech"] = ""
df_sospetti["Body_Shaming"] = ""
df_sospetti["Sexism"] = ""

FILE_CSV = "Ground_Truth_Custom.csv"
df_sospetti.to_csv(FILE_CSV, index=False)

# ==========================================
# 3. ANNOTATION WIDGET
# ==========================================

NOME_FILE = "Ground_Truth_Custom.csv"
try:
    df = pd.read_csv(NOME_FILE)
    for col in ["Hate_Speech", "Body_Shaming", "Sexism"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
except FileNotFoundError:
    print(f"File {NOME_FILE} non trovato.")
    df = pd.DataFrame()

if not df.empty:
    stato = {'indice': 0}
    totale = len(df)

    out_progresso = widgets.HTML(value="")
    out_testo = widgets.HTML(value="")
    out_dominio = widgets.HTML(value="")

    chk_hate = widgets.Checkbox(description='Hate Speech', indent=False, button_style='danger')
    chk_body = widgets.Checkbox(description='Body Shaming', indent=False, button_style='warning')
    chk_sex = widgets.Checkbox(description='Sexism', indent=False, button_style='info')

    btn_indietro = widgets.Button(description='Precedente', button_style='primary')
    btn_avanti = widgets.Button(description='Avanti', button_style='success')
    btn_salva = widgets.Button(description='Salva CSV Ora', button_style='info')
    out_messaggi = widgets.Label(value="")

    def aggiorna_ui():
        idx = stato['indice']
        out_progresso.value = f"<h3>Commento {idx + 1} di {totale}</h3>"
        testo = df.at[idx, 'testo_commento']
        dominio = df.at[idx, 'domain']
        out_dominio.value = f"<b>Dominio:</b> <span style='color:blue;'>{dominio.upper()}</span>"
        out_testo.value = f"""
        <div style='background-color:#f4f4f4; padding:15px; border-radius:5px; font-size:16px; margin-bottom:15px; border-left: 5px solid #ff4b4b;'>
            {testo}
        </div>
        """

        chk_hate.value = bool(df.at[idx, 'Hate_Speech'])
        chk_body.value = bool(df.at[idx, 'Body_Shaming'])
        chk_sex.value = bool(df.at[idx, 'Sexism'])

        btn_indietro.disabled = (idx == 0)
        btn_avanti.disabled = (idx == totale - 1)

    def salva_corrente():
        idx = stato['indice']
        df.at[idx, 'Hate_Speech'] = int(chk_hate.value)
        df.at[idx, 'Body_Shaming'] = int(chk_body.value)
        df.at[idx, 'Sexism'] = int(chk_sex.value)

    def on_avanti_click(b):
        salva_corrente()
        if stato['indice'] < totale - 1:
            stato['indice'] += 1
            aggiorna_ui()
            out_messaggi.value = ""

    def on_indietro_click(b):
        salva_corrente()
        if stato['indice'] > 0:
            stato['indice'] -= 1
            aggiorna_ui()
            out_messaggi.value = ""

    def on_salva_click(b):
        salva_corrente()
        df.to_csv("Ground_Truth_Custom_Annotated.csv", index=False)
        out_messaggi.value = "Salvataggio completato su 'Ground_Truth_Custom_Annotated.csv'!"

    btn_avanti.on_click(on_avanti_click)
    btn_indietro.on_click(on_indietro_click)
    btn_salva.on_click(on_salva_click)

    intestazione = widgets.VBox([out_progresso, out_dominio, out_testo])
    checkboxes = widgets.HBox([chk_hate, chk_body, chk_sex])
    bottoni = widgets.HBox([btn_indietro, btn_avanti, btn_salva])
    dashboard = widgets.VBox([intestazione, checkboxes, widgets.HTML("<hr>"), bottoni, out_messaggi])

    aggiorna_ui()
    display(dashboard)

# ==========================================
# 4. ACTIVE LEARNING (CENTROID SIMILARITY)
# ==========================================

def espansione_multiclasse_simile(
    file_annotato="Ground_Truth_Custom_Annotated.csv",
    file_features="text_features_cache.pt",
    top_k_per_classe=40
):
    classi_target = ["Hate_Speech", "Body_Shaming", "Sexism"]

    try:
        df_annotato = pd.read_csv(file_annotato)
    except FileNotFoundError:
        print(f"File {file_annotato} non trovato.")
        return

    try:
        all_features = torch.load(file_features)
    except FileNotFoundError:
        print(f"File {file_features} non trovato.")
        return

    annotati_ids = set(df_annotato['comment_id'].astype(str).tolist())

    pool_data = [item for item in all_features if str(item['comment_id']) not in annotati_ids]
  
    risultati_globali = []
    ids_gia_estratti = set()

    for classe in classi_target:
        positivi_ids = df_annotato[df_annotato[classe] == 1]['comment_id'].astype(str).tolist()
        
        if len(positivi_ids) == 0:
            continue

        seed_vectors = [item['v_comm_cls'] for item in all_features if str(item['comment_id']) in positivi_ids]
        seed_tensor = torch.stack(seed_vectors).mean(dim=0)

        risultati_classe = []
        for item in pool_data:
            cid = str(item['comment_id'])
            if cid in ids_gia_estratti:
                continue
                
            vec = item['v_comm_cls']
            sim = F.cosine_similarity(seed_tensor.unsqueeze(0), vec.unsqueeze(0)).item()
            
            risultati_classe.append({
                'comment_id': item['comment_id'],
                'post_id': item.get('post_id', ''),
                'domain': item.get('domain', ''),
                'testo_commento': item.get('comment_text', ''),
                'ragione_estrazione': f"Simile a {classe}",
                'score_sim': sim
            })

        top_candidati = sorted(risultati_classe, key=lambda x: x['score_sim'], reverse=True)[:top_k_per_classe]
        risultati_globali.extend(top_candidati)
        for cand in top_candidati:
            ids_gia_estratti.add(str(cand['comment_id']))

    if not risultati_globali:
        print("\nNessun commento estratto (forse mancano le annotazioni di base?).")
        return
        
    df_espansione = pd.DataFrame(risultati_globali)
    
    df_espansione = df_espansione.drop(columns=['score_sim'])
    df_espansione['Hate_Speech'] = 0
    df_espansione['Body_Shaming'] = 0
    df_espansione['Sexism'] = 0

    df_espansione = df_espansione.sample(frac=1).reset_index(drop=True)
    
    nome_out = "Espansione_Globale_da_Annotare.csv"
    df_espansione.to_csv(nome_out, index=False)
    
    return df_espansione

df_nuovi = espansione_multiclasse_simile(file_annotato="Ground_Truth_Custom_Annotated.csv")

# ==========================================
# 5. SECOND ANNOTATION WIDGET
# ==========================================

NOME_FILE = "Espansione_Globale_da_Annotare.csv"
try:
    df = pd.read_csv(NOME_FILE)
    for col in ["Hate_Speech", "Body_Shaming", "Sexism"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
except FileNotFoundError:
    print(f"File {NOME_FILE} non trovato.")
    df = pd.DataFrame()

if not df.empty:
    stato = {'indice': 0}
    totale = len(df)

    out_progresso = widgets.HTML(value="")
    out_testo = widgets.HTML(value="")
    out_dominio = widgets.HTML(value="")
  
    chk_hate = widgets.Checkbox(description='Hate Speech', indent=False, button_style='danger')
    chk_body = widgets.Checkbox(description='Body Shaming', indent=False, button_style='warning')
    chk_sex = widgets.Checkbox(description='Sexism', indent=False, button_style='info')

    btn_indietro = widgets.Button(description='Precedente', button_style='primary')
    btn_avanti = widgets.Button(description='Avanti', button_style='success')
    btn_salva = widgets.Button(description='Salva CSV Ora', button_style='info')
    out_messaggi = widgets.Label(value="")

    def aggiorna_ui():
        idx = stato['indice']

        out_progresso.value = f"<h3>Commento {idx + 1} di {totale}</h3>"
        
        testo = df.at[idx, 'testo_commento']
        dominio = df.at[idx, 'domain']
        
        out_dominio.value = f"<b>Dominio:</b> <span style='color:blue;'>{dominio.upper()}</span>"
        out_testo.value = f"""
        <div style='background-color:#f4f4f4; padding:15px; border-radius:5px; font-size:16px; margin-bottom:15px; border-left: 5px solid #ff4b4b;'>
            {testo}
        </div>
        """
      
        chk_hate.value = bool(df.at[idx, 'Hate_Speech'])
        chk_body.value = bool(df.at[idx, 'Body_Shaming'])
        chk_sex.value = bool(df.at[idx, 'Sexism'])

        btn_indietro.disabled = (idx == 0)
        btn_avanti.disabled = (idx == totale - 1)

    def salva_corrente():
        idx = stato['indice']
        df.at[idx, 'Hate_Speech'] = int(chk_hate.value)
        df.at[idx, 'Body_Shaming'] = int(chk_body.value)
        df.at[idx, 'Sexism'] = int(chk_sex.value)

    def on_avanti_click(b):
        salva_corrente()
        if stato['indice'] < totale - 1:
            stato['indice'] += 1
            aggiorna_ui()
            out_messaggi.value = ""

    def on_indietro_click(b):
        salva_corrente()
        if stato['indice'] > 0:
            stato['indice'] -= 1
            aggiorna_ui()
            out_messaggi.value = ""

    def on_salva_click(b):
        salva_corrente()
        df.to_csv("Espansione_Globale_Annotata.csv", index=False)
        out_messaggi.value = "Salvataggio completato!"

    btn_avanti.on_click(on_avanti_click)
    btn_indietro.on_click(on_indietro_click)
    btn_salva.on_click(on_salva_click)

    intestazione = widgets.VBox([out_progresso, out_dominio, out_testo])
    checkboxes = widgets.HBox([chk_hate, chk_body, chk_sex])
    bottoni = widgets.HBox([btn_indietro, btn_avanti, btn_salva])
    dashboard = widgets.VBox([intestazione, checkboxes, widgets.HTML("<hr>"), bottoni, out_messaggi])

    aggiorna_ui()
    display(dashboard)
