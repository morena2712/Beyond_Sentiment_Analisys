import pandas as pd
import statsmodels.formula.api as smf
import json
import glob
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm


# ==========================================
# 1. CARICAMENTO E UNIONE DEI DATI
# ==========================================
print("Caricamento dataset per l'analisi statistica...")

# A. Carica gli Alert finali generati dal tuo Modello Ibrido
df_alerts = pd.read_csv("Moderation_Alert_Report_Final.csv")

comment_files = glob.glob("commenti_*.json")
all_comments = []

for file_name in comment_files:
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            dati_file = json.load(f)
            if isinstance(dati_file, list):
                all_comments.extend(dati_file)
            elif isinstance(dati_file, dict):
                all_comments.extend(list(dati_file.values()))
    except Exception as e:
        print(f"Errore nella lettura del file {file_name}: {e}")

df_comments = pd.DataFrame(all_comments)


file_domini = {
    "posts_bopos.json": "bopos",
    "posts_fashion.json": "fashion",
    "posts_fitness.json": "fitness",
    "posts_food.json": "food"
}

posts_metadata = []

for file_name, dominio in file_domini.items():
    try:
        with open(file_name, "r", encoding="utf-8") as f:
            dati_file = json.load(f)
            
            # Iteriamo sui singoli post per iniettare il dominio e pulire i campi
            items = dati_file if isinstance(dati_file, list) else list(dati_file.values())
            for post in items:
                if isinstance(post, dict):
                    # Aggiungiamo la colonna dominio
                    post["domain"] = dominio
                    
                    # Estraiamo gli altri campi annidati necessari
                    post_owner = post.get("post_owner")
                    post["post_owner_id"] = post_owner.get("id") if isinstance(post_owner, dict) else None
                    
                    stats = post.get("statistics")
                    post["like_count"] = stats.get("like_count", 0) if isinstance(stats, dict) else 0
                    post["comment_count"] = stats.get("comment_count", 0) if isinstance(stats, dict) else 0
                    
                    posts_metadata.append(post)
    except FileNotFoundError:
        print(f"Attenzione: il file {file_name} non è stato trovato.")

df_posts = pd.DataFrame(posts_metadata)


file_account = [
    "influencer_BoPos.json", 
    "influencer_fashion.json", 
    "influencer_fitness.json", 
    "influencer_food.json"
]

account_metadata = []
for file_name in file_account:
    with open(file_name, "r", encoding="utf-8") as f:
        dati_file = json.load(f)
        # Se il file contiene una lista di post, la estendiamo
        if isinstance(dati_file, list):
            account_metadata.extend(dati_file)
        elif isinstance(dati_file, dict):
            # Se è un dizionario, prendiamo i valori
            account_metadata.extend(list(dati_file.values()))

df_account = pd.DataFrame(account_metadata)


df_comments['id'] = df_comments['id'].astype(str)
df_alerts['comment_id'] = df_alerts['comment_id'].astype(str)

df_full = pd.merge(
    df_comments, 
    df_alerts, 
    left_on="id",         # ID del commento nel JSON dei commenti
    right_on="comment_id",
    how="inner"
)

df_full['post_id'] = df_full['post_id'].astype(str)
df_posts['id'] = df_posts['id'].astype(str)

df_full = pd.merge(
    df_full, 
    df_posts, 
    left_on="post_id",    # Campo nel commento che punta al post
    right_on="id",   # ID del post nel dataset dei post
    how="left",
    suffixes=('_comment', '_post')
)

df_full['post_owner_id'] = df_full['post_owner_id'].astype(str)
df_account['id'] = df_account['id'].astype(str)

df_full = pd.merge(
    df_full, 
    df_account, 
    left_on="post_owner_id", 
    right_on="id",        # ID principale nel file delle influencer
    how="left",
    suffixes=('_post', '_account')
)

# ==========================================
# 2. PREPARAZIONE E STANDARDIZZAZIONE
# ==========================================
# Riempiamo i valori mancanti con 0 per evitare crash statistici
features_numeriche = ['follower_count', 'like_count', 'comment_count']
df_full[features_numeriche] = df_full[features_numeriche].fillna(0)

# Standardizzazione (Z-score): fondamentale quando confronti 'follower' (milioni) con 'commenti' (decine)
for col in features_numeriche:
    df_full[f"{col}_std"] = (df_full[col] - df_full[col].mean()) / (df_full[col].std() + 1e-9)

print(f"Dataset pronto: {len(df_full)} record validi.")




print("Calcolo del Variance Inflation Factor (VIF)...")

# Selezioniamo solo le variabili numeriche che usiamo nella regressione
variabili_numeriche = df_full[['follower_count_std', 'like_count_std', 'comment_count_std']]

# Aggiungiamo una costante (necessaria per il calcolo matematico del VIF)
X = sm.add_constant(variabili_numeriche)

# Calcoliamo il VIF per ogni variabile
vif_data = pd.DataFrame()
vif_data["Variabile"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]

print(vif_data)





# ==========================================
# 3. ESECUZIONE DELLA REGRESSIONE LOGISTICA
# ==========================================
def esegui_regressione_completa(variabile_dipendente):
    print(f"\n{'='*60}")
    print(f" REGRESSIONE STATISTICA PER: {variabile_dipendente.upper()}")
    print(f"{'='*60}")
    
    # Formula: Variabile ~ Numeriche Standardizzate + Categorica(domain)
    # C(domain) dice a statsmodels di trattare il dominio come categorie separate (BoPos, Fashion, etc.)
    formula = f"{variabile_dipendente} ~ follower_count_std + like_count_std + comment_count_std + C(domain)"
    
    try:
        modello_logit = smf.logit(formula=formula, data=df_full).fit(disp=0)
        print(modello_logit.summary())
        return modello_logit
    except Exception as e:
        print(f"Errore durante la regressione per {variabile_dipendente}: {e}")
        return None

# Lanciamo l'analisi per le tre categorie di allarme
modello_hate = esegui_regressione_completa("Alert_Hate")
modello_body = esegui_regressione_completa("Alert_Body")
modello_sex  = esegui_regressione_completa("Alert_Sex")
