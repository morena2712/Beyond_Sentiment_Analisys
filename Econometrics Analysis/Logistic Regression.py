import pandas as pd
import statsmodels.formula.api as smf
import json
import glob
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

# ==========================================
# 4. DATA EXTRACTION
# ==========================================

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

            items = dati_file if isinstance(dati_file, list) else list(dati_file.values())
            for post in items:
                if isinstance(post, dict):
                    post["domain"] = dominio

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
        if isinstance(dati_file, list):
            account_metadata.extend(dati_file)
        elif isinstance(dati_file, dict):
            account_metadata.extend(list(dati_file.values()))

df_account = pd.DataFrame(account_metadata)

df_comments['id'] = df_comments['id'].astype(str)
df_alerts['comment_id'] = df_alerts['comment_id'].astype(str)

df_full = pd.merge(
    df_comments, 
    df_alerts, 
    left_on="id",
    right_on="comment_id",
    how="inner"
)

df_full['post_id'] = df_full['post_id'].astype(str)
df_posts['id'] = df_posts['id'].astype(str)

df_full = pd.merge(
    df_full, 
    df_posts, 
    left_on="post_id",
    right_on="id",
    how="left",
    suffixes=('_comment', '_post')
)

df_full['post_owner_id'] = df_full['post_owner_id'].astype(str)
df_account['id'] = df_account['id'].astype(str)

df_full = pd.merge(
    df_full, 
    df_account, 
    left_on="post_owner_id", 
    right_on="id",
    how="left",
    suffixes=('_post', '_account')
)

# ==========================================
# 2. DATA PRE-PROCESSING
# ==========================================

features_numeriche = ['follower_count', 'like_count', 'comment_count']
df_full[features_numeriche] = df_full[features_numeriche].fillna(0)

for col in features_numeriche:
    df_full[f"{col}_std"] = (df_full[col] - df_full[col].mean()) / (df_full[col].std() + 1e-9)

# ==========================================
# 4. VIF
# ==========================================

variabili_numeriche = df_full[['follower_count_std', 'like_count_std', 'comment_count_std']]

X = sm.add_constant(variabili_numeriche)

vif_data = pd.DataFrame()
vif_data["Variabile"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]

print(vif_data)

# ==========================================
# 3. LOGISTIC REGRESION
# ==========================================

def esegui_regressione_completa(variabile_dipendente):
    formula = f"{variabile_dipendente} ~ follower_count_std + like_count_std + comment_count_std + C(domain)"
    try:
        modello_logit = smf.logit(formula=formula, data=df_full).fit(disp=0)
        print(modello_logit.summary())
        return modello_logit
    except Exception as e:
        print(f"Errore durante la regressione per {variabile_dipendente}: {e}")
        return None

modello_hate = esegui_regressione_completa("Alert_Hate")
modello_body = esegui_regressione_completa("Alert_Body")
modello_sex  = esegui_regressione_completa("Alert_Sex")
