# Oltre la Sentiment Analysis: Sistema di Alert Multimodale per la Rilevazione di Hate Speech e Body Shaming
### Documentazione generale del codice della tesi di laurea magistrale in **Data Mining** (*Corso di Laurea in Data Science per le Scienze Umane e Sociali*, Università del Salento, A.A. 2025/2026).


Il progetto documenta la progettazione e l'implementazione di una pipeline **multimodale** (testo, immagini e metadati) finalizzata alla rilevazione di **Hate Speech**, **Body Shaming** e **Sessismo** nei commenti Instagram relativi a quattro domini tematici (*Body Positivity*, *Fashion*, *Fitness* e *Food*), integrando modelli Transformer multilingue, una CNN multi-task per l'analisi visiva, un'architettura di **Cross-Modal Attention + Late Fusion** e un'analisi econometrica tramite regressione logistica.

> **Nota sulla finalità del progetto:** la ricerca è concepita come *Proof of Concept* metodologico e architetturale. I vincoli dell'ambiente protetto di raccolta dati e il forte sbilanciamento delle classi rare sono discussi criticamente nella sezione [Risultati e Limiti](#risultati-principali-e-limiti).

---

## Indice

1. [Architettura della Pipeline](#architettura-della-pipeline)
2. [Struttura delle Repository](#struttura-delle-repository)
3. [Dataset e Vincoli di Privacy (MSRE)](#dataset-e-vincoli-di-privacy-msre)
4. [Dettaglio Tecnico dei Moduli](#dettaglio-tecnico-dei-moduli)
5. [Risultati Principali e Limiti](#risultati-principali-e-limiti)
6. [Requisiti e Dipendenze](#requisiti-e-dipendenze)
7. [Ordine di Esecuzione](#ordine-di-esecuzione)
8. [Citazione](#citazione)

---

## Architettura della Pipeline

```text
[Meta Content Library API (MSRE)] ──► Data_extaction (Body Positivity, Fashion, Fitness, Food)
        │
        ├──► Testi (Post, Caption, Commenti) ──► Textual Model for Sentiment Analysis
        │                                        (Fine-Tuning mDeBERTa-v3-base)
        │                                             │
        │                                             ▼
        │                                    Embedding testuali (v_seq, v_cls) + Sentiment (3-dim)
        │                                             │
        ├──► Media (Immagini dei Post) ──────► Visual Features Extraction
        │                                        (LightweightMultiTaskCNN - 7 teste predittive)
        │                                             │
        │                                             ▼
        │                                    Feature visive (v_img_seq, v_img_meta 24-dim)
        │                                             │
        │                                             ▼
        │                           ┌───────────────────────────────────────────┐
        │                           │               Hybrid Model                │
        │                           │  Cross-Modal Attention (8 head, 256-dim)  │
        │                           │             + Late Fusion (1819-dim)      │
        │                           └───────────────────────────────────────────┘
        │                                             │
        │                                             ▼
        │                             Report Alert Multi-Label
        │                             [Hate_Speech, Body_Shaming, Sexism]
        │                                             │
        └──► Metadati Account/Post/Commenti ──────────┴──► Econometrics Analysis
                                                           (Regressione Logistica + VIF)

```


## Struttura delle Repository

Il progetto è articolato in cinque repository modulari (ripulite da credenziali, token e output contenenti dati sensibili di piattaforma); ciascuna include un proprio `README` dedicato alla spiegazione dettagliata dell'implementazione:

| Repository | Fase | Descrizione |
| --- | --- | --- |
| `Data_extaction` | 1. Raccolta Dati | Estrazione via API di account, post, commenti e media per i quattro domini (*Body Positivity*, *Food*, *Fashion* e *Fitness*), con documentazione dedicata alla procedura di data extraction. |
| `Textual Model for Sentiment Analysis` | 2. NLP & Sentiment Analysis | Fine-tuning supervisionato e inferenza sentiment tramite `mDeBERTa-v3-base` sui commenti dei quattro domini, con spiegazione dedicata del modello testuale. |
| `Visual Features Extraction` | 3. Computer Vision | Interfaccia interattiva di annotazione immagini (`ipywidgets`), split train/test 80/20, addestramento e valutazione della `LightweightMultiTaskCNN`, con documentazione dedicata. |
| `Hybrid Model` | 4. Fusione Multimodale & Alert | Estrazione delle feature testuali e visive, creazione ed espansione semantica della Ground Truth, architettura `HybridHateSpeechModel` (Cross-Modal Attention + Late Fusion), valutazione del modello, analisi qualitativa degli errori e generazione del sistema di alert. |
| `Econometrics Analysis` | 5. Analisi Econometrica | Join tra alert finali e metadati, standardizzazione Z-score, test di multicollinearità (**VIF**) e stima dei modelli Logit per `Alert_Hate`, `Alert_Body` e `Alert_Sex`, con documentazione dedicata. |

---

## Dataset e Vincoli di Privacy (MSRE)

Tutta la raccolta dati e l'addestramento sono stati eseguiti all'interno del **Meta Secure Research Environment (MSRE)** mediante la **Meta Content Library API** (`metacontentlibraryapi`).

* **I dati grezzi (testi, commenti, metadati, immagini) e i pesi addestrati dei modelli non sono inclusi nelle repository** in ottemperanza ai termini di utilizzo di Meta e alle policy di privacy del MSRE.
* Gli account sono stati segmentati in *micro-influencer* e *macro-influencer* (questi ultimi definiti nell'intervallo `100.000 <= follower_count <= 1.000.000`), con deduplicazione fino a un massimo di **75 post unici per account**.
* Durante il download dei contenuti multimediali, frequenti errori `HTTP 502 Bad Gateway` lato API hanno ridotto il volume di immagini rispetto ai post inizialmente raccolti; il disallineamento è stato gestito filtrando le coppie testo-immagine valide nella fase di fusione.

### Riepilogo del Corpus Raccolto

| Categoria | Account (Micro / Macro) | Post Unici (Micro / Macro) | Immagini Scaricate |
| --- | --- | --- | --- |
| **Food** | 13.867 (2.365 / 47) | 282 (104 / 174) | 92 |
| **Body Positivity** | 155 (45 / 4) | 894 (669 / 225) | 604 |
| **Fashion** | 182 (56 / 4) | 523 (276 / 247) | 363 |
| **Fitness** | 16.649 (5.551 / 164) | 160 (80 / 80) | 120 |

---

## Dettaglio Tecnico dei Moduli

### 1. Raccolta Dati (`Data_extaction`)

* **Fonte:** estrazione automatizzata via **Meta Content Library API** all'interno del MSRE.
* **Copertura:** moduli separati per ciascuno dei quattro domini tematici (*Body Positivity*, *Food*, *Fashion* e *Fitness*), dedicati al campionamento degli account (*micro* e *macro-influencer*), alla deduplicazione dei post e al download dei relativi commenti e contenuti multimediali.

### 2. Sentiment Analysis Domain-Specific (`Textual Model for Sentiment Analysis`)

* **Modello base:** `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (selezionato dalla whitelist di modelli approvati in ambiente MSRE).
* **Workflow:** campionamento e annotazione manuale per dominio (300 commenti iniziali + secondo campionamento di 150 commenti *hard* predetti come `Neutral`/`Negative`), fine-tuning supervisionato con `AdamW` e inferenza sull'intero set di commenti di ciascun dominio.

### 3. Estrazione Feature Visive (`Visual Features Extraction`)

* **Architettura:** `LightweightMultiTaskCNN` addestrata *from scratch* in PyTorch su immagini `224x224` (3 blocchi `Conv2d` 32 → 64 → 128 con `BatchNorm2d`, `ReLU`, `MaxPool2d`, `Dropout2d` e `AdaptiveAvgPool2d`, proiettati in un vettore latente a 64 dimensioni).
* **7 Teste Predittive (24 dimensioni di metadati visivi complessive):**
* *Globali:* `person_gate` (1, Sigmoid — rileva presenza umana), `scene_head` (4 classi), `framing_head` (4 classi).
* *Human-centric (condizionate alla presenza umana):* `skin_head` (1, Sigmoid — percentuale di pelle esposta), `bmi_head` (5 classi multi-label), `kin_head` (4 classi posturali), `garment_head` (5 classi multi-label di abbigliamento).



### 4. Modello Ibrido Multimodale (`Hybrid Model`)

* **Estrazione Feature & Ground Truth:**
* Feature testuali: sequenza completa `v_seq` `(128, 768)` e token globale `v_cls` `(768)` per commento e caption estratti dai modelli `mDeBERTa-v3` fine-tuned, più vettore sentiment codificato `(3)`.
* Feature visive: sequenza spaziale `v_img_seq` `(dim=128)` e vettore semantico concatenato `v_img_meta` `(dim=24)`.
* Annotazione manuale iniziale via widget, seguita da un'espansione semantica guidata tramite **similarità coseno** nello spazio latente per aumentare la rappresentatività delle classi rare (`Hate_Speech`, `Body_Shaming`, `Sexism`).


* **Architettura (`HybridHateSpeechModel`):**
1. Proiezione lineare di testo e immagine nello spazio condiviso `embed_dim=256`.
2. **Cross-Modal Attention (`nn.MultiheadAttention`, 8 head, dropout 0.2):** il commento interroga le feature spaziali dell'immagine.
3. **Late Fusion (1819 dimensioni):** concatenazione di `CMA (256) + Comm_CLS (768) + Capt_CLS (768) + Img_Meta (24) + Sentiment (3)`.
4. Classificatore MLP (`1819 → 512 → 3`) addestrato per 20 epoche (`batch_size=16`) con `pos_weights` automatici per mitigare lo sbilanciamento di classe.


* **Valutazione & Output:** modulo dedicato alla valutazione quantitativa, all'analisi qualitativa degli errori e alla generazione del report strutturato finale degli alert di moderazione.

### 5. Analisi Econometrica (`Econometrics Analysis`)

* Unione del report finale degli alert di moderazione con i metadati di commenti, post e account.
* Standardizzazione Z-score delle variabili numeriche (`follower_count_std`, `like_count_std`, `comment_count_std`) e verifica della multicollinearità tramite **Variance Inflation Factor (VIF)**.
* Stima di tre modelli di regressione logistica (`statsmodels.formula.api.logit`):
```python
formula = f"{variabile_dipendente} ~ follower_count_std + like_count_std + comment_count_std + C(domain)"

```


con categoria di riferimento `bopos` (*Body Positivity*) sulle variabili target `Alert_Hate`, `Alert_Body` e `Alert_Sex`.

---

## Risultati Principali e Limiti

### Sentiment Analysis (`mDeBERTa-v3-base`)

| Dominio | Accuracy | Macro F1-Score | Weighted F1-Score | Support (Test) |
| --- | --- | --- | --- | --- |
| **Food** | 98.11% | 0.98 | 0.98 | 53 |
| **Fashion** | 85.45% | 0.73 | 0.85 | 55 |
| **Body Positivity** | 78.18% | 0.66 | 0.79 | 55 |
| **Fitness** | 51.06% | 0.52 | 0.49 | 47 |

### Modulo di Image Analysis (`LightweightMultiTaskCNN`)

* **Task globali:** `Person` Accuracy 73.1% (ROC-AUC 0.7381); `Scene` Accuracy 73.5% (F1 0.82 su *Other*, 0.65 su *Text*).
* **Task human-centric:** `Framing` Accuracy 62.4%; `Kinesics` Accuracy 80.0%; `Skin Ratio` MAE 0.3167 / RMSE 0.3477; `BMI` Exact Match Ratio 27.07%; `Garments` Exact Match Ratio 70.68%. Le classi minoritarie risentono di forte *data starvation*.

### Sistema di Alert Multimodale (`HybridHateSpeechModel`, test set = 64 esempi)

| Classe | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **Hate Speech** | 0.00 | 0.00 | 0.00 | 1 |
| **Body Shaming** | 0.09 | 1.00 | 0.17 | 3 |
| **Sexism** | 0.04 | 1.00 | 0.07 | 1 |

### Analisi Econometrica (Regressione Logistica)

* **Multicollinearità assente:** VIF massimo pari a `2.64` (`follower_count_std`: 1.83; `like_count_std`: 1.82; `comment_count_std`: 2.64).
* **`Alert_Hate` (Pseudo $R^2 = 0.0657$, LLR $p = 8.45 \times 10^{-31}$):** associazione positiva significativa per il dominio *Food* ($\beta = 2.3126, p = 0.001$) e per il volume di commenti ($\beta = 0.5300, p < 0.001$); follower e like non significativi.
* **`Alert_Body` (Pseudo $R^2 = 0.1332$, LLR $p = 2.74 \times 10^{-82}$):** probabilità significativamente inferiore nei domini *Fashion*, *Fitness* e *Food* rispetto alla baseline *Body Positivity* ($p < 0.001$), e relazione inversa con il numero di commenti ($\beta = -0.5917, p < 0.001$).
* **`Alert_Sex` (Pseudo $R^2 = 0.1077$):** mancata convergenza MLE dovuta a separazione quasi-perfetta; stime non interpretabili.

### Limiti Principali

1. **Annotazione a singolo annotatore** priva di metriche di *inter-annotator agreement*.
2. **Estremo sbilanciamento delle classi** nel set annotato di tossicità e *data starvation* nella CNN addestrata *from scratch*, che hanno indotto sovra-generazione di falsi positivi a seguito dell'uso di `pos_weights` elevati.
3. **Vincoli infrastrutturali MSRE** (whitelist chiusa di modelli scaricabili ed errori HTTP 502 durante il download media).

---

## Requisiti e Dipendenze

Ambiente testato su Python 3.x con supporto CUDA (ove disponibile) all'interno di JupyterLab / MSRE.

Principali librerie Python richieste:

```bash
pip install torch torchvision transformers pandas numpy scikit-learn statsmodels matplotlib seaborn pillow tqdm ipywidgets

```

> **Dipendenza proprietaria:** la fase di raccolta dati nella repository `Data_extaction` richiede il pacchetto `metacontentlibraryapi` e l'accesso autorizzato al **Meta Secure Research Environment (MSRE)**.

---

## Ordine di Esecuzione

Per replicare la pipeline end-to-end (disponendo di accesso MSRE o di dataset strutturati secondo lo stesso schema), seguire i passaggi descritti nei rispettivi `README` di ciascuna repository:

1. **`Data_extaction`**: eseguire la raccolta di account, post, commenti e immagini per i quattro domini (*Body Positivity*, *Food*, *Fashion* e *Fitness*).
2. **`Textual Model for Sentiment Analysis`**: eseguire l'annotazione, il fine-tuning dei modelli `mDeBERTa-v3-base` per dominio e l'inferenza sentiment sui commenti raccolti.
3. **`Visual Features Extraction`**: annotare il campione pilota di immagini e addestrare la `LightweightMultiTaskCNN`.
4. **`Hybrid Model`**: estrarre le feature multimodali, costruire ed espandere la Ground Truth, addestrare e valutare `HybridHateSpeechModel` ed esportare il report finale degli alert.
5. **`Econometrics Analysis`**: unire gli alert ai metadati, calcolare il VIF e stimare i modelli di regressione logistica.

---

## Citazione

Se utilizzi o fai riferimento a questo codice o alla metodologia descritta, puoi citare la tesi come segue:

```bibtex
@mastersthesis{oliva2026oltresentiment,
  author  = {Morena Oliva},
  title   = {Oltre la Sentiment Analysis: Sviluppo di un Sistema di Alert Multimodale per la Rilevazione di Hate Speech e Body Shaming},
  school  = {Universit{\`a} del Salento, Dipartimento di Scienze Umane e Sociali},
  year    = {2026},
  note    = {Relatore: Prof. Marco Del Coco. Corso di Laurea Magistrale in Data Science per le Scienze Umane e Sociali (Tesi in Data Mining)}
}

```
