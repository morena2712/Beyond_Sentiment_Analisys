*English translation below*

# README: Pipeline di Active Learning e Fine-Tuning per Sentiment Analysis Multidominio nel Meta SRE

Questo repository contiene uno script per l'addestramento e il fine-tuning di un modello linguistico per l'analisi del sentiment a 3 classi (Positivo, Neutro, Negativo). Il codice è strutturato per analizzare commenti social estratti da profili "micro" e "macro" appartenenti a quattro specifici domini di analisi: **BoPos (Body Positivity), Fitness, Food e Fashion**.

## Fallimento della Zero-Shot Classification

Il modello di partenza selezionato è `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, noto nella comunità scientifica per le sue eccellenti capacità di inferenza "zero-shot".

Tuttavia, si è deciso di scartare l'approccio zero-shot perché falliva sistematicamente nella classificazione corretta dei commenti.
Il linguaggio utilizzato sui social media nei settori analizzati è denso di:

* Slang, emoji e neologismi.
* Ironia e sarcasmo.
* Ambiguità intrinseca del dominio (es. nel dominio BoPos o Fitness, parole che normalmente avrebbero un'accezione negativa vengono usate con intenti di supporto o empowerment).

Il modello zero-shot non riusciva a cogliere queste sfumature contestuali. Da qui è nata la necessità di costruire una **pipeline di fine-tuning iterativo basata su un campionamento intelligente (Active Learning)**.

## Flusso di Esecuzione

Il codice implementa una strategia mirata per massimizzare l'efficacia del modello riducendo al minimo il lavoro di etichettatura manuale, ripetendo questo ciclo per ciascuno dei 4 domini:

1. **Campionamento Iniziale (Sampling):** Estrae un campione casuale di 300 commenti dai dataset "micro" e "macro", poi etichettati manualmente.
2. **Primo Fine-Tuning:** Addestra il modello mDeBERTa su questi primi 300 commenti, adattando i pesi al gergo specifico del dominio.
3. **Inferenza (Prima Analisi):** Il modello effettua una previsione del sentiment sull'intero dataset del dominio.
4. **Hard Negative Mining:** Il codice va a "pescare" fino a 150 commenti che il modello ha classificato come `Neutral` o `Negative` (le classi più difficili e rare).
5. **Secondo Fine-Tuning:** Questi casi complessi vengono etichettati manualmente e uniti ai 300 iniziali per un secondo e definitivo ciclo di addestramento, rendendo il modello estremamente robusto.

## Giustificazione delle Scelte Tecniche

Lavorare all'interno del Meta SRE ha guidato molte delle decisioni architetturali e ingegneristiche di questo script:

* **Scelta del Modello Base (`mDeBERTa-v3-base` invece di LLM via API):**
* Il Meta SRE è un ambiente *air-gapped* o con restrizioni di rete severissime per proteggere i dati degli utenti. Non è possibile effettuare chiamate API a modelli commerciali esterni (come OpenAI GPT-4 o Anthropic Claude). `mDeBERTa-v3-base` è un modello open-source che può essere scaricato (tramite le librerie interne `fbri.package_managers`) ed eseguito interamente in locale sui server sicuri. Inoltre, le sue dimensioni "base" permettono un caricamento agile nella memoria delle GPU disponibili nell'ambiente.

* **Gestione dello Sbilanciamento delle Classi (`class_weights`):**
* Nei dataset dei commenti social, le classi sono fortemente sbilanciate (spesso i commenti positivi sono la stragrande maggioranza). La loss function pesata `nn.CrossEntropyLoss(weight=class_weights)` forza il modello a dare maggiore importanza agli errori commessi sulle classi minoritarie (Neutro/Negativo), evitando che banalizzi le previsioni prevedendo sempre la classe maggioritaria.

* **Ottimizzazione delle Risorse (`max_length=128` e `batch_size=20`):**
* Fissare la lunghezza dei token a 128 (sufficiente per l'80-90% dei commenti Instagram/Facebook) e mantenere un batch size ridotto a 20 garantisce che il modello stia nei limiti della VRAM (Virtual RAM) assegnata al container di ricerca, evitando errori di *Out-Of-Memory (OOM)* durante la fase di backpropagation.

* **Ottimizzatore e Learning Rate Basso (`1e-5` / `2e-5`):**
* Utilizzando dataset di fine-tuning piccolissimi (300-450 commenti totali), un learning rate elevato distruggerebbe i pesi pre-addestrati del modello (catastrophic forgetting). Un learning rate microscopico con l'ottimizzatore `AdamW` permette di adattare il modello in modo "delicato" e stabile.

* **Epoch limitati (`num_epochs = 4` o `6`):**
* Addestrare una rete neurale complessa su soli 240/300 esempi di training per troppe epoche porta irrimediabilmente all'overfitting. 4-6 epoche massimizzano l'apprendimento fermandosi appena prima che l'overfitting diventi critico.

---

# README: Active Learning and Fine-Tuning Pipeline for Multi-domain Sentiment Analysis in the Meta SRE

This repository contains a script for the training and fine-tuning of a language model for 3-class sentiment analysis (Positive, Neutral, Negative). The code is structured to analyze social media comments extracted from "micro" and "macro" profiles belonging to four specific analysis domains: BoPos (Body Positivity), Fitness, Food, and Fashion.

## Failure of Zero-Shot Classification

The selected baseline model is `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, known in the scientific community for its excellent "zero-shot" inference capabilities.
However, it was decided to discard the zero-shot approach because it systematically failed to correctly classify the comments. The language used on social media in the analyzed sectors is dense with:

* Slang, emojis, and neologisms.
* Irony and sarcasm.
* Intrinsic domain ambiguity (e.g., in the BoPos or Fitness domains, words that would normally have a negative connotation are used with supportive or empowering intents).

The zero-shot model failed to capture these contextual nuances. Hence the need to build an iterative fine-tuning pipeline based on intelligent sampling (Active Learning).

## Execution Flow

The code implements a targeted strategy to maximize the model's effectiveness while minimizing manual labeling work, repeating this cycle for each of the 4 domains:

1. **Initial Sampling:** Extracts a random sample of 300 comments from the "micro" and "macro" datasets, which are then manually labeled.
2. **First Fine-Tuning:** Trains the mDeBERTa model on these first 300 comments, adapting the weights to the domain-specific jargon.
3. **Inference (First Analysis):** The model predicts the sentiment for the entire domain dataset.
4. **Hard Negative Mining:** The code "fishes out" up to 150 comments that the model classified as Neutral or Negative (the most difficult and rare classes).
5. **Second Fine-Tuning:** These complex cases are manually labeled and combined with the initial 300 for a second and final training cycle, making the model extremely robust.

## Justification of Technical Choices

Working within the Meta SRE guided many of the architectural and engineering decisions of this script:

* **Base Model Selection (`mDeBERTa-v3-base` instead of LLM via API):**
The Meta SRE is an air-gapped environment or one with very severe network restrictions to protect user data. It is not possible to make API calls to external commercial models (such as OpenAI GPT-4 or Anthropic Claude). `mDeBERTa-v3-base` is an open-source model that can be downloaded (via the internal `fbri.package_managers` libraries) and run entirely locally on secure servers. Furthermore, its "base" size allows for agile loading into the memory of the GPUs available in the environment.
* **Class Imbalance Management (`class_weights`):**
In social media comment datasets, classes are heavily imbalanced (positive comments are often the vast majority). The weighted loss function `nn.CrossEntropyLoss(weight=class_weights)` forces the model to give greater importance to errors made on minority classes (Neutral/Negative), preventing it from trivializing predictions by always predicting the majority class.
* **Resource Optimization (`max_length=128` and `batch_size=20`):**
Fixing the token length to 128 (sufficient for 80-90% of Instagram/Facebook comments) and keeping a reduced batch size of 20 ensures that the model stays within the VRAM (Virtual RAM) limits assigned to the research container, avoiding Out-Of-Memory (OOM) errors during the backpropagation phase.
* **Optimizer and Low Learning Rate (`1e-5` / `2e-5`):**
Using very small fine-tuning datasets (300-450 total comments), a high learning rate would destroy the model's pre-trained weights (catastrophic forgetting). A microscopic learning rate with the AdamW optimizer allows the model to adapt in a "delicate" and stable manner.
* **Limited Epochs (`num_epochs = 4` or `6`):**
Training a complex neural network on only 240/300 training examples for too many epochs inevitably leads to overfitting. 4-6 epochs maximize learning, stopping just before overfitting becomes critical.
