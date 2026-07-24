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
