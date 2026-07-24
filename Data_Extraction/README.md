*English translation below*

# README: Pipeline di Data Collection Instagram per Analisi Multidominio nel Meta SRE

Questo repository contiene una serie di script Python progettati per estrarre in modo sistematico account, post, commenti e file multimediali da Instagram. La raccolta dati si concentra su quattro domini specifici: **BoPos (Body Positivity)**, **Fashion**, **Fitness** e **Food**.

Il codice è stato sviluppato per essere eseguito esclusivamente all'interno del **Meta Secure Research Environment (SRE)**, utilizzando le librerie API interne ufficiali (`metacontentlibraryapi`) per garantire la conformità alla privacy e alle policy di accesso ai dati di Meta.

## Obiettivo

L'obiettivo di questa pipeline è costruire un dataset testuale e visivo bilanciato e rappresentativo del discorso pubblico su Instagram attorno a quattro macro-temi. Il codice segmenta l'analisi confrontando due tipologie di creatori: i **Micro Influencer** e i **Macro Influencer**.

Questo approccio permette di analizzare come varia il linguaggio (tramite i commenti testuali) a seconda del livello di popolarità dell'account.

## Flusso di Esecuzione

Ogni script segue un pattern identico replicato per i diversi domini:

* **1. Ricerca degli Account (Discovery):**
Il codice interroga l'API per trovare account pertinenti usando stringhe di ricerca e operatori logici molto specifici (es. `bodypositivity (plussize|chubby|curvy)-(clothing fitness fit muscle)`).

* **2. Classificazione Micro/Macro Influencer:**
I risultati vengono filtrati in base al numero di follower: tra 1.000 e 100.000 per i Micro, e tra 100.000 e 1.000.000 per i Macro.

* **3. Estrazione dei Post:**
Vengono recuperati i post fotografici (`"content_types":"photos"`) in lingua inglese (`"lang":"en"`) per un sottoinsieme di questi influencer.

* Un filtro personalizzato (`posts_per_account`) limita i risultati a un massimo di 75 post per singolo account.

* **4. Raccolta dei Commenti a Blocchi (Chunking):**
Per i post selezionati, il codice richiede tutti i commenti associati (`"fetch_all":1`) elaborando gli ID dei post a blocchi di 250 alla volta.

* I commenti vengono salvati in file JSON locali (es. `commenti_micro_BoPos.json`, `commenti_macro_BoPos.json`).

* **5. Download Multimediale:**
Infine, le immagini relative ai post vengono scaricate tramite la funzione `download_multimedia_by_content_ids`, elaborando gli ID a blocchi di 10 alla volta.

##  Giustificazione delle Scelte Tecniche e dei Parametri nel Meta SRE

Lavorare all'interno del Meta SRE impone vincoli rigidi sulle modalità di richiesta, estrazione e archiviazione dei dati. Le scelte implementative riflettono queste necessità:

* **Uso esclusivo di `MetaContentLibraryAPIClient`:**
Nell'ambiente di ricerca sicuro non è permesso utilizzare scraper di terze parti per interrogare le interfacce web pubbliche. L'uso dell'API interna è l'unico metodo conforme per accedere ai metadati, garantendo che le query siano tracciate e che i dati sensibili non escano dal server sicuro.

* **Il limite `max_per_account=75`:**
Senza questa funzione, un account che pubblica 10 volte al giorno inonderebbe il dataset, creando un forte "bias dell'autore". Limitare a 75 i post per creatore assicura che il dataset finale rifletta una pluralità di voci e stili comunicativi, rendendo la successiva analisi molto più generalizzabile.

* **Paginazione e "Chunking" (`for i in range(0, len(ids), 250)` / `10`):**
L'API di Meta impone limiti rigorosi sulla dimensione dei payload per evitare sovraccarichi dei database interni. Chiedere i commenti per migliaia di post in una singola query causerebbe un errore di timeout o il blocco della richiesta. Suddividere le chiamate in batch (250 per i commenti, 10 per i file multimediali pesanti) garantisce un'estrazione fluida e sicura.

* **Uso massiccio di `time.sleep(60)`:**
Le richieste all'API generano "async jobs" (job asincroni). Il sistema SRE accoda queste richieste insieme a quelle di centinaia di altri ricercatori. Inserire pause di 60 secondi tra una chiamata e l'altra compie due funzioni vitali: permette al backend di completare la raccolta dei dati prima che lo script tenti di richiamarli (`get_data()`) e impedisce di far scattare i sistemi interni di rate-limiting per un numero eccessivo di richieste al minuto.

* **Filtro per Lingua (`"lang":"en"`):**
Le query iniziali (es. "bodypositivity", "skinny", "healthy") si basano su keyword inglesi. Forzare il recupero di post in inglese standardizza il testo per i successivi modelli di Natural Language Processing, eliminando il "rumore" di lingue non coperte efficacemente dai tokenize

---

# README: Instagram Data Collection Pipeline for Multi-domain Analysis in the Meta SRE

This repository contains a series of Python scripts designed to systematically extract accounts, posts, comments, and multimedia files from Instagram. The data collection focuses on four specific domains: **BoPos (Body Positivity)**, **Fashion**, **Fitness**, and **Food**.

The code was developed to run exclusively within the **Meta Secure Research Environment (SRE)**, using the official internal API libraries (`metacontentlibraryapi`) to ensure compliance with Meta's privacy and data access policies.

## Objective

The objective of this pipeline is to build a balanced textual and visual dataset that is representative of the public discourse on Instagram around four macro-themes. The code segments the analysis by comparing two types of creators: **Micro Influencers** and **Macro Influencers**.

This approach allows analyzing how language varies (via textual comments) depending on the account's popularity level.

## Execution Flow

Each script follows an identical pattern replicated across the different domains:

* **1. Account Discovery:**
The code queries the API to find relevant accounts using highly specific search strings and logical operators (e.g., `bodypositivity (plussize|chubby|curvy)-(clothing fitness fit muscle)`).
* **2. Micro/Macro Influencer Classification:**
The results are filtered based on the follower count: between 1,000 and 100,000 for Micro, and between 100,000 and 1,000,000 for Macro.
* **3. Post Extraction:**
Photographic posts (`"content_types":"photos"`) in English (`"lang":"en"`) are retrieved for a subset of these influencers.
* A custom filter (`posts_per_account`) limits the results to a maximum of 75 posts per single account.
* **4. Block Comment Collection (Chunking):**
For the selected posts, the code requests all associated comments (`"fetch_all":1`), processing the post IDs in chunks of 250 at a time.
* The comments are saved in local JSON files (e.g., `commenti_micro_BoPos.json`, `commenti_macro_BoPos.json`).
* **5. Multimedia Download:**
Finally, the images related to the posts are downloaded via the `download_multimedia_by_content_ids` function, processing the IDs in chunks of 10 at a time.

## Justification of Technical Choices and Parameters in the Meta SRE

Working within the Meta SRE imposes strict constraints on the methods for requesting, extracting, and storing data. The implementation choices reflect these needs:

* **Exclusive use of `MetaContentLibraryAPIClient`:**
In the secure research environment, it is not permitted to use third-party scrapers to query public web interfaces. The use of the internal API is the only compliant method to access metadata, ensuring that queries are tracked and sensitive data does not leave the secure server.
* **The `max_per_account=75` limit:**
Without this function, an account publishing 10 times a day would flood the dataset, creating a strong "author bias". Limiting posts to 75 per creator ensures that the final dataset reflects a plurality of voices and communication styles, making the subsequent analysis much more generalizable.
* **Pagination and "Chunking" (`for i in range(0, len(ids), 250)` / `10`):**
Meta's API imposes strict limits on payload sizes to avoid overloading internal databases. Requesting comments for thousands of posts in a single query would cause a timeout error or block the request. Splitting the calls into batches (250 for comments, 10 for heavy multimedia files) ensures smooth and safe extraction.
* **Extensive use of `time.sleep(60)`:**
API requests generate "async jobs". The SRE system queues these requests along with those of hundreds of other researchers. Inserting 60-second pauses between calls serves two vital functions: it allows the backend to complete data collection before the script attempts to retrieve it (`get_data()`) and prevents triggering internal rate-limiting systems for an excessive number of requests per minute.
* **Language Filter (`"lang":"en"`):**
The initial queries (e.g., "bodypositivity", "skinny", "healthy") are based on English keywords. Forcing the retrieval of English posts standardizes the text for subsequent Natural Language Processing models, eliminating the "noise" from languages not effectively covered by tokenizers.
