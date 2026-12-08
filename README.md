# News Intelligence Pipeline

End-to-end AI/ML pipeline on news articles: scraping, cleaning, LLM summarization, embeddings, clustering, cluster labeling and a transformer text classifier. A technical report is in `Project_Report.pdf`.

## Results

| Item | Value |
|---|---|
| Final model | roberta-base (title + summary as sentence pair, max length 192) |
| Classes | 17 |
| Test articles | 3,288 |
| Test accuracy | 0.9097 |
| Test macro-F1 | 0.9024 |
| Test weighted-F1 | 0.9096 |

The final model was chosen by validation macro-F1 (0.8879), not by test score.

### Experiments

| Exp | Model | Epochs | Best val F1 | Test accuracy | Test macro-F1 |
|---|---|---|---|---|---|
| 1 | distilroberta-base | 4 | 0.8828 | 0.9057 | 0.8977 |
| 2 | distilroberta-base | 8 (best: 7) | 0.8849 | 0.9082 | 0.8998 |
| 3 (final) | roberta-base | 4 | 0.8879 | 0.9097 | 0.9024 |

Training time of the final model: 505 seconds on a Kaggle GPU.

### Weakest classes (test F1)

Western Politics and Policy 0.804, Pakistan Education Initiatives 0.824, Pakistan Civic Affairs 0.835, Technology and AI 0.863.

Most frequent confusions: Civic Affairs <-> Education Initiatives, Politics and Judiciary -> Foreign Policy, Civic Affairs -> Foreign Policy / Floods and Weather.

### Accuracy by publisher (test)

The Nation 0.897 (n=1056), Express Tribune 0.928 (n=1030), Arab News Pakistan 0.905 (n=1024), Guardian 0.868 (n=68), BBC 0.929 (n=56), Dawn 0.941 (n=34), Business Recorder 0.944 (n=18). ProPakistani and CS Monitor have one test article each and are not meaningful.

## Pipeline and data funnel

| Stage | Folder | Output | Records |
|---|---|---|---|
| 1. Scraping | `Scraping/` | `Scraper_Data/scrapped_data.csv` | 71,038 articles (Dec 2024 - Dec 2026), success rate 0.8403 |
| 2. Cleaning | `Data_Clean/` | `Clean_Data/clean_data.csv` | 64,848 clean, 218 in review, 5,972 removed |
| 3. Summarization + features | `Preprocessing/` | `Processed_Data/` | 25,089 articles summarized |
| 4. Clustering | `Clustering/` | `Cluster_Data/cluster_data.csv` | 19 clusters + 2,509 unassigned |
| 5. Labeling | `Clustering/label_cluster.py` | labels + manual overrides | 17 final classes |
| 6. Split | `Preprocessing/split.py` | `Train-Test_Data/` | 15,339 / 3,287 / 3,288 |
| 7. Classifier | `Model/` | `Model_Result/` | accuracy 0.9097 |

### Scraping
RSS feeds (56) and sitemaps (6 sources), robots.txt respected, per-publisher share caps and monthly caps. Publishers: Express Tribune 28,800, The Nation 20,401, Arab News Pakistan 20,205, Guardian 656, BBC 448, Dawn 334, Business Recorder 172, ProPakistani 12, CS Monitor 10.

### Cleaning
Removed 5,972 records: 5,737 listing/tag pages, 190 exact duplicates, 31 same-lead duplicates, 6 corrupted, 5 invalid titles, 3 too short. Boilerplate lines removed by frequency and by pattern. Mojibake repaired. Missing author filled with "Unknown", description left empty. Counts reconcile (71,038 = 64,848 + 218 + 5,972).

### Summarization
Model: Qwen/Qwen2.5-7B-Instruct-AWQ, served with vLLM on Kaggle GPU T4 x2 (self-hosted, no API key), prompt v2, max 5 sentences. All 25,089 selected articles were summarized. Automatic checks: pass rate 98.6%, 352 articles flagged, average 3.89 sentences.

Subset: 8,000 articles each for The Nation, Express Tribune and Arab News Pakistan (spread evenly over months, seed 42), all articles of the 6 smaller sources. Reason: project time limit (a full run of 64,848 articles would take 9-12 hours).

### Features and clustering
Embeddings: sentence-transformers/all-MiniLM-L6-v2 (384-d) on "title. summary". TF-IDF + SVD used as a baseline. KMeans k=15 on PCA-50, then two catch-all clusters (C8, C9) were split after a manual purity check, giving 19 clusters. The 10% of articles with the lowest assignment confidence (2,509) are marked -1 and not used for training. HDBSCAN was compared and kept only as a reference column.

Cluster quality: silhouette (cosine) 0.0626, Davies-Bouldin 4.3688. Low silhouette is expected because news topics overlap.

### Labeling
Labels were proposed by an LLM (`openai/gpt-oss-120b` via the Groq API) from sampled central and random articles, checked with a second independent sample, then reviewed manually (`Cluster_Data/label_overrides.json`):
- 11 labels set in `label_overrides.json` (8 LLM labels replaced, clusters 15 and 16 merged into "Pakistan Civic Affairs", clusters 10 and 14 confirmed)
- cluster 9 (Public Health Concerns, 666 articles) marked unusable: mixed topics, excluded from training
- final status: approved 7, reviewed 11, unusable 1

### Split
Stratified 70/15/15 with seed 42. Files do not overlap (checked). Class imbalance 5.0 (largest 2,335, smallest 467), handled with class weights computed on the training set only.

## Limitations

- **Labels come from clustering.** The classifier input is the same text that was clustered, so test accuracy shows how well the model reproduces the cluster definitions. It is not agreement with independent human categories.
- **Publisher imbalance.** Three publishers make up about 99% of the dataset. Some clusters are dominated by one publisher (for example cluster 2, Saudi Arabia Affairs, is 91.8% Arab News Pakistan). The per-publisher accuracy table shows the model is not only learning the source, but the minority publishers have very few test articles.
- **Overlapping topics.** Civic Affairs, Education Initiatives, Politics and Foreign Policy overlap, which is where most errors are.
- **Near-duplicate articles** about one event can fall into different splits.
- **Summaries are LLM-generated** and can contain mistakes; automatic checks flagged 352 of 25,089.
- **Subset used.** Only 25,089 of 64,848 clean articles were summarized and clustered.
- **Deviation from PRD:** the summarization model was served locally instead of through a provider API.

## Setup and usage

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Run the stages in order (each reads its own `config.json`):

```
python Scraping/main.py --phase all
python Data_Clean/main.py
python Preprocessing/main.py          # summaries come from the Kaggle notebook, see Preprocessing/config.json
python Clustering/main.py
python Clustering/refine_clusters.py
python Clustering/label_cluster.py    # needs LLM_API_KEY (and optionally LLM_BASE_URL, LLM_MODEL) in the environment
python Preprocessing/split.py
python Model/main.py all --data-dir Train-Test_Data --out-dir Model_Result
```

Predict one article:

```
python Model/main.py predict --title "..." --summary "..."
```

Notes:
- `Clustering/main.py` has no command-line options and re-runs the whole clustering. Run it only on purpose.
- Training was done on Kaggle (GPU); the notebook is in `Model/kaggle/`.
- API keys are never stored in files; set them as environment variables.
- Everything is seeded with 42.

## API key setup

Only cluster labeling needs an API key. It uses an OpenAI-compatible endpoint (we used `openai/gpt-oss-120b` on Groq). Create a key at your provider, copy `.env.example` to `.env` and fill it in, or set the variables in the shell:

```
$env:LLM_API_KEY="your-key"
$env:LLM_BASE_URL="<provider base url>"
$env:LLM_MODEL="<model name>"
```

Keys are never stored in the repository. Summarization used a self-hosted Qwen2.5-7B-Instruct-AWQ model (vLLM on Kaggle GPU), so it needs no key.

## Configuration

Every stage reads its own `config.json` (paths, seed 42, thresholds). Main settings:

| File | Main parameters |
|---|---|
| `Scraping/config.json` | RSS feeds, request timeout and retries, robots.txt, per-domain delays, publisher share and monthly caps |
| `Data_Clean/config.json` | minimum content length, duplicate rules, boilerplate patterns, date window |
| `Preprocessing/config.json` | summarization settings, embedding model, TF-IDF, PCA and UMAP, split ratios |
| `Clustering/config.json` | KMeans k values, HDBSCAN sizes, unassigned quantile, cluster refinement, labeling sampling and LLM settings |
| `Model/config.json` | model name, max length, epochs, batch size, learning rate, class weights, early stopping |

## Data in this repository

Full datasets are large, so GitHub only holds 200-row samples (`*_sample.csv`, random, seed 42, full text, no columns cut), for academic review only. They show how the data changes at each stage:

| Stage | Sample |
|---|---|
| Raw scrape | `Scraper_Data/scrapped_data_sample.csv` |
| Cleaned | `Clean_Data/clean_data_sample.csv` (plus removed and review samples) |
| Summarized | `Processed_Data/processed_data_sample.csv` |
| Clustered and labeled | `Cluster_Data/cluster_data_sample.csv` |
| Train / val / test | `Train-Test_Data/*_sample.csv` |

The complete datasets, model weights and checkpoints are in the submitted ZIP.

## Project structure

```
Scraping/  Data_Clean/  Preprocessing/  Clustering/  Model/
Scraper_Data/  Clean_Data/  Processed_Data/  Cluster_Data/  Train-Test_Data/
Model_Result/  Experiments/  logs/  requirements.txt  Project_Report.pdf
```

Extra: `Summarization/` (pilot runs), `Validation/` (cleaning checks), `docs/` (feed and sitemap checks).