# TP3 : Descente de Gradient, K-NN & RAG

## 📋 Informations

- **Étudiant :** Outman Skikin
- **Date :** Mai 2026
- **Matière :** Systèmes Multi-Agents / Intelligence Artificielle
- **Professeur :** Enseignant de SMA

---

## 🎯 Objectifs

- Implémenter la **Descente de Gradient** pour une régression linéaire (sans bibliothèque ML)
- Appliquer **K-NN** pour la reconnaissance de chiffres manuscrits (dataset Digits de Scikit-Learn)
- Construire un pipeline **RAG** (Retrieval-Augmented Generation) complet
- Déployer une **application Streamlit** interactive (chatbot sur PDF)

---

## 📁 Structure du Dossier

```
TP3_Systemes_Multi_Agents/
├── systemmultiagents.ipynb  ← Partie 1 & 2 : Gradient + K-NN (avec outputs)
├── rag.ipynb                ← Partie 3 : Pipeline RAG complet + évaluation
├── rag.py                   ← Application Streamlit interactive (chatbot PDF)
├── rag_juge.gif             ← Démonstration animée de l'app (LLM-as-a-judge)
├── upm_rag.png              ← Logo affiché dans l'interface Streamlit
├── pdfs/                    ← Documents PDF de référence pour le RAG
├── REPONSES.md              ← Rapport théorique et pratique complet
├── pyproject.toml           ← Dépendances Python (UV)
├── .env.example             ← Template de configuration des clés API
└── README.md                ← Ce fichier
```

---

## 🚀 Utilisation

### Prérequis

- Python 3.11+
- Clé API OpenAI (pour `rag.py` et `rag.ipynb`)

### Installation des dépendances

```bash
# Avec UV (recommandé)
uv sync

# Ou avec pip
pip install chromadb langchain langchain-community langchain-openai \
            langchain-text-splitters pypdf2 python-dotenv streamlit
```

### Configuration de la clé API

```bash
# Copiez le template
cp .env.example .env

# Éditez .env et ajoutez votre clé OpenAI
# OPENAI_API_KEY=sk-proj-...
```

### Exécution des Notebooks

```bash
# Partie 1 & 2 : Descente de Gradient + K-NN
jupyter notebook systemmultiagents.ipynb

# Partie 3 : Pipeline RAG
jupyter notebook rag.ipynb
```

### Lancement de l'Application Streamlit (RAG Chatbot)

```bash
streamlit run rag.py
```

L'application s'ouvre dans votre navigateur sur `http://localhost:8501`.

**Utilisation :**
1. Dans la barre latérale, importez un ou plusieurs fichiers PDF
2. Cliquez sur **Submit** pour indexer les documents
3. Posez vos questions dans la zone de texte principale

---

## 📊 Résultats Principaux

### Partie 1 — Régression Linéaire avec Descente de Gradient

- Implémentation **from scratch** (numpy uniquement)
- Dataset synthétique : y = 4 + 3X + bruit gaussien (100 points)
- Algorithme : MSE comme fonction de coût, mise à jour simultanée des paramètres
- Convergence atteinte après ~1000 itérations (learning_rate = 0.01)

### Partie 2 — Classification K-NN

- Dataset : **Digits** (Scikit-Learn) — 1797 images 8×8 px, 10 classes (0-9)
- Choix de K : `k = ⌊√1797⌋ = 42` (règle empirique √n)
- **Score obtenu : 96.55%** de précision sur l'ensemble d'entraînement
- Test sur image #100 : prédit `4`, réel `4` ✅

### Partie 3 — RAG (Retrieval-Augmented Generation)

- **Loader :** `PyPDFLoader`
- **Splitter :** `RecursiveCharacterTextSplitter` (chunk_size=512, overlap=16)
- **Embeddings :** OpenAI `text-embedding-ada-002`
- **Vector Store :** ChromaDB
- **LLM :** GPT-4o (température = 0)
- **Évaluation :** LLM-as-a-judge (GPT-4o évalue la fidélité des réponses)

---

## 🎓 Concepts Appris

- ✅ Implémentation de la descente de gradient en Python pur
- ✅ Compréhension du biais/variance avec K-NN
- ✅ Architecture complète d'un pipeline RAG
- ✅ Chunking et embeddings de documents
- ✅ Récupération vectorielle avec ChromaDB
- ✅ Évaluation de la fidélité (Groundness) avec LLM-as-a-judge
- ✅ Développement d'applications interactives avec Streamlit

---

## 👤 Auteur

**Outman Skikin** — Étudiant en IA / S4
**Année Universitaire :** 2025-2026
