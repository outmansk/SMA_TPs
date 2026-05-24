# TP1 : Tokenisation & Premier Contact avec les LLMs

## 📋 Informations

- **Étudiant :** Outman Skikin
- **Date :** Mai 2026
- **Matière :** Systèmes Multi-Agents / Intelligence Artificielle
- **Professeur :** Enseignant de SMA

---

## 🎯 Objectifs

- Comprendre le concept de **tokenisation** des LLMs
- Utiliser la bibliothèque **Tiktoken** (tokenizer d'OpenAI)
- Effectuer un premier appel à un **LLM** (Google Gemini) via LangChain
- Appliquer un prompt structuré (rôle système + message utilisateur)

---

## 📁 Structure du Dossier

```
TP1_SMA/
├── sma_(1).ipynb       ← Notebook principal (tokenisation + appel LLM)
├── screenshots tp 1/   ← Captures d'écran des sorties
└── README.md           ← Ce fichier
```

---

## 🚀 Utilisation

### Prérequis

- Python 3.11+
- Clé API Google Gemini (gratuite sur [aistudio.google.com](https://aistudio.google.com/))

### Installation des dépendances

```bash
pip install tiktoken langchain langchain-google-genai
```

### Exécution du Notebook

- **Option recommandée : Google Colab**
  Ouvrir `sma_(1).ipynb` dans Colab, entrer votre clé API Gemini quand demandé.

- **En local avec Jupyter :**
  ```bash
  jupyter notebook sma_(1).ipynb
  ```

---

## 📊 Résultats Principaux

### Phase 1 : Tokenisation avec Tiktoken

- **Tokenizer utilisé :** `o200k_base` (GPT-4o)
- **Prompt testé :** `"Vous êtes un expert en marketing digital. C'est quoi un digital marketer ?"`
- **Nombre de tokens :** 16 tokens pour 74 caractères
- **Ratio :** 0.216 token/caractère (très efficace pour le français)

### Phase 2 : Appel au LLM (Google Gemini)

- Modèle : **Gemini 2.0 Flash** via `langchain-google-genai`
- Authentification sécurisée via `getpass`
- Test de prompt avec rôle système : *"expert en marketing digital"*

---

## 🎓 Concepts Appris

- ✅ Fonctionnement de la tokenisation (encodage/décodage)
- ✅ Différence entre tokens et caractères
- ✅ Utilisation du tokenizer `o200k_base` de GPT-4o
- ✅ Structure d'un appel LLM via LangChain (rôle système + message utilisateur)
- ✅ Sécurisation des clés API (`getpass`, variables d'environnement)

---

## 👤 Auteur

**Outman Skikin** — Étudiant en IA / S4
**Année Universitaire :** 2025-2026
