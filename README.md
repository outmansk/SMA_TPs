# 🎓 Travaux Pratiques - Intelligence Artificielle S4

Ce dépôt regroupe l'ensemble des Travaux Pratiques (TP) réalisés dans le cadre du module **Intelligence Artificielle & Systèmes Multi-Agents (S4)**.

**Étudiant :** Outman skikin  
**Année Universitaire :** 2025-2026  

---

## 📂 Organisation du Dépôt

Le dépôt est structuré en sous-dossiers indépendants pour chaque TP :

### 📓 [TP1 : Tokenisation & Premier Contact LLM](./TP1_SMA/)
* **Description** : Prise en main de l'environnement (UV, venv), exploration de la tokenisation avec Tiktoken, et premier appel à un LLM (Google Gemini) via LangChain avec un prompt structuré (rôle système + message utilisateur).
* **Fichiers** :
  - `sma_(1).ipynb` : Notebook principal couvrant la tokenisation et l'appel LLM.
  - `REPONSES.md` : Rapport théorique et pratique (analyse des tokens, observations sur le tokenizer).
  - `screenshots tp 1/` : Captures d'écran des sorties du notebook.


### 📓 [TP2 : Prompt Engineering & Analyse de Sentiment](./TP2_Prompt_Engineering/)
* **Description** : Utilisation des grands modèles de langage (LLM) pour des tâches de classification de texte (analyse de sentiment), tokenisation via Tiktoken et comparaison d'API (OpenAI vs Ollama local).
* **Fichiers** :
  - `prompttoken.ipynb` : Notebook complet avec tests d'API et simulation de tokenisation.
  - `REPONSES.md` : Rapport de TP complet avec toutes les réponses rédigées.
  - `screenshots/` : Captures d'écran des sorties.
  - `.env.example` : Modèle de configuration des variables d'environnement.

### 📓 [TP3 : Descente de Gradient, K-NN & RAG](./TP3_Systemes_Multi_Agents/)
* **Description** : Étude théorique et implémentation de la Descente de Gradient pour la Régression Linéaire, application de K-NN pour la vision par ordinateur, et construction d'un système RAG (Retrieval-Augmented Generation) complet avec évaluation de fidélité et interface graphique Streamlit.
* **Fichiers** :
  - `systemmultiagents.ipynb` : Notebook traitant de la Descente de Gradient et de la classification de chiffres manuscrits via K-NN.
  - `rag.ipynb` : Notebook d'étude et d'implémentation du pipeline RAG avec évaluation Groundness.
  - `rag.py` : Application interactive Streamlit (Chatbot) pour le chargement de PDF et la génération de réponses intelligentes.
  - `REPONSES.md` : Rapport théorique et pratique de synthèse complet pour le TP3.
  - `pdfs/` : Dossier contenant le document d'étude PDF de référence (`nc346.pdf`).

---

## 🚀 Comment exécuter les TPs ?

Chaque sous-dossier contient ses propres dépendances et guides d'exécution détaillés.

1. **Cloner le dépôt** :
   ```bash
   git clone https://github.com/outmansk/SMA_TPs.git
   cd SMA_TPs
   ```
2. **Pour le TP2 (Prompt Engineering)**, n'oubliez pas de configurer votre clé d'API OpenAI dans un fichier `.env` basé sur `.env.example`.

---

## 🎓 Concepts Clés Maîtrisés

- **Apprentissage Profond** : Rétropropagation, MLP, fonctions d'activation, optimisation par gradient.
- **NLP & GenAI** : Tokenisation, Prompt Engineering, orchestration de LLMs avec LangChain (OpenAI & Ollama).
- **Systèmes Distribués** : Modélisation comportementale et communication au sein de Systèmes Multi-Agents.
