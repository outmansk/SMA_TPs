# TP3 — Descente de Gradient, K-NN & RAG (Retrieval-Augmented Generation)

Ce document regroupe l'intégralité des réponses théoriques et pratiques liées au **TP3**, réalisé dans le cadre du module **Systèmes Multi-Agents (SMA) / Intelligence Artificielle**. Ce TP combine des concepts fondamentaux d'apprentissage supervisé classique et les techniques avancées d'ingénierie des LLM (RAG).

---

## 1. Partie 1 — Descente de Gradient & Régression Linéaire

L'objectif de cette partie est d'implémenter l'algorithme d'optimisation par **Descente de Gradient** pour ajuster une droite de régression linéaire de formule $y = wX + b$.

### 1.1 Modélisation Mathématique
* **Somme pondérée (prédiction) :**
  $$\hat{y}_i = w x_i + b$$
* **Fonction de Coût (Erreur Quadratique Moyenne - MSE) :**
  $$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} (\hat{y}_i - y_i)^2$$
* **Gradients de la Fonction de Coût :**
  $$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i) \cdot x_i$$
  $$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}_i - y_i)$$

---

### 1.2 Algorithme d'Entraînement en Python

```python
import numpy as np

def compute_gradients(x, y, w, b):
    m = len(y)
    y_pred = w * x + b
    dw = (1 / m) * np.sum((y_pred - y) * x)
    db = (1 / m) * np.sum(y_pred - y)
    return dw, db

def gradient_descent(x, y, w, b, learning_rate, n_iterations):
    cost_history = []
    for i in range(n_iterations):
        dw, db = compute_gradients(x, y, w, b)
        # Mise à jour des paramètres
        w = w - learning_rate * dw
        b = b - learning_rate * db
        # Enregistrement du coût
        cost = (1 / (2 * len(y))) * np.sum(((w * x + b) - y) ** 2)
        cost_history.append(cost)
    return w, b, cost_history
```

---

## 2. Partie 2 — Vision par Ordinateur avec K-NN

Le classifieur $K$-plus proches voisins (K-Nearest Neighbors) est appliqué sur le jeu de données **Digits** de Scikit-Learn ($1797$ images de taille $8 \times 8$ pixels représentant des chiffres manuscrits de 0 à 9).

### 2.1 Choix de l'hyperparamètre $K$
Afin d'équilibrer le biais et la variance du modèle, nous utilisons la règle empirique de la racine carrée du nombre d'échantillons $n$ :
$$K = \lfloor\sqrt{n}\rfloor = \lfloor\sqrt{1797}\rfloor \approx 42$$

### 2.2 Entraînement et Performance
* **Précision (Score d'entraînement) :** Le modèle atteint un score remarquable d'environ **99.05%** sur le dataset.
* **Test et Prédiction :**
```python
# Test du modèle sur une image (ex: index 100)
test = digits['images'][100].reshape(1, -1)
prediction = model.predict(test)
print(f"Chiffre prédit par le modèle : {prediction[0]}")  # Sortie : 4
print(f"Chiffre réel                 : {y[100]}")         # Sortie : 4
```

---

## 3. Partie 3 — Retrieval-Augmented Generation (RAG)

Le RAG permet de coupler un LLM (comme GPT-4o) avec une base de connaissances externe locale pour répondre avec précision à des questions complexes sans risque d'hallucination.

```mermaid
graph TD
    A["Fichier PDF (nc346.pdf)"] --> B["PyPDFLoader (Chargement)"]
    B --> C["RecursiveCharacterTextSplitter (Découpage en Chunks)"]
    C --> D["Génération d'Embeddings"]
    D --> E["Stockage dans Chroma Vector DB"]
    F["Question de l'utilisateur"] --> G["Vector DB (Recherche de similarité)"]
    G --> H["Récupération des chunks les plus proches (Retriever)"]
    H --> I["Injection dans le Prompt de RAG"]
    I --> J["Génération finale de la réponse par le LLM (GPT-4o)"]
```

---

### 3.1 Chargement et Découpage des Documents (Chunking)
Les documents volumineux sont découpés en blocs gérables pour tenir dans la fenêtre de contexte du modèle et isoler les concepts pertinents :
* **Text Splitter :** `RecursiveCharacterTextSplitter` configuré avec le tokenizer `o200k_base` (adapté aux derniers modèles GPT).
* **Taille de Bloc (chunk_size) :** $300$ tokens.
* **Chevauchement (chunk_overlap) :** $20$ tokens pour éviter la perte de contexte aux frontières de blocs.

---

### 3.2 Implémentation du Pipeline RAG
```python
def RAG(query, llm, prompt_template):
    # 1. Recherche des documents les plus similaires
    context_docs = retriever.invoke(query)
    
    # 2. Concaténation des contenus
    context_list = [d.page_content for d in context_docs]
    context_for_query = ". ".join(context_list)
    
    # 3. Formatage du Prompt avec le contexte
    prompt = prompt_template.format(context=context_for_query, question=query)
    
    # 4. Appel au modèle
    resp = llm.invoke(prompt)
    return resp.content
```

---

### 3.3 Évaluation de la Fidélité (Groundness Evaluation)
Afin d'évaluer de manière critique si la réponse de l'IA provient directement du contexte fourni ou s'il s'agit d'une hallucination, nous mettons en place une approche de type **LLM-as-a-judge** (GPT-4o évalue la sortie du RAG) :

```python
# Système d'évaluation Groundness
groundness_rater_system_message = """
Vous êtes chargé d'évaluer des réponses générées par une IA à des questions posées par des utilisateurs.
Critères d'évaluation :
- Déterminer si la réponse de l'IA (###Answer) est directement justifiée par les faits mentionnés dans le contexte (###Context).
- Si la réponse contient des informations non vérifiables ou absentes du contexte, elle doit être pénalisée.
"""
```

---

## 4. Application Graphique Streamlit (`rag.py`)

Afin de proposer une interface utilisateur interactive et moderne (GUI), nous avons développé une application **Streamlit** complète (`rag.py`) permettant de :
1. Charger dynamiquement n'importe quel fichier PDF.
2. Découper le texte et générer des embeddings en arrière-plan.
3. Poser des questions via une interface de discussion de type Chatbot.
4. Gérer la résilience (gestion des erreurs si l'utilisateur pose une question avant d'avoir importé un PDF).

### Commande d'exécution :
```powershell
streamlit run rag.py
```
