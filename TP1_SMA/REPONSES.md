# 📝 Rapport de TP1 : Tokenisation & Premier Contact avec les LLMs

**Étudiant :** Outman Skikin
**Date :** Mai 2026
**Matière :** Systèmes Multi-Agents / Intelligence Artificielle (SMA)

---

## 📓 Phase 1 : Mise en Place de l'Environnement

L'environnement a été configuré selon les étapes suivantes :

1. Création d'un dossier de projet `SMA_TokPr` dans VS Code
2. Installation de **UV** (gestionnaire de packages moderne pour Python)
3. Initialisation du projet avec `uv init` (génération du `pyproject.toml`)
4. Création de l'environnement virtuel avec `uv venv`
5. Activation du venv sous Windows PowerShell :
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
   .\.venv\Scripts\activate
   ```
6. Création du notebook `prompttoken.ipynb` et sélection du kernel Python

**Test basique validé :**
```
Bonjour  ← sortie de print("Bonjour")
```

---

## 🔢 Phase 2 : Tokenisation avec Tiktoken

### Installation
```bash
uv add tiktoken
```

### Expérience : Tokenisation d'un Prompt

**Prompt de test :**
```
"Vous êtes un expert en marketing digital. C'est quoi un digital marketer ?"
```

**Tokenizer utilisé :** `o200k_base` (tokenizer de GPT-4o, le plus récent d'OpenAI)

**Résultats obtenus :**

| Métrique | Valeur |
|---|---|
| Longueur du prompt | 74 caractères |
| **Nombre de tokens** | **16 tokens** |
| Ratio tokens/caractères | 0.216 |

**Décodage token par token :**

| ID Token | Texte Décodé |
|---|---|
| `29038` | `Vous` |
| `34077` | ` êtes` |
| `537` | ` un` |
| `8333` | ` expert` |
| `469` | ` en` |
| `6686` | ` marketing` |
| `7058` | ` digital` |
| `13` | `.` |
| `363` | ` C` |
| `6616` | `'est` |
| `33399` | ` quoi` |
| `537` | ` un` |
| `7058` | ` digital` |
| `95641` | ` marketer` |
| `1423` | ` ?` |
| `220` | ` ` (espace final) |

### Observations sur la Tokenisation

- Le tokenizer `o200k_base` de GPT-4o gère **très bien le français** : les accents (ê, è) et l'apostrophe sont tokenisés en un seul token chacun.
- Le ratio de **0.216** (1 token ≈ 4.6 caractères) est proche de la moyenne anglaise (1 token ≈ 4 caractères), ce qui montre l'amélioration par rapport aux anciens tokenizers.
- Le tokenizer `o200k_base` est plus efficace que `cl100k_base` (GPT-3.5) pour les langues non-anglaises, ce qui **réduit les coûts d'API** et **maximise la fenêtre de contexte**.

---

## 🤖 Phase 3 : Appel au LLM via LangChain

### Installation des dépendances
```bash
uv add langchain langchain-google-genai
```

### Configuration sécurisée de la clé API

```python
import os
import getpass

os.environ["GOOGLE_API_KEY"] = getpass.getpass("Collez votre clé API Gemini : ")
```

> ✅ La clé est saisie masquée et stockée uniquement dans les variables d'environnement de la session — elle n'est jamais écrite dans le code source.

### Test d'appel au LLM

**Prompt envoyé :**
- Rôle système : *"Vous êtes un expert en marketing digital"*
- Message utilisateur : *"C'est quoi un digital marketer ?"*

**Modèle utilisé :** `gemini-2.0-flash` via `ChatGoogleGenerativeAI`

**Structure du code :**
```python
from langchain_google_genai import ChatGoogleGenerativeAI

llm_gemini = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

messages = [
    {"role": "system", "content": "Vous êtes un expert en marketing digital"},
    {"role": "user", "content": "C'est quoi un digital marketer ?"}
]

resp = llm_gemini.invoke(messages)
print(resp.content)
```

**Réponse obtenue :** Le modèle a fourni une définition claire et structurée du métier de Digital Marketer, couvrant les missions clés (SEO/SEM, content marketing, réseaux sociaux, analytics).

---

## 🎓 Conclusions

### Concepts Maîtrisés

1. **Tokenisation** : Les LLMs ne lisent pas du texte caractère par caractère, mais en tokens (unités sémantiques variables). La connaissance du tokenizer est essentielle pour optimiser les coûts d'API.

2. **Ingénierie de Prompt** : La structuration en rôle système + message utilisateur permet de contextualiser les réponses du modèle et d'en améliorer la qualité.

3. **LangChain comme couche d'abstraction** : LangChain permet d'utiliser différents LLMs (OpenAI, Gemini, Ollama) avec la même interface, ce qui facilite la portabilité du code.

4. **Sécurité des clés API** : L'utilisation de `getpass` ou de variables d'environnement est indispensable pour ne jamais exposer de clés sensibles dans le code source ou sur GitHub.
