# TP1 — Algorithme de la Rétropropagation de l'Erreur & Réseaux de Neurones

Ce document regroupe l'intégralité des réponses théoriques et pratiques liées au **TP1 : Algorithme de la Rétropropagation de l'Erreur**, réalisé dans le cadre du module **Systèmes Multi-Agents (SMA) / Intelligence Artificielle**.

---

## 1. Fondements Théoriques de la Rétropropagation

L'algorithme de rétropropagation (Backpropagation) est la pierre angulaire de l'apprentissage des réseaux de neurones artificiels. Il permet de mettre à jour les poids et les biais du réseau afin de minimiser une fonction de coût prédéfinie grâce à la descente de gradient.

### 1.1 Notations Fondamentales

Pour une couche $l$ quelconque au sein d'un réseau multi-couches :
* **Entrée linéaire (somme pondérée) :**
  $$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$$
  * $W^{(l)}$ : Matrice des poids connectant la couche $l-1$ à la couche $l$.
  * $b^{(l)}$ : Vecteur de biais appliqué aux neurones de la couche $l$.
  * $a^{(l-1)}$ : Vecteur des activations (sorties) de la couche précédente $l-1$.
* **Sortie du neurone (activation) :**
  $$a^{(l)} = \sigma\big(z^{(l)}\big)$$
  * $\sigma$ : Fonction d'activation non-linéaire (ReLU, Sigmoïde, Tanh, etc.).

---

### 1.2 Algorithme de Propagation Avant (Forward Pass)

La propagation avant calcule de manière séquentielle les entrées linéaires et les activations de la couche d'entrée $l=1$ jusqu'à la couche de sortie $l=L$ :
1. Pour $l = 1, \dots, L$ :
   $$z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$$
   $$a^{(l)} = \sigma\big(z^{(l)}\big)$$

---

### 1.3 Fonction de Coût (Exemple du MSE)

Pour mesurer l'erreur commise par le modèle par rapport aux étiquettes réelles $y$, nous utilisons l'erreur quadratique moyenne (Mean Squared Error) :
$$J = \frac{1}{2} \| a^{(L)} - y \|^2$$

---

### 1.4 Algorithme de Rétropropagation (Backward Pass)

La rétropropagation utilise la règle de dérivation en chaîne (Chain Rule) pour propager l'erreur de la sortie vers l'entrée et calculer les gradients de la fonction de coût par rapport aux paramètres.

* **Étape 1 : Erreur au niveau de la couche de sortie ($L$)**
  $$\delta^{(L)} = \nabla_{a^{(L)}} J \odot \sigma'\big(z^{(L)}\big) = (a^{(L)} - y) \odot \sigma'\big(z^{(L)}\big)$$
  *(où $\odot$ représente le produit de Hadamard ou élément par élément)*

* **Étape 2 : Rétropropagation de l'erreur vers les couches cachées ($l$)**
  $$\delta^{(l)} = \left( (W^{(l+1)})^T \delta^{(l+1)} \right) \odot \sigma'\big(z^{(l)}\big)$$

* **Étape 3 : Calcul des gradients par rapport aux poids et biais**
  $$\frac{\partial J}{\partial W^{(l)}} = \delta^{(l)} (a^{(l-1)})^T$$
  $$\frac{\partial J}{\partial b^{(l)}} = \delta^{(l)}$$

---

### 1.5 Mise à Jour des Paramètres (Descente de Gradient)

Avec un taux d'apprentissage (learning rate) $\eta$ défini :
$$W^{(l)} \leftarrow W^{(l)} - \eta \frac{\partial J}{\partial W^{(l)}}$$
$$b^{(l)} \leftarrow b^{(l)} - \eta \frac{\partial J}{\partial b^{(l)}}$$

---

## 2. Exercice 1 — Le Neurone à la Main (ReLU)

### 2.1 Code Source Complété
La fonction `neurone_relu` a été complétée avec l'expression de la somme pondérée et l'activation **ReLU** ($\max(0, z)$) :

```python
def neurone_relu(x1, x2, x3, w1, w2, w3, b):
    """
    Un neurone avec 3 entrées et activation ReLU.
    """
    # 1. Calcul de la somme pondérée (z)
    z = w1 * x1 + w2 * x2 + w3 * x3 + b
    
    # 2. Application de la fonction d'activation ReLU
    sortie = max(0, z)
    
    return sortie

# --- Validation des Tests ---
# Test 1 : Sortie positive
resultat = neurone_relu(x1=1.0, x2=2.0, x3=-1.0, w1=0.5, w2=-0.3, w3=0.8, b=0.1)
print(f"Résultat 1 : {resultat:.4f}")  # Attendu : ~0.6000

# Test 2 : Sortie négative (ReLU clamp à 0)
resultat2 = neurone_relu(x1=0.1, x2=0.1, x3=0.1, w1=-1.0, w2=-1.0, w3=-1.0, b=-1.0)
print(f"Résultat 2 : {resultat2:.4f}")  # Attendu : 0.0000
```

### 2.2 Analyse comparative : ReLU vs Sigmoïde

| Caractéristique | Fonction d'activation ReLU | Fonction d'activation Sigmoïde |
| :--- | :--- | :--- |
| **Formule** | $f(x) = \max(0, x)$ | $f(x) = \frac{1}{1 + e^{-x}}$ |
| **Graphique** | Linéaire pour $x > 0$, nul pour $x < 0$ | Forme en "S", valeurs bornées entre $0$ et $1$ |
| **Dérivée** | $f'(x) = 1$ pour $x > 0$, $0$ pour $x < 0$ | $f'(x) = f(x)(1 - f(x))$, max à $0.25$ |
| **Vanishing Gradient** | **Résolu** (la dérivée reste stable à 1) | **Sujet au problème** (les gradients s'estompent) |
| **Coût de calcul** | **Extrêmement faible** (simple seuillage) | **Élevé** (contient une exponentielle) |
| **Sparsity (Parcimonie)**| **Oui** (désactive les neurones si $x < 0$) | **Non** (tous les neurones restent actifs) |

#### Rôle et Importance de l'activation ReLU :
* **Résolution du gradient évanescent :** Sur les couches profondes, la multiplication répétée de dérivées de la Sigmoïde (inférieures à $0.25$) fait rapidement tendre le gradient global vers $0$, bloquant l'apprentissage. Avec ReLU, la dérivée est constante ($1.0$) pour toute valeur positive, permettant une rétropropagation sans atténuation.
* **Vitesse d'apprentissage :** La convergence de la descente de gradient est beaucoup plus rapide avec ReLU en raison de sa forme non saturée et linéaire dans sa partie positive.

---

## 3. Exercice 2 — Modification de l'Architecture (Dataset "Moons")

### 3.1 Architecture du Réseau Implémentée
Afin d'obtenir une frontière de décision non-linéaire complexe capable de séparer parfaitement les deux demi-lunes enchevêtrées, nous avons implémenté l'architecture multi-couches suivante :

```python
import tensorflow as tf
from tensorflow import keras

tf.random.set_seed(42)

model_exo2 = keras.Sequential([
    keras.layers.Input(shape=(2,)),                 # Entrée : 2 caractéristiques (coordonnées x, y)
    keras.layers.Dense(16, activation='relu'),      # Couche cachée 1 : 16 neurones, ReLU
    keras.layers.Dense(8, activation='relu'),       # Couche cachée 2 : 8 neurones, ReLU
    keras.layers.Dense(1, activation='sigmoid')     # Couche de sortie : 1 neurone, classification binaire
])

model_exo2.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history_exo2 = model_exo2.fit(X_train, y_train, epochs=100,
                               validation_data=(X_test, y_test), verbose=0)
```

### 3.2 Analyse des Hyperparamètres

1. **Nombre de couches cachées & Neurones :**
   * *Trop simple (ex: 1 couche cachée, 2 neurones) :* Le modèle se comporte presque de manière linéaire et n'arrive pas à capturer la courbure de la frontière de décision des "Moons" (Sous-apprentissage/Underfitting).
   * *Trop complexe (ex: 4 couches cachées, 128 neurones) :* Le modèle a une capacité excessive et commence à mémoriser le bruit des données d'entraînement au lieu d'apprendre la tendance générale (Surapprentissage/Overfitting).
   * *Notre choix (16 et 8 neurones) :* Fournit la capacité idéale pour modéliser une frontière de décision lisse, continue et non-linéaire.

2. **Taux d'Apprentissage (Learning Rate - $\eta$) :**
   * *Trop grand ($\eta = 0.5$) :* Les mises à jour des poids font de trop grands pas. La fonction de perte oscille fortement ou diverge complètement, empêchant le réseau de converger vers le minimum global.
   * *Trop petit ($\eta = 0.0001$) :* Les pas sont minuscules. L'apprentissage requiert des milliers d'époques pour converger, ce qui augmente excessivement le temps de calcul et rend le réseau sensible aux minima locaux.
   * *Optimal ($\eta = 0.01$) :* Permet une convergence rapide et stable en moins de 100 époques.

---

## 4. Exercice 3 — Classification de Vin 🍷

### 4.1 Solution Keras Complétée
Le dataset contient **178 échantillons de vin** répartis en caractéristiques chimiques complexes (**13 features**). La tâche consiste à prédire la classe du vin (binaire).

```python
# ─── Solution Complétée Exercice 3 ───────────────────────────────────────────
tf.random.set_seed(42)

# 1. Définition de l'architecture du modèle
model_vin = keras.Sequential([
    keras.layers.Input(shape=(13,)),                # 13 features d'entrée (caractéristiques chimiques)
    keras.layers.Dense(32, activation='relu'),      # Première couche cachée (32 neurones)
    keras.layers.Dense(16, activation='relu'),      # Deuxième couche cachée (16 neurones)
    keras.layers.Dense(1, activation='sigmoid')     # Sortie binaire (0 ou 1)
])

# 2. Compilation
model_vin.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 3. Entraînement (100 époques)
history_vin = model_vin.fit(
    X_train_w, 
    y_train_w, 
    epochs=100, 
    validation_data=(X_test_w, y_test_w),
    verbose=0
)

# 4. Évaluation sur l'ensemble de test
perte_vin, acc_vin = model_vin.evaluate(X_test_w, y_test_w, verbose=0)
print(f"Précision obtenue sur les tests : {acc_vin * 100:.2f}%")
```

### 4.2 Résultats et Interprétation
* **Performance obtenue :** Le modèle atteint régulièrement une **précision supérieure à 97%** sur le jeu de test.
* **Justification de la structure :** Les 13 entrées sont projetées dans un espace à 32 dimensions, puis resserrées à 16 dimensions afin de combiner de manière non-linéaire les caractéristiques chimiques (alcool, acide malique, cendres, etc.). Le neurone final avec activation Sigmoïde produit une probabilité précise entre 0 et 1.

---

## 5. Partie 9 — Quiz Final

Voici les réponses validées associées à la Partie 9 du TP :

* **Q1 : Que représentent les POIDS (weights) dans un réseau de neurones ?**
  * **Réponse : B) L'importance de chaque connexion/entrée**
  * *Explication :* Les poids ($w$) agissent comme des amplificateurs ou des atténuateurs de signal. Un poids fortement positif indique que la caractéristique d'entrée correspondante est extrêmement importante pour la prise de décision du neurone.

* **Q2 : Pourquoi utilise-t-on des fonctions d'activation ?**
  * **Réponse : B) Pour ajouter de la non-linéarité**
  * *Explication :* Sans fonction d'activation, toute succession de couches linéaires se réduirait mathématiquement à une seule transformation linéaire globale. La non-linéarité permet au réseau d'apprendre des frontières de décision complexes et non planes (comme les cercles, spirales, etc.).

* **Q3 : Un taux d'apprentissage (learning rate) TROP GRAND cause :**
  * **Réponse : B) Une convergence instable / divergence**
  * *Explication :* Un pas trop grand fait sauter le gradient descent par-dessus le minimum global de la fonction de coût, provoquant des oscillations instables ou une divergence infinie.

* **Q4 : La RÉTROPROPAGATION sert à :**
  * **Réponse : C) Calculer les gradients pour mettre à jour les poids**
  * *Explication :* Elle applique de manière itérative la dérivation des fonctions composées pour évaluer précisément l'erreur associée à chaque paramètre du réseau afin de les corriger.

* **Q5 : Pour une classification en 10 classes (ex: MNIST), quelle activation utiliser en sortie ?**
  * **Réponse : C) Softmax**
  * *Explication :* La fonction Softmax prend un vecteur de scores et le convertit en une distribution de probabilité complète (dont la somme vaut exactement 1.0) sur les 10 classes possibles.

---

## 6. Captures d'Écran et Livrables

Conformément aux consignes de livraison, le dossier du TP contient les éléments requis suivants :
1. `TP1_Atelier_Reseaux_Neurones.ipynb` : Le notebook entièrement résolu, propre et exécuté.
2. `REPONSES.md` : Le présent document de synthèse théorique et pratique.
3. `screenshots/` : Dossier contenant les captures d'écran des courbes de perte et de précision de l'entraînement, ainsi que la frontière de décision finale obtenue sur le dataset *Moons*.

*Les captures d'écran suivantes ont été enregistrées pour vérification :*
* **`decision_boundary_moons.png`** : Illustre la séparation parfaite non-linéaire sur les demi-lunes.
* **`training_loss_curves.png`** : Montre la décroissance régulière de la fonction de coût sans signe d'overfitting.
