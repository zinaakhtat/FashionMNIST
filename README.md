# Fashion-MNIST CNN Classifier

Projet de classification de vêtements utilisant un réseau de neurones convolutif (CNN).

## 📋 Description

Ce projet utilise le dataset Fashion-MNIST pour classifier 10 types de vêtements:
- T-shirt/top
- Pantalon
- Pull
- Robe
- Manteau
- Sandale
- Chemise
- Basket
- Sac
- Bottine

## 🚀 Installation

1. Cloner le projet:
```bash
git clone <votre-repo>
cd fashion-mnist-cnn
```

2. Installer les dépendances:
```bash
pip install -r requirements.txt
```

## 💻 Utilisation

### Entraîner le modèle
```bash
python main.py
```

Le script va:
- Télécharger automatiquement les données
- Entraîner le modèle CNN
- Sauvegarder le modèle dans `models/`
- Générer les visualisations dans `results/`

## 📊 Résultats

Précision attendue: **~90-92%**

## 📁 Structure du Projet