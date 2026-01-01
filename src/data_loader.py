"""
Chargement et prétraitement des données Fashion-MNIST
"""
from tensorflow import keras
import numpy as np

def load_data():
    """
    Charge le dataset Fashion-MNIST
    
    Returns:
        (x_train, y_train), (x_test, y_test)
    """
    print("📥 Chargement du dataset Fashion-MNIST...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    
    print(f"✓ Données d'entraînement: {x_train.shape}")
    print(f"✓ Données de test: {x_test.shape}")
    
    return (x_train, y_train), (x_test, y_test)


def preprocess_data(x_train, x_test):
    """
    Prétraite les données (normalisation et reshape)
    
    Args:
        x_train: Images d'entraînement
        x_test: Images de test
        
    Returns:
        x_train, x_test prétraités
    """
    print("🔧 Prétraitement des données...")
    
    # Normalisation (0-255 -> 0-1)
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Reshape pour ajouter la dimension du canal
    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)
    
    print("✓ Prétraitement terminé")
    
    return x_train, x_test


def get_class_names():
    """
    Retourne les noms des classes
    
    Returns:
        Liste des noms de classes
    """
    return ['T-shirt/top', 'Pantalon', 'Pull', 'Robe', 'Manteau',
            'Sandale', 'Chemise', 'Basket', 'Sac', 'Bottine']