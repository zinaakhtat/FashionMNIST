"""
Définition de l'architecture du modèle CNN
"""
from tensorflow import keras
from tensorflow.keras import layers

def create_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    """
    Crée l'architecture du CNN pour Fashion-MNIST
    
    Args:
        input_shape: Forme de l'image d'entrée (hauteur, largeur, canaux)
        num_classes: Nombre de classes de sortie
        
    Returns:
        Modèle CNN non compilé
    """
    print("🏗️ Construction du modèle CNN...")
    
    model = keras.Sequential([
        # Bloc de convolution 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv1'),
        layers.MaxPooling2D((2, 2), name='pool1'),
        
        # Bloc de convolution 2
        layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
        layers.MaxPooling2D((2, 2), name='pool2'),
        
        # Bloc de convolution 3
        layers.Conv2D(64, (3, 3), activation='relu', name='conv3'),
        
        # Couches denses
        layers.Flatten(name='flatten'),
        layers.Dense(64, activation='relu', name='dense1'),
        layers.Dropout(0.5, name='dropout'),
        layers.Dense(num_classes, activation='softmax', name='output')
    ], name='FashionMNIST_CNN')
    
    print("✓ Modèle créé avec succès")
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile le modèle avec l'optimiseur et la fonction de perte
    
    Args:
        model: Modèle Keras à compiler
        learning_rate: Taux d'apprentissage
        
    Returns:
        Modèle compilé
    """
    print("⚙️ Compilation du modèle...")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✓ Modèle compilé")
    return model


def get_model_summary(model):
    """
    Affiche le résumé du modèle
    
    Args:
        model: Modèle Keras
    """
    print("\n" + "="*50)
    print("ARCHITECTURE DU MODÈLE")
    print("="*50)
    model.summary()
    print("="*50 + "\n")