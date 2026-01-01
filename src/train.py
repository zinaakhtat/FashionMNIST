"""
Entraînement du modèle CNN
"""
import os
from tensorflow import keras
from src.data_loader import load_data, preprocess_data
from src.model import create_cnn_model, compile_model, get_model_summary

def train_model(epochs=10, batch_size=128, validation_split=0.2):
    """
    Entraîne le modèle CNN sur Fashion-MNIST
    
    Args:
        epochs: Nombre d'époques d'entraînement
        batch_size: Taille du batch
        validation_split: Proportion de données pour validation
        
    Returns:
        model: Modèle entraîné
        history: Historique d'entraînement
    """
    print("\n" + "="*60)
    print("🚀 DÉMARRAGE DE L'ENTRAÎNEMENT")
    print("="*60 + "\n")
    
    # 1. Charger les données
    (x_train, y_train), (x_test, y_test) = load_data()
    x_train, x_test = preprocess_data(x_train, x_test)
    
    # 2. Créer et compiler le modèle
    model = create_cnn_model()
    model = compile_model(model)
    get_model_summary(model)
    
    # 3. Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=3,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            verbose=1
        )
    ]
    
    # 4. Entraînement
    print(f"📚 Entraînement sur {len(x_train)} images pendant {epochs} époques...")
    print(f"   Batch size: {batch_size}")
    print(f"   Validation split: {validation_split*100}%\n")
    
    history = model.fit(
        x_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1
    )
    
    # 5. Évaluation finale
    print("\n" + "="*60)
    print("📊 ÉVALUATION FINALE")
    print("="*60)
    
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n✓ Perte sur test: {test_loss:.4f}")
    print(f"✓ Précision sur test: {test_acc*100:.2f}%\n")
    
    # 6. Sauvegarder le modèle
    os.makedirs('models', exist_ok=True)
    model_path = 'models/fashion_mnist_cnn.h5'
    model.save(model_path)
    print(f"💾 Modèle sauvegardé: {model_path}\n")
    
    return model, history