"""
Fonctions utilitaires pour visualisation et analyse
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import os

def plot_training_history(history, save_path='results/training_history.png'):
    """
    Visualise l'historique d'entraînement
    
    Args:
        history: Historique retourné par model.fit()
        save_path: Chemin pour sauvegarder le graphique
    """
    os.makedirs('results', exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Graphique de la précision
    ax1.plot(history.history['accuracy'], marker='o', label='Entraînement', linewidth=2)
    ax1.plot(history.history['val_accuracy'], marker='s', label='Validation', linewidth=2)
    ax1.set_xlabel('Époque', fontsize=12)
    ax1.set_ylabel('Précision', fontsize=12)
    ax1.set_title('Évolution de la Précision', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Graphique de la perte
    ax2.plot(history.history['loss'], marker='o', label='Entraînement', linewidth=2)
    ax2.plot(history.history['val_loss'], marker='s', label='Validation', linewidth=2)
    ax2.set_xlabel('Époque', fontsize=12)
    ax2.set_ylabel('Perte', fontsize=12)
    ax2.set_title('Évolution de la Perte', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📈 Graphiques sauvegardés: {save_path}")
    plt.close()


def plot_sample_predictions(model, x_test, y_test, class_names, num_samples=10):
    """
    Affiche des exemples de prédictions
    
    Args:
        model: Modèle entraîné
        x_test: Images de test
        y_test: Labels de test
        class_names: Noms des classes
        num_samples: Nombre d'échantillons à afficher
    """
    os.makedirs('results', exist_ok=True)
    
    # Prédictions
    predictions = model.predict(x_test[:num_samples], verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    
    # Visualisation
    plt.figure(figsize=(16, 6))
    for i in range(num_samples):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
        
        predicted = class_names[predicted_labels[i]]
        true = class_names[y_test[i]]
        confidence = predictions[i][predicted_labels[i]] * 100
        
        color = 'green' if predicted_labels[i] == y_test[i] else 'red'
        plt.title(f'Prédit: {predicted}\nVrai: {true}\n({confidence:.1f}%)',
                 color=color, fontsize=9, fontweight='bold')
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('results/sample_predictions.png', dpi=300, bbox_inches='tight')
    print(f"🖼️ Prédictions échantillons sauvegardées: results/sample_predictions.png")
    plt.close()


def plot_confusion_matrix(model, x_test, y_test, class_names):
    """
    Affiche la matrice de confusion
    
    Args:
        model: Modèle entraîné
        x_test: Images de test
        y_test: Labels de test
        class_names: Noms des classes
    """
    os.makedirs('results', exist_ok=True)
    
    # Prédictions
    predictions = model.predict(x_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    
    # Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Nombre de prédictions'})
    plt.ylabel('Vraie Classe', fontsize=12, fontweight='bold')
    plt.xlabel('Classe Prédite', fontsize=12, fontweight='bold')
    plt.title('Matrice de Confusion', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"📊 Matrice de confusion sauvegardée: results/confusion_matrix.png")
    plt.close()
    
    # Rapport de classification
    print("\n" + "="*60)
    print("RAPPORT DE CLASSIFICATION DÉTAILLÉ")
    print("="*60)
    print(classification_report(y_test, y_pred, target_names=class_names))


def display_training_summary(history):
    """
    Affiche un résumé de l'entraînement
    
    Args:
        history: Historique d'entraînement
    """
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print("\n" + "="*60)
    print("📋 RÉSUMÉ DE L'ENTRAÎNEMENT")
    print("="*60)
    print(f"Précision finale (entraînement): {final_train_acc*100:.2f}%")
    print(f"Précision finale (validation):   {final_val_acc*100:.2f}%")
    print(f"Perte finale (entraînement):     {final_train_loss:.4f}")
    print(f"Perte finale (validation):       {final_val_loss:.4f}")
    print(f"Nombre d'époques:                {len(history.history['loss'])}")
    print("="*60 + "\n")