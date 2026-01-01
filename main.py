"""
Point d'entrée principal du projet Fashion-MNIST CNN
"""
import sys
from src.train import train_model
from src.utils import (plot_training_history, plot_sample_predictions, 
                       plot_confusion_matrix, display_training_summary)
from src.data_loader import load_data, preprocess_data, get_class_names

def main():
    """
    Fonction principale pour entraîner et évaluer le modèle
    """
    print("\n" + "🎯 "*20)
    print("   PROJET: CLASSIFICATION FASHION-MNIST AVEC CNN")
    print("🎯 "*20 + "\n")
    
    # 1. Entraîner le modèle
    model, history = train_model(epochs=10, batch_size=128)
    
    # 2. Afficher le résumé
    display_training_summary(history)
    
    # 3. Générer les visualisations
    print("="*60)
    print("📊 GÉNÉRATION DES VISUALISATIONS")
    print("="*60 + "\n")
    
    # Charger les données de test (CORRECTION ICI)
    (x_train, y_train), (x_test, y_test) = load_data()
    x_train, x_test = preprocess_data(x_train, x_test)  # ✅ Passer x_train et x_test
    class_names = get_class_names()
    
    # Graphiques d'entraînement
    plot_training_history(history)
    
    # Exemples de prédictions
    plot_sample_predictions(model, x_test, y_test, class_names, num_samples=10)
    
    # Matrice de confusion
    plot_confusion_matrix(model, x_test, y_test, class_names)
    
    print("\n" + "="*60)
    print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
    print("="*60)
    print("\n📁 Fichiers générés:")
    print("   • models/fashion_mnist_cnn.h5")
    print("   • results/training_history.png")
    print("   • results/sample_predictions.png")
    print("   • results/confusion_matrix.png")
    print("\n🎉 Vous pouvez maintenant utiliser votre modèle!\n")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Entraînement interrompu par l'utilisateur")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n❌ ERREUR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)