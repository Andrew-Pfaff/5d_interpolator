#!/usr/bin/env python3
"""
Integration test pipeline - tests the full workflow end-to-end.
This script tests: data upload → model training → predictions
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../backend'))

from fivedreg import data
from fivedreg.neural_net import NeuralNetwork, set_seed
import numpy as np

def test_pipeline():
    """Run complete pipeline test."""
    print("=" * 60)
    print("INTEGRATION TEST: Full Pipeline")
    print("=" * 60)
    
    # Step 1: Generate synthetic data
    print("\n[1/4] Generating synthetic dataset...")
    pkl_bytes = data.create_synthetic_pkl_data(num=500, input_dim=5, output_dim=1, seed=42)
    X, y = data.data_processing(pkl_bytes)
    print(f"✓ Data loaded: {X.shape[0]} samples, {X.shape[1]} features")
    
    # Step 2: Split data
    print("\n[2/4] Splitting data...")
    split_data = data.data_split(X, y, validation_size=0.2, test_size=0.2)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data
    print(f"✓ Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    
    # Step 3: Train model
    print("\n[3/4] Training model...")
    set_seed(42)
    model = NeuralNetwork(
        split_data,
        layers=[32, 16],
        input_dim=5,
        output_dim=1,
        lr_init=0.01
    )
    model.train_model(max_epochs=50, batch_size=32, max_time=30)
    print(f"✓ Training complete: {model.epochs_trained} epochs, best val loss: {model.best_val_loss:.4f}")
    
    # Step 4: Make predictions
    print("\n[4/4] Testing predictions...")
    
    # Test on test set
    predictions, test_loss = model.model_predict()
    print(f"✓ Test set predictions: MSE = {test_loss.item():.4f}")
    
    # Test on new data
    new_vector = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    pred = model.predict_Vector(new_vector)
    print(f"✓ Single vector prediction: {pred[0][0]:.4f}")
    
    print("\n" + "=" * 60)
    print("✓ PIPELINE TEST PASSED")
    print("=" * 60)
    return 0

if __name__ == "__main__":
    try:
        sys.exit(test_pipeline())
    except Exception as e:
        print(f"\n✗ PIPELINE TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
