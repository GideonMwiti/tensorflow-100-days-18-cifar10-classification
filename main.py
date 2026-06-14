import os
# Suppress TensorFlow logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

def main():
    print("====================================================")
    print("Project 18: CIFAR-10 Image Classification")
    print("Goal: Train a VGG-like CNN model on CIFAR-10 dataset")
    print("====================================================\n")

    # 1. Load CIFAR-10 Dataset
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    
    # Flatten the labels for easier indexing
    y_train = y_train.flatten()
    y_test = y_test.flatten()

    # Scale pixel values to [0.0, 1.0]
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    print(f"Train samples: {x_train.shape[0]} | Test samples: {x_test.shape[0]}")
    print(f"Image shape: {x_train.shape[1:]}")
    
    cifar10_labels = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]

    # 2. Build tf.data Pipelines
    batch_size = 128
    print(f"Setting up tf.data dataset pipelines with batch size: {batch_size}...")

    # Training Pipeline: shuffle, batch, prefetch
    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_ds = train_ds.shuffle(buffer_size=10000)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    # Validation Pipeline: batch, prefetch
    val_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
    val_ds = val_ds.batch(batch_size)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    # 3. Build VGG-like CNN Model
    print("\nBuilding VGG-like CNN Model...")
    
    # Using Input layer and Keras Sequential
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(32, 32, 3)),
        
        # Block 1
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Block 2
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Dropout(0.25),
        
        # Classifier
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(10, activation='softmax')
    ])

    model.summary()

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Custom progress logger callback
    class ProgressCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            print(f"Epoch {epoch+1:2d}/10 - "
                  f"loss: {logs['loss']:.4f} - acc: {logs['accuracy']:.4f} | "
                  f"val_loss: {logs['val_loss']:.4f} - val_acc: {logs['val_accuracy']:.4f}")

    # 4. Train Model
    epochs = 10
    print("\nTraining VGG-like CNN model on CIFAR-10...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=0,
        callbacks=[ProgressCallback()]
    )
    print("Training finished.\n")

    # 5. Evaluate Model
    print("Evaluating model on test dataset...")
    test_loss, test_acc = model.evaluate(val_ds, verbose=0)
    print(f"Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}\n")

    # 6. Generate Predictions Showcase
    print("Generating predictions for visualization showcase...")
    # Get 12 random samples from test set
    np.random.seed(42)
    indices = np.random.choice(len(x_test), 12, replace=False)
    showcase_images = x_test[indices]
    showcase_true_labels = y_test[indices]
    
    # Predict probabilities
    showcase_preds = model.predict(showcase_images, verbose=0)
    showcase_pred_labels = np.argmax(showcase_preds, axis=1)
    showcase_confidences = np.max(showcase_preds, axis=1)

    # 7. Plotting Results
    # Layout: Left side showing 12 test predictions, Right side showing loss and accuracy curves
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.8])

    # Subplot for predictions showcase (spanning all rows of first two columns)
    ax_showcase = fig.add_subplot(gs[:, :2])
    ax_showcase.axis('off')
    ax_showcase.set_title("Showcase: Model Predictions on Test Set", fontsize=14, fontweight='bold', pad=15)

    # Plot 12 images in a 3x4 grid
    for row in range(3):
        for col in range(4):
            idx = row * 4 + col
            # Compute inset position
            x_pos = col * 0.25 + 0.01
            y_pos = (2 - row) * 0.33 + 0.01
            ax_sub = ax_showcase.inset_axes([x_pos, y_pos, 0.23, 0.30])
            
            # Display image
            ax_sub.imshow(showcase_images[idx])
            ax_sub.axis('off')
            
            true_lbl = cifar10_labels[showcase_true_labels[idx]]
            pred_lbl = cifar10_labels[showcase_pred_labels[idx]]
            conf = showcase_confidences[idx] * 100
            
            correct = (showcase_true_labels[idx] == showcase_pred_labels[idx])
            border_color = '#1e8e3e' if correct else '#d93025'  # Green or Red
            
            # Add colored border box
            rect = plt.Rectangle((0, 0), 1, 1, fill=False, color=border_color, linewidth=3, transform=ax_sub.transAxes)
            ax_sub.add_patch(rect)
            
            # Add text labels inside the axes or underneath
            text_str = f"Pred: {pred_lbl} ({conf:.1f}%)\nTrue: {true_lbl}"
            ax_sub.text(0.05, 0.05, text_str, color='white', fontsize=8, fontweight='bold',
                        bbox=dict(facecolor=border_color, alpha=0.85, pad=3, edgecolor='none'),
                        transform=ax_sub.transAxes, verticalalignment='bottom')

    # Top Right: Loss Curves
    ax_loss = fig.add_subplot(gs[0, 2])
    epochs_range = range(1, epochs + 1)
    ax_loss.plot(epochs_range, history.history['loss'], 'o-', label='Train Loss', color='#1a73e8')
    ax_loss.plot(epochs_range, history.history['val_loss'], 's-', label='Val Loss', color='#d93025')
    ax_loss.set_title('Loss Curves', fontsize=12, fontweight='bold')
    ax_loss.set_xlabel('Epoch', fontsize=10)
    ax_loss.set_ylabel('Loss', fontsize=10)
    ax_loss.grid(True, linestyle='--', alpha=0.5)
    ax_loss.legend()

    # Bottom Right: Accuracy Curves
    ax_acc = fig.add_subplot(gs[1, 2])
    ax_acc.plot(epochs_range, history.history['accuracy'], 'o-', label='Train Accuracy', color='#1e8e3e')
    ax_acc.plot(epochs_range, history.history['val_accuracy'], 's-', label='Val Accuracy', color='#e37400')
    ax_acc.set_title(f'Accuracy Curves (Test Acc: {test_acc*100:.1f}%)', fontsize=12, fontweight='bold')
    ax_acc.set_xlabel('Epoch', fontsize=10)
    ax_acc.set_ylabel('Accuracy', fontsize=10)
    ax_acc.grid(True, linestyle='--', alpha=0.5)
    ax_acc.legend()

    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    plot_path = os.path.join(script_dir, 'cifar10_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Visualization saved to: {plot_path}")
    print("====================================================")

if __name__ == "__main__":
    main()
