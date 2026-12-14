import tensorflow as tf
import numpy as np
import os

# ================= PATH =================
DATASET_DIR = r"C:\Minor Dataset\DR1\processed_data"
MODEL_PATH  = r"C:\Minor Dataset\DenseNet121_baseline_DR.keras"

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
MC_PASSES = 20

# ================= LOAD DATA =================
test_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_ds.class_names
print("Classes:", class_names)

# Normalize
normalization = tf.keras.layers.Rescaling(1./255)
test_ds = test_ds.map(lambda x, y: (normalization(x), y))

# ================= LOAD MODEL =================
model = tf.keras.models.load_model(MODEL_PATH)

# ================= MC DROPOUT FUNCTION =================
def mc_dropout_predict(model, images, mc_passes=20):

    predictions = []

    for _ in range(mc_passes):
        preds = model(images, training=True)  # 🔥 enables dropout
        predictions.append(preds)

    predictions = tf.stack(predictions)

    # Mean prediction
    mean = tf.reduce_mean(predictions, axis=0)

    # Uncertainty (variance)
    variance = tf.math.reduce_variance(predictions, axis=0)

    return mean, variance

# ================= INFERENCE =================
all_preds = []
all_uncertainty = []

for images, _ in test_ds:

    mean, var = mc_dropout_predict(model, images, MC_PASSES)

    preds = tf.argmax(mean, axis=1)
    uncertainty = tf.reduce_mean(var, axis=1)

    all_preds.extend(preds.numpy())
    all_uncertainty.extend(uncertainty.numpy())

# ================= OUTPUT =================
print("Sample Predictions:", all_preds[:10])
print("Sample Uncertainty:", all_uncertainty[:10])

print("MC Dropout (Keras) completed")