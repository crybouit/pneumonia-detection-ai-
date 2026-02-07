import tensorflow as tf
import numpy as np
import cv2
import sys

# ================================
# USER SETTINGS
# ================================
MODEL_PATH = "pneumonia_model.h5"
IMAGE_PATH = "chest_xray.jpg"
OUTPUT_PATH = "gradcam_result.jpg"
IMG_SIZE = 224

# ================================
# LOAD MODEL
# ================================
print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
model.trainable = False

# ================================
# FIND LAST CONV LAYER (SAFE)
# ================================
print("Searching for convolution layer...")
last_conv = None
for layer in model.layers[::-1]:
    if "conv" in layer.name.lower():
        last_conv = layer.name
        break

if last_conv is None:
    print("ERROR: No convolution layer found in model.")
    sys.exit()

print("Using conv layer:", last_conv)

# ================================
# LOAD IMAGE (SAFE)
# ================================
img = cv2.imread(IMAGE_PATH)

if img is None:
    print("ERROR: Image not found ->", IMAGE_PATH)
    sys.exit()

img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
input_img = rgb.astype("float32") / 255.0
input_img = np.expand_dims(input_img, axis=0)

# ================================
# BUILD GRADCAM MODEL
# ================================
grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[model.get_layer(last_conv).output, model.output]
)

# ================================
# COMPUTE GRADCAM
# ================================
with tf.GradientTape() as tape:
    conv_out, preds = grad_model(input_img)
    class_index = tf.argmax(preds[0])
    loss = preds[:, class_index]

grads = tape.gradient(loss, conv_out)
pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

conv_out = conv_out[0]
heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)

heatmap = tf.maximum(heatmap, 0)
heatmap /= (tf.reduce_max(heatmap) + 1e-8)
heatmap = heatmap.numpy()

# ================================
# OVERLAY HEATMAP
# ================================
heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

cv2.imwrite(OUTPUT_PATH, overlay)

print("SUCCESS!")
print("Saved:", OUTPUT_PATH)
