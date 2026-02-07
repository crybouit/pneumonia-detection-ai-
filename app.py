import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
from PIL import Image

# ------------------------
# Load Pretrained Model
# ------------------------
model = tf.keras.models.load_model("pneumonia_model.h5")


LAST_CONV_LAYER = "conv5_block3_out"

# ------------------------
# GradCAM Function
# ------------------------
def make_gradcam(img_array, model, layer_name):

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap,0)
    heatmap /= tf.reduce_max(heatmap)

    return heatmap.numpy()

# ------------------------
# Streamlit UI
# ------------------------
st.title("Pneumonia Triage AI + GradCAM")

triage = st.checkbox("Enable TRIAGE MODE (High Recall)")
file = st.file_uploader("Upload Chest X-ray")

if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Uploaded X-ray")

    img = img.resize((224,224))
    arr = np.array(img)/255.0
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr)[0]
    risk = float(np.max(preds))*100

    if triage:
        risk = min(100, risk * 1.25)

    st.subheader(f"Risk Score: {risk:.2f}%")

    # ------------------------
    # Generate GradCAM
    # ------------------------
    heatmap = make_gradcam(arr, model.get_layer("resnet50"), "conv5_block3_out")
    heatmap = cv2.resize(heatmap,(224,224))
    heatmap = np.uint8(255*heatmap)
    heatmap = cv2.applyColorMap(heatmap,cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(np.array(img),0.6,heatmap,0.4,0)

    st.image(overlay, caption="Grad-CAM Heatmap")
