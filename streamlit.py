import streamlit as st
from PIL import Image
import torch
import torchvision.transforms as transforms

st.markdown("""
<style>
.stButton>button {
    background-color: #1f77b4;
    color: white;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(
    page_title="Pneumonia Detection System",
    page_icon="🫁",
    layout="centered"
)

st.title("🫁 Pneumonia Detection System")
st.caption("AI-powered Chest X-ray Analyzer")

st.markdown("---")
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Upload X-Ray", "About"]
)

def preprocess_image(img):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    return transform(img).unsqueeze(0)

@st.cache_resource
def load_model():
    model = torch.load("pneumonia_model.pt", map_location="cpu")
    model.eval()
    return model

model = load_model()

if page == "Home":
    st.subheader("Welcome 👋")
    st.write("""
This system uses deep learning to detect:

• Normal  
• Bacterial Pneumonia  
• Viral Pneumonia  

Upload a chest X-ray image to begin.
""")

elif page == "Upload X-Ray":
    st.subheader("Upload Chest X-Ray")

    uploaded_file = st.file_uploader(
        "Choose an X-ray Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded X-Ray", width=300)

        if st.button("🔍 Analyze"):
            with st.spinner("Analyzing..."):
                input_tensor = preprocess_image(image)
                output = model(input_tensor)
                probs = torch.softmax(output, dim=1)
                pred = torch.argmax(probs, dim=1).item()
                confidence = probs[0][pred].item() * 100

            labels = ["Normal", "Bacterial Pneumonia", "Viral Pneumonia"]
            result = labels[pred]

            st.success(f"Prediction: {result}")
            st.info(f"Confidence: {confidence:.2f}%")

elif page == "About":
    st.subheader("About Project")
    st.write("""
Built for medical image classification using deep learning.

⚠ Not a medical diagnosis tool. For research/demo only.
""")

