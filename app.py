import streamlit as st
import numpy as np
import tensorflow as tf
import os
from streamlit_lottie import st_lottie
import requests
import time
import base64
from io import BytesIO
from PIL import Image

# Set page config
st.set_page_config(
    page_title="Professional Pet Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Lottie animations
def load_lottieurl(url):
    r = requests.get(url)
    return r.json() if r.status_code == 200 else None

lottie_upload = load_lottieurl("https://assets6.lottiefiles.com/packages/lf20_sk5h1kfn.json")
lottie_prediction = load_lottieurl("https://assets6.lottiefiles.com/packages/lf20_2cwDXD.json")
background_animation = load_lottieurl("https://assets9.lottiefiles.com/packages/lf20_ggng0p5q.json")

# Custom CSS with professional styling
st.markdown(f"""
    <style>
    /* Main styles */
    .stApp {{
        background-color: #0f0f1a;
        color: white;
    }}
    
    /* Background animation */
    .background-animation {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        z-index: -1;
        opacity: 0.3;
    }}
    
    /* Header */
    .header {{
        background: rgba(15, 15, 26, 0.7);
        padding: 2rem;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 0 30px rgba(102, 126, 234, 0.3);
        backdrop-filter: blur(10px);
    }}
    
    /* Footer */
    .footer {{
        background: rgba(15, 15, 26, 0.85); /* Slightly darker for better contrast */
    padding: 2rem 1rem; /* More balanced padding */
    margin-top: 3rem; /* More breathing space from content above */
    color: #f5f5f5; /* Softer white for less eye strain */
    text-align: center;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px) saturate(150%);
    font-size: 0.95rem; /* Slightly refined size */
    letter-spacing: 0.5px; /* Improves readability */
    line-height: 1.6;
    }}
    
    /* Cards */
    .card {{
        background: rgba(25, 25, 40, 0.7);
        border-radius: 15px;
        padding: 2rem;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }}
    
    /* File uploader customization */
    .stFileUploader > div > div {{
        color: white !important;
        border: 2px dashed rgba(255, 255, 255, 0.3) !important;
        border-radius: 15px !important;
        padding: 2rem !important;
        background: rgba(255, 255, 255, 0.05) !important;
        transition: all 0.3s ease !important;
    }}
    
    .stFileUploader > div > div:hover {{
        border-color: #667eea !important;
        background: rgba(102, 126, 234, 0.1) !important;
    }}
    
    /* Prediction results */
    .prediction-result {{
        font-size: 1.8rem;
        font-weight: 700;
        text-align: center;
        margin: 1.5rem 0;
        padding: 1.5rem;
        border-radius: 10px;
        animation: fadeIn 0.5s ease-out;
    }}
    
    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(20px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    
    .dog {{
        background: linear-gradient(135deg, #ff4d4d, #f9cb28);
        box-shadow: 0 5px 20px rgba(255, 77, 77, 0.4);
    }}
    
    .cat {{
        background: linear-gradient(135deg, #4d79ff, #28c3f9);
        box-shadow: 0 5px 20px rgba(77, 121, 255, 0.4);
    }}
    </style>
    """, unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the pre-trained model"""
    if not os.path.exists('cats_dogs_classifier.keras'):
        st.error("Model file not found. Please train the model first.")
        st.stop()
    return tf.keras.models.load_model('cats_dogs_classifier.keras')

def preprocess_image(image_bytes, img_size=(160, 160)):
    """Preprocess uploaded image bytes"""
    image = Image.open(BytesIO(image_bytes))
    image = image.resize(img_size)
    image = np.array(image)
    if image.shape[-1] == 4:  # RGBA to RGB
        image = image[..., :3]
    image = image / 255.0
    return np.expand_dims(image, axis=0)

def image_to_base64(image):
    """Convert PIL image to base64"""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

def main():
    # Background animation
    st.markdown('<div class="background-animation"></div>', unsafe_allow_html=True)
    if background_animation:
        st_lottie(background_animation, speed=0.5, loop=True, quality="high", 
                 height="100%", width="100%", key="background")

    # Header
    st.markdown("""
    <div class="header">
        <h1>🐱 Professional Pet Classifier 🐶</h1>
        <p style="opacity:0.8;">Upload an image to classify cats and dogs</p>
    </div>
    """, unsafe_allow_html=True)

    # Main content
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("""
        <div class="card">
            <h3 style="margin-top:0;color:#a78bfa;">Upload Image</h3>
        """, unsafe_allow_html=True)
        
        if lottie_upload:
            st_lottie(lottie_upload, height=200, key="upload")
        
        # File uploader that returns bytes
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=False,
            label_visibility="collapsed"
        )
        
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
            <h3 style="margin-top:0;color:#a78bfa;">Prediction Result</h3>
        """, unsafe_allow_html=True)
        
        if lottie_prediction:
            st_lottie(lottie_prediction, height=200, key="prediction")
        
        if uploaded_file is not None:
            # Read file bytes
            file_bytes = uploaded_file.getvalue()
            
            # Create progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for percent_complete in range(100):
                time.sleep(0.01)
                progress_bar.progress(percent_complete + 1)
                status_text.text(f"Analyzing... {percent_complete + 1}%")
            
            # Preprocess and predict
            processed_image = preprocess_image(file_bytes)
            model = load_model()
            prediction = model.predict(processed_image)
            confidence = float(prediction[0][0])
            
            # Clear progress
            progress_bar.empty()
            status_text.empty()
            
            # Display prediction
            if confidence > 0.5:
                st.markdown(
                    f'<div class="prediction-result dog">🐶 Dog (Confidence: {confidence*100:.1f}%)</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="prediction-result cat">🐱 Cat (Confidence: {(1-confidence)*100:.1f}%)</div>',
                    unsafe_allow_html=True
                )
            
            # Display image with border
            image = Image.open(BytesIO(file_bytes))
            img_base64 = image_to_base64(image)
            st.markdown(
                f'<div style="text-align:center; padding:10px; background:linear-gradient(135deg, #667eea, #a78bfa); border-radius:15px;">'
                f'<img src="data:image/png;base64,{img_base64}" style="max-width:100%; border-radius:10px;"/>'
                '</div>',
                unsafe_allow_html=True
            )
        else:
            st.info("Please upload an image to get a prediction", icon="ℹ️")
        
        st.markdown("</div>", unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div class="footer">
        <p style="margin:0;padding:0;">© 2023 AhmedAI | Professional AI Classifier</p>
        <p style="margin:0;padding:0;font-size:0.8rem;opacity:0.7;">Powered by TensorFlow and Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()