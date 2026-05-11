import streamlit as st
import pandas as pd
import numpy as np
import cv2
from PIL import Image, ImageEnhance, ImageDraw
import plotly.express as px
import plotly.graph_objects as go
import io
import os

# --- Page Config ---
st.set_page_config(
    page_title="ImageViz | Advanced Image Processing",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
    <style>
    .main {
        background-color: #0d1117;
        color: #e6edf3;
    }
    .stMetric {
        background-color: #161b22;
        border: 1px solid #30363d;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
    }
    .stMetric:hover {
        border-color: #58a6ff;
        transform: translateY(-2px);
        transition: 0.3s;
    }
    div[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    h1, h2, h3 {
        background: linear-gradient(90deg, #58a6ff, #bc8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-family: 'Inter', sans-serif;
        font-weight: 800;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #238636, #2ea043);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 12px;
        font-weight: bold;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, #2ea043, #3fb950);
        box-shadow: 0 0 15px rgba(46, 160, 67, 0.4);
    }
    .upload-box {
        border: 2px dashed #30363d;
        border-radius: 15px;
        padding: 40px;
        text-align: center;
        background: #161b22;
    }
    </style>
""", unsafe_allow_html=True)

# --- Helper Functions ---

def load_image(image_file):
    img = Image.open(image_file)
    return img

def process_image(img, grayscale=False, blur=0, contrast=1.0, brightness=1.0):
    # Convert PIL to CV2 (numpy array)
    img_array = np.array(img.convert('RGB'))
    
    if grayscale:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB) # Keep 3 channels for display consistency
    
    if blur > 0:
        # Blur must be odd
        k = blur if blur % 2 != 0 else blur + 1
        img_array = cv2.GaussianBlur(img_array, (k, k), 0)
        
    # Contrast and Brightness
    img_pil = Image.fromarray(img_array)
    if contrast != 1.0:
        enhancer = ImageEnhance.Contrast(img_pil)
        img_pil = enhancer.enhance(contrast)
    if brightness != 1.0:
        enhancer = ImageEnhance.Brightness(img_pil)
        img_pil = enhancer.enhance(brightness)
        
    return img_pil

def get_pixel_data(img, sample_size=2000):
    # Resize for performance in scatter plot
    img_small = img.resize((100, 100))
    img_array = np.array(img_small.convert('L')) # Grayscale for intensity
    
    h, w = img_array.shape
    y, x = np.mgrid[0:h, 0:w]
    
    df = pd.DataFrame({
        'X': x.flatten(),
        'Y': h - y.flatten(), # Invert Y for correct orientation
        'Intensity': img_array.flatten()
    })
    
    return df.sample(min(len(df), sample_size))

# --- Sidebar ---
st.sidebar.image("https://img.icons8.com/fluency/96/image-processing.png", width=80)
st.sidebar.title("ImageViz Controls")

uploaded_file = st.sidebar.file_uploader("Upload an Image", type=['jpg', 'jpeg', 'png'])

st.sidebar.markdown("---")
st.sidebar.subheader("Adjustments")
is_grayscale = st.sidebar.toggle("Grayscale Mode", value=True)
blur_amount = st.sidebar.slider("Gaussian Blur", 0, 15, 0)
contrast_val = st.sidebar.slider("Contrast", 0.5, 3.0, 1.0)
brightness_val = st.sidebar.slider("Brightness", 0.5, 3.0, 1.0)

st.sidebar.markdown("---")
st.sidebar.subheader("Visualization Settings")
sample_rate = st.sidebar.select_slider("Pixel Sampling Quality", options=[500, 1000, 2000, 5000], value=2000)

# --- Main App ---

def main():
    st.title("Image Processing and Visualization System")
    st.subheader("Using Grayscale and Scatter Plot Techniques")
    st.write("Extracting deep insights from visual data using advanced computational methods.")

    if uploaded_file is not None:
        original_img = load_image(uploaded_file)
    else:
        # Placeholder or Sample image
        st.info("💡 Please upload an image or use a sample.")
        # Create a visually interesting placeholder
        original_img = Image.new('RGB', (800, 400), color=(13, 17, 23))
        d = ImageDraw.Draw(original_img)
        # Draw some decorative circles
        for _ in range(20):
            x, y = np.random.randint(0, 800), np.random.randint(0, 400)
            r = np.random.randint(10, 50)
            d.ellipse([x-r, y-r, x+r, y+r], outline=(88, 166, 255), width=2)
        d.text((320, 190), "Upload an image to begin", fill=(230, 237, 243))

    # Processing
    processed_img = process_image(original_img, is_grayscale, blur_amount, contrast_val, brightness_val)

    # --- KPI Strip ---
    cols = st.columns(4)
    img_arr = np.array(processed_img.convert('L'))
    
    cols[0].metric("Resolution", f"{original_img.size[0]}x{original_img.size[1]}")
    cols[1].metric("Avg Intensity", f"{np.mean(img_arr):.1f}")
    cols[2].metric("Std Deviation", f"{np.std(img_arr):.1f}")
    # Simulate entropy calculation or use a real one if needed, but for MVP keep it simple
    entropy_val = -np.sum((counts := np.histogram(img_arr, bins=256)[0]/img_arr.size) * np.log2(counts + 1e-7))
    cols[3].metric("Image Entropy", f"{entropy_val:.2f}")

    st.markdown("---")

    # --- Image Display ---
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Original Image")
        st.image(original_img, use_container_width=True)
    with c2:
        st.subheader("Processed (Grayscale Analysis)")
        st.image(processed_img, use_container_width=True)

    st.markdown("---")

    # --- Visualization Section ---
    st.header("📊 Deep Pixel Analysis")
    
    v1, v2 = st.columns([2, 1])
    
    with v1:
        st.write("### Pixel Intensity Scatter Plot")
        pixel_df = get_pixel_data(processed_img, sample_size=sample_rate)
        
        fig = px.scatter(
            pixel_df, x="X", y="Y", color="Intensity",
            color_continuous_scale='Viridis',
            title="Spatial Distribution of Pixel Intensity",
            template="plotly_dark",
            opacity=0.7
        )
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
        st.plotly_chart(fig, use_container_width=True)

    with v2:
        st.write("### Intensity Histogram")
        counts, bins = np.histogram(img_arr, bins=64)
        fig_hist = go.Figure(data=[go.Bar(
            x=bins[:-1], y=counts,
            marker_color='#58a6ff',
            opacity=0.8
        )])
        fig_hist.update_layout(
            title="Tonal Distribution",
            template="plotly_dark",
            xaxis_title="Brightness (0-255)",
            yaxis_title="Frequency",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            height=400
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # --- Download Section ---
    st.markdown("---")
    st.subheader("📤 Export Results")
    buf = io.BytesIO()
    processed_img.save(buf, format="PNG")
    byte_im = buf.getvalue()
    st.download_button(
        label="Download Processed Image",
        data=byte_im,
        file_name="processed_image.png",
        mime="image/png"
    )

if __name__ == "__main__":
    main()
