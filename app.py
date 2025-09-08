import streamlit as st
import google.generativeai as genai
from PIL import Image
import os

# --- 1. Configure API Key ---
# Use the API key provided by the user
api_key = "AIzaSyCRr06Pu--fw-QeSkIhrVEYJuQCRoxbFXs"
genai.configure(api_key=api_key)

# --- 2. Initialize the Gemini Model ---
model = genai.GenerativeModel('gemini-1.5-flash')

# --- 3. Streamlit UI ---
st.title("Traffic Sign Recognition for Autonomous Vehicles")

st.write("Upload a traffic sign image to recognize it.")

# File uploader for the image
uploaded_file = st.file_uploader("Choose a traffic sign image...", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Traffic Sign', use_column_width=True)
    st.write("")

    # Button to trigger the recognition
    if st.button("Recognize Sign"):
        # --- 4. Create a Prompt for Gemini ---
        prompt = "Analyze this image of a traffic sign and identify what it is. For example, 'Stop Sign', 'Yield Sign', 'Speed Limit 55', etc."

        # --- 5. Get Prediction from Gemini ---
        with st.spinner("Recognizing sign..."):
            try:
                response = model.generate_content([prompt, image], stream=True)
                response.resolve()
                
                st.subheader("Traffic Sign Recognition Result")
                st.write(response.text)
            except Exception as e:
                st.error(f"An error occurred while communicating with the Gemini API: {e}")
