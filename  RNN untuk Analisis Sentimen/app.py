import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

# 1. Load Model yang sudah diunduh
@st.cache_resource
def load_my_model():
    # Ganti dengan nama file h5 Anda
    return tf.keras.models.load_model('sentiment_rnn_model.h5') 

model = load_my_model()

# 2. Siapkan Word Index IMDb untuk Preprocessing
word_index = tf.keras.datasets.imdb.get_word_index()
# Sesuaikan index seperti di notebook
word_to_index = {k: (v + 3) for k, v in word_index.items()}
word_to_index["<PAD>"] = 0
word_to_index["<START>"] = 1
word_to_index["<UNK>"] = 2
word_to_index["<UNUSED>"] = 3

# Fungsi untuk mengubah teks input user menjadi token angka
def preprocess_text(text, max_len=200): # sesuaikan max_len dengan model Anda
    words = text.lower().split()
    tokens = [word_to_index.get(word, 2) for word in words] # 2 untuk <UNK>
    return pad_sequences([tokens], maxlen=max_len)

# 3. UI Streamlit
st.title("Aplikasi Analisis Sentimen Teks (RNN)")
user_input = st.text_area("Masukkan teks review film (Bahasa Inggris):")

if st.button("Analisis Sentimen"):
    if user_input.strip() != "":
        # Preprocessing teks
        processed_input = preprocess_text(user_input)
        
        # Prediksi menggunakan model
        prediction = model.predict(processed_input)[0][0]
        
        # Tampilkan Hasil
        if prediction >= 0.5:
            st.success(f"Sentimen POSITIF (Skor: {prediction:.2f})")
        else:
            st.error(f"Sentimen NEGATIF (Skor: {prediction:.2f})")
    else:
        st.warning("Silakan masukkan teks terlebih dahulu.")
        