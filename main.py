import numpy as np
from scipy.io import wavfile
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense

# Generate synthetic bird song and noise data
def generate_synthetic_data(num_samples=100, sample_rate=22050):
    bird_songs = []
    noise = []
    for i in range(num_samples):
        # Simulate bird song with a sine wave
        frequency = np.random.randint(1000, 5000)  # Frequency in Hz
        time = np.linspace(0, 1, sample_rate)  # 1 second of audio
        bird_song = np.sin(2 * np.pi * frequency * time)
        bird_songs.append(bird_song)

        # Simulate noise with random noise
        noise_sample = np.random.randn(sample_rate)
        noise.append(noise_sample)

    return np.array(bird_songs), np.array(noise)

# Generate data
bird_songs, noise = generate_synthetic_data()

# Create labels (0 for noise, 1 for bird song)
labels = np.concatenate((np.zeros(len(noise)), np.ones(len(bird_songs))))

# Combine data and labels
X = np.concatenate((noise, bird_songs))
y = labels

# Feature extraction (using MFCCs - Mel-Frequency Cepstral Coefficients)
mfccs = []
for audio in X:
    mfcc = librosa.feature.mfcc(y=audio, sr=22050, n_mfcc=20)
    mfccs.append(np.mean(mfcc, axis=1)) # Average across time frames

X = np.array(mfccs)

# Scale features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape data for 1D CNN
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Build a simple 1D CNN model
model = Sequential()
model.add(Conv1D(32, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)))
model.add(MaxPooling1D(pool_size=2))
model.add(Flatten())
model.add(Dense(1, activation='sigmoid'))

# Compile the model
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model (adjust epochs and batch size as needed)
model.fit(X_train, y_train, epochs=10, batch_size=32)

# Evaluate the model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy:.4f}")