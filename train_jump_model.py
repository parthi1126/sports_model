import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load CSV files
subjects_df = pd.read_csv('subjects.csv', sep=';')
groundtruth_df = pd.read_csv('groundtruth.csv', sep=';')

# Filter valid jumps (height_measured > 0)
valid_jumps = groundtruth_df[groundtruth_df['height_measured'] > 0]

# BlazePose joint mapping
joint_names = ['pelvis', 'hip_left', 'hip_right', 'knee_left', 'knee_right', 
               'ankle_left', 'ankle_right', 'spine_chest', 'shoulder_left', 'shoulder_right']

def load_joint_data(subject_id, jump_id):
    """Load joint CSV files for a specific subject and jump"""
    joint_data = {}
    sid = int(subject_id)
    jid = int(jump_id)
    base_path = f'depthcamera/{sid:02d}/j{jid}'
    
    for joint in joint_names:
        file_path = f'{base_path}/s{sid:02d}_j{jid}_{joint}.csv'
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, sep=';')
            joint_data[joint] = df[['x', 'y', 'z']].values
    
    return joint_data

def normalize_coordinates(joint_data):
    """Normalize joint coordinates"""
    normalized_data = {}
    
    for joint, coords in joint_data.items():
        if len(coords) > 0:
            # Center coordinates around pelvis if available
            if 'pelvis' in joint_data and len(joint_data['pelvis']) > 0:
                pelvis_center = np.mean(joint_data['pelvis'], axis=0)
                normalized_coords = coords - pelvis_center
            else:
                normalized_coords = coords - np.mean(coords, axis=0)
            
            # Scale by standard deviation
            std = np.std(normalized_coords, axis=0)
            std[std == 0] = 1  # Avoid division by zero
            normalized_data[joint] = normalized_coords / std
        else:
            normalized_data[joint] = coords
    
    return normalized_data

def create_sequence(joint_data, sequence_length=100):
    """Convert joint data to fixed-length sequence"""
    # Flatten all joint coordinates into single array per frame
    all_coords = []
    
    for joint in joint_names:
        if joint in joint_data and len(joint_data[joint]) > 0:
            all_coords.append(joint_data[joint])
    
    if not all_coords:
        return None
    
    # Find minimum length across all joints
    min_length = min(len(coords) for coords in all_coords)
    if min_length == 0:
        return None
    
    # Concatenate coordinates for each frame
    sequence = []
    for i in range(min_length):
        frame_coords = []
        for coords in all_coords:
            frame_coords.extend(coords[i])
        sequence.append(frame_coords)
    
    sequence = np.array(sequence)
    
    # Pad or truncate to fixed length
    if len(sequence) < sequence_length:
        # Pad with zeros
        padding = np.zeros((sequence_length - len(sequence), sequence.shape[1]))
        sequence = np.vstack([sequence, padding])
    else:
        # Truncate
        sequence = sequence[:sequence_length]
    
    return sequence

# Prepare training data
X, y = [], []
sequence_length = 100

print("Loading and processing data...")
for _, row in valid_jumps.iterrows():
    subject_id = row['id']
    jump_id = row['jump']
    height = row['height_measured']
    
    joint_data = load_joint_data(subject_id, jump_id)
    
    if joint_data:
        normalized_data = normalize_coordinates(joint_data)
        sequence = create_sequence(normalized_data, sequence_length)
        
        if sequence is not None:
            X.append(sequence)
            y.append(height)

X = np.array(X)
y = np.array(y)

print(f"Dataset shape: {X.shape}, Labels: {len(y)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale targets
scaler = StandardScaler()
y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).flatten()
y_test_scaled = scaler.transform(y_test.reshape(-1, 1)).flatten()

# Build LSTM model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(sequence_length, X.shape[2])),
    Dropout(0.3),
    LSTM(32, return_sequences=False),
    Dropout(0.3),
    Dense(16, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint = ModelCheckpoint('vertical_jump_model.h5', save_best_only=True, monitor='val_loss')

# Train model
print("Training model...")
history = model.fit(
    X_train, y_train_scaled,
    validation_data=(X_test, y_test_scaled),
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping, checkpoint],
    verbose=1
)

# Evaluate using the trained model (early stopping already restored best weights)
y_pred_scaled = model.predict(X_test)
y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Test MAE: {mae:.2f}")
print(f"Test RMSE: {rmse:.2f}")

# Save model in newer format and export
model.save('vertical_jump_model.keras')
model.export('exported_model')
print("Model saved as 'vertical_jump_model.keras' and exported to 'exported_model' folder")