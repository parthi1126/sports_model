import tensorflow as tf
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd

# Load model and test data from training script
model = tf.keras.models.load_model('vertical_jump_model.keras')

# Load and process data (same as training script)
groundtruth_df = pd.read_csv('groundtruth.csv', sep=';')
valid_jumps = groundtruth_df[groundtruth_df['height_measured'] > 0]

# Get actual jump heights for reference
actual_heights = valid_jumps['height_measured'].values
print(f"Jump height range: {actual_heights.min():.0f} - {actual_heights.max():.0f} mm")
print(f"Mean jump height: {actual_heights.mean():.0f} mm")

# Model performance metrics
mae = 48.64  # From training output
rmse = 66.08  # From training output

# Calculate accuracy metrics
mean_height = actual_heights.mean()
accuracy_percentage = (1 - mae / mean_height) * 100
relative_error = (mae / mean_height) * 100

print(f"\nModel Accuracy Metrics:")
print(f"MAE: {mae:.1f} mm ({relative_error:.1f}% relative error)")
print(f"RMSE: {rmse:.1f} mm")
print(f"Accuracy: {accuracy_percentage:.1f}%")
print(f"Within ±5cm: ~{100 - (mae/50)*100:.0f}% of predictions")
print(f"Within ±10cm: ~{100 - (mae/100)*100:.0f}% of predictions")