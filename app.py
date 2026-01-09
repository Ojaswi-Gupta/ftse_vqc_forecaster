import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use('Agg') # Non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64
from datetime import datetime, timedelta

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE

# --- Qiskit imports ---
from qiskit_aer import AerSimulator
from qiskit.circuit.library import ZFeatureMap, EfficientSU2
from qiskit_algorithms.optimizers import SPSA
from qiskit.primitives import Sampler
from qiskit_machine_learning.algorithms import VQC

# --- Flask imports ---
from flask import Flask, request, jsonify, render_template

# ==============================================================================
# 1. DATA AND MODELING FUNCTIONS
# ==============================================================================

def get_ftse_data(ticker="^FTSE", start_date="2022-01-01", end_date="2026-01-08"):
    """Downloads and preprocesses FTSE 100 data from Yahoo Finance."""
    print(f"Downloading FTSE 100 data from {start_date} to {end_date}...")
    df = yf.download(ticker, start=start_date, end=end_date, progress=False)

    # --- FIX: Select the correct level from the MultiIndex as the new columns ---
    df.columns = df.columns.get_level_values(0)

    df['Returns'] = df['Close'].pct_change()
    df['Direction'] = np.where(df['Close'].shift(-1) > df['Close'], 1, 0)

    # Standard Indicators
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df['SMA_5'] = df['Close'].rolling(window=5).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_Diff'] = df['SMA_5'] - df['SMA_20']

    # Add MACD
    exp12 = df['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp12 - exp26
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # Add Bollinger Bands
    df['SMA_20_BB'] = df['Close'].rolling(window=20).mean()
    df['Std_Dev'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['SMA_20_BB'] + (df['Std_Dev'] * 2)
    df['Lower_Band'] = df['SMA_20_BB'] - (df['Std_Dev'] * 2)
    df['Percent_B'] = df['Close'].sub(df['Lower_Band']).div(df['Upper_Band'].sub(df['Lower_Band']))

    df.dropna(inplace=True)

    print("Data processing complete.")
    return df

def train_vqc_model_balanced(data, features):
    """Trains the VQC model and returns the model, scaler, and a confusion matrix plot."""
    X = data[features].values
    y = data['Direction'].values

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    smote = SMOTE(random_state=42)
    X_balanced, y_balanced = smote.fit_resample(X_scaled, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_balanced, y_balanced, test_size=0.3, random_state=42, stratify=y_balanced
    )

    num_features = len(features)
    feature_map = ZFeatureMap(feature_dimension=num_features, reps=1)
    ansatz = EfficientSU2(num_qubits=num_features, reps=3)
    optimizer = SPSA(maxiter=150)
    sampler = Sampler()

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=optimizer,
        sampler=sampler
    )
    print("Training the VQC model on balanced data... This may take a while.")
    vqc.fit(X_train, y_train)

    y_pred = vqc.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model training complete. Accuracy: {accuracy * 100:.2f}%")

    # Generate Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'], ax=ax)
    ax.set_title('VQC Confusion Matrix - FTSE 100 Direction (Balanced)')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

    # Save plot to a string
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    img_str = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)

    return vqc, scaler, features, img_str

def calculate_features_for_date(ticker, features, date_str):
    """Calculates feature values for a specific date needed for prediction."""
    end_date = pd.to_datetime(date_str)
    start_date = end_date - timedelta(days=60)

    df = yf.download(ticker, start=start_date, end=end_date, progress=False)

    # --- FIX: Select the correct level from the MultiIndex as the new columns ---
    df.columns = df.columns.get_level_values(0)

    if df.empty:
        raise ValueError(f"No data available for date range around {date_str}")

    # Standard Indicators
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df['SMA_5'] = df['Close'].rolling(window=5).mean()
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_Diff'] = df['SMA_5'] - df['SMA_20']

    # Add MACD
    exp12 = df['Close'].ewm(span=12, adjust=False).mean()
    exp26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp12 - exp26

    # Add Bollinger Bands
    df['SMA_20_BB'] = df['Close'].rolling(window=20).mean()
    df['Std_Dev'] = df['Close'].rolling(window=20).std()
    df['Upper_Band'] = df['SMA_20_BB'] + (df['Std_Dev'] * 2)
    df['Lower_Band'] = df['SMA_20_BB'] - (df['Std_Dev'] * 2)
    df['Percent_B'] = df['Close'].sub(df['Lower_Band']).div(df['Upper_Band'].sub(df['Lower_Band']))

    # Get the last valid row
    last_day_features = df[features].iloc[-1]

    if last_day_features.isnull().any():
        raise ValueError(f"Could not calculate features for {date_str}. Not enough data.")

    return last_day_features.values.reshape(1, -1)

# ==============================================================================
# 2. FLASK APPLICATION SETUP
# ==============================================================================

app = Flask(__name__)

# --- Global variables to hold the trained model and scaler ---
vqc_model = None
scaler_obj = None
feature_list = None
confusion_matrix_img = None

@app.route('/')
def home():
    """Renders the main HTML page."""
    return render_template('index.html', confusion_matrix=confusion_matrix_img)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles prediction requests from the frontend."""
    if not vqc_model:
        return jsonify({'error': 'Model is not trained yet. Please wait.'}), 503

    try:
        data = request.get_json()
        input_date = data['date']

        feature_vals = calculate_features_for_date("^FTSE", feature_list, input_date)

        feature_vals_scaled = scaler_obj.transform(feature_vals)

        prediction = vqc_model.predict(feature_vals_scaled)
        direction = "Up" if prediction == 1 else "Down"

        return jsonify({'prediction': direction})

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/get_history')
def get_history():
    """Returns the last 30 days of FTSE 100 prices for the chart."""
    try:
        df = yf.download("^FTSE", period="1mo", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        # Convert index to strings and Close prices to a list
        dates = df.index.strftime('%Y-%m-%d').tolist()
        prices = df['Close'].values.flatten().tolist()
        
        return jsonify({'dates': dates, 'prices': prices})
    except Exception as e:
        return jsonify({'error': str(e)}), 400
    
# ==============================================================================
# 3. MAIN EXECUTION: Train the model when the server starts
# ==============================================================================

if __name__ == "__main__":
    print("--- Initializing Server: Starting VQC Model Training ---")

    historical_start = "2010-01-01"
    historical_end = datetime.now().strftime("%Y-%m-%d")

    data = get_ftse_data(start_date=historical_start, end_date=historical_end)
    features = ['RSI', 'SMA_Diff', 'MACD', 'Percent_B']

    vqc_model, scaler_obj, feature_list, confusion_matrix_img = train_vqc_model_balanced(data, features)

    print("--- Model is trained and server is ready to accept requests. ---")

    # --- Run the Flask app ---
    app.run(host='0.0.0.0', port=5001, debug=True, use_reloader=False)