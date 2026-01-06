from tkinter import *
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk
from tkinter import messagebox
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle
import datetime
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import csv

# TensorFlow / Keras
try:
    from tensorflow.keras.models import Sequential, model_from_json
    from tensorflow.keras.layers import Dense, Activation, Dropout, Flatten, LSTM, SimpleRNN, BatchNormalization, Conv1D, MaxPooling1D, GlobalAveragePooling1D
    from tensorflow.keras.utils import to_categorical
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available, using scikit-learn only")

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer

# PDF generation
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Image, Spacer
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# -------------------- Global Variables --------------------
global filename, df_display
global rnn_acc, lstm_acc, ff_acc, cnn_acc, rf_acc
global classifier
global X, Y, Y1
global rainfall_dataset
global crop_dataset
global soil_dataset
global le
global weight_for_0
global weight_for_1
global X_train, X_test, y_train, y_test
global scalerX
global merged_dataset
global current_data_view
global model
global imputer
global available_features

# Initialize global variables
scalerX = StandardScaler()
imputer = SimpleImputer(strategy='median')
filename = ""
rnn_acc = lstm_acc = ff_acc = cnn_acc = rf_acc = 0
classifier = None
model = None
X = Y = Y1 = rainfall_dataset = crop_dataset = soil_dataset = le = None
weight_for_0 = weight_for_1 = 0
X_train = X_test = y_train = y_test = None
merged_dataset = None
current_data_view = None
df_display = None
available_features = []

# -------------------- Modern Color Scheme --------------------
COLORS = {
    'primary': '#2E8B57',  # Sea Green
    'secondary': '#3CB371',  # Medium Sea Green
    'accent': '#FF6B35',    # Orange
    'background': '#F5F5F5',
    'text': '#2C3E50',
    'success': '#27AE60',
    'warning': '#E67E22',
    'danger': '#E74C3C',
    'info': '#3498DB'
}

# -------------------- Enhanced Functions --------------------

def apply_modern_style():
    """Apply modern styling to widgets"""
    style = ttk.Style()
    
    # Configure modern theme
    style.theme_use('clam')
    
    # Configure button styles
    style.configure('Primary.TButton', 
                   background=COLORS['primary'],
                   foreground='white',
                   borderwidth=1,
                   focuscolor='none',
                   font=('Arial', 10, 'bold'),
                   padding=(15, 8))
    
    style.configure('Secondary.TButton',
                   background=COLORS['secondary'],
                   foreground='white',
                   borderwidth=1,
                   font=('Arial', 9),
                   padding=(12, 6))
    
    style.configure('Accent.TButton',
                   background=COLORS['accent'],
                   foreground='white',
                   borderwidth=1,
                   font=('Arial', 10, 'bold'),
                   padding=(12, 6))
    
    # Configure label styles
    style.configure('Title.TLabel',
                   background=COLORS['background'],
                   foreground=COLORS['text'],
                   font=('Arial', 16, 'bold'),
                   padding=5)
    
    style.configure('Subtitle.TLabel',
                   background=COLORS['background'],
                   foreground=COLORS['primary'],
                   font=('Arial', 11, 'bold'),
                   padding=3)

def load_soil_data():
    """Load soil and environmental data"""
    global soil_dataset
    try:
        soil_dataset = pd.read_csv('dataset/soil_environmental_data.csv')
        return True
    except Exception as e:
        return False

def upload():
    global filename, rainfall_dataset, crop_dataset, le, df_display, current_data_view, soil_dataset
    filename = filedialog.askdirectory(initialdir=".")
    try:
        # Load datasets
        rainfall_dataset = pd.read_csv('dataset/district_wise_rainfall_normal.csv')
        crop_dataset = pd.read_csv('dataset/Agriculture_In_India.csv')
        
        # Load soil data
        soil_loaded = load_soil_data()

        clear_output()
        text.insert(END, "🌱 Dataset Loaded Successfully!\n\n", 'success')
        text.insert(END, f"📊 Rainfall Dataset Shape: {rainfall_dataset.shape}\n", 'info')
        text.insert(END, f"📊 Crop Dataset Shape: {crop_dataset.shape}\n", 'info')
        if soil_loaded:
            text.insert(END, f"🌱 Soil Dataset Shape: {soil_dataset.shape}\n", 'info')
        else:
            text.insert(END, f"⚠️ Soil dataset not found\n", 'warning')
        text.insert(END, "\n")

        # Handle missing values
        crop_dataset.fillna(method='ffill', inplace=True)
        crop_dataset.fillna(0, inplace=True)
        
        # Convert Production to numeric, handling errors
        crop_dataset['Production'] = pd.to_numeric(crop_dataset['Production'], errors='coerce')
        crop_dataset['Production'].fillna(crop_dataset['Production'].median(), inplace=True)
        crop_dataset['Production'] = crop_dataset['Production'].astype(np.int64)

        # Display dataset info
        text.insert(END, "📋 Dataset Information\n", 'subtitle')
        text.insert(END, f"Columns: {list(crop_dataset.columns)}\n", 'info')
        
        # Show basic statistics
        text.insert(END, "📈 Basic Statistics\n", 'subtitle')
        text.insert(END, f"Crop Year Range: {crop_dataset['Crop_Year'].min()} - {crop_dataset['Crop_Year'].max()}\n", 'info')
        text.insert(END, f"Number of Unique Crops: {crop_dataset['Crop'].nunique()}\n", 'info')
        text.insert(END, f"Number of States: {crop_dataset['State_Name'].nunique()}\n\n", 'info')

        # Set current data view
        current_data_view = crop_dataset
        df_display = crop_dataset.copy()
        
        update_data_preview()
        update_stats_dashboard()
        
        status_bar.config(text="✅ Datasets loaded successfully - Ready for analysis")

    except Exception as e:
        clear_output()
        text.insert(END, f"❌ Error loading datasets: {str(e)}\n", 'error')
        text.insert(END, "Please check if dataset files exist in the correct location.\n", 'warning')
        status_bar.config(text="❌ Error loading datasets")

def enhanced_merge_datasets():
    """Merge crop, rainfall and soil data"""
    global rainfall_dataset, crop_dataset, soil_dataset, merged_dataset, current_data_view, df_display
    clear_output()
    try:
        if rainfall_dataset is None or crop_dataset is None:
            text.insert(END, "❌ Please upload datasets first!\n", 'error')
            return

        text.insert(END, "🔄 Merging All Datasets...\n", 'subtitle')
        
        # Clean and standardize names
        rainfall_clean = rainfall_dataset.copy()
        rainfall_clean['STATE_UT_NAME'] = rainfall_clean['STATE_UT_NAME'].str.upper().str.strip()
        rainfall_clean['DISTRICT'] = rainfall_clean['DISTRICT'].str.upper().str.strip()

        crop_clean = crop_dataset.copy()
        crop_clean['State_Name'] = crop_clean['State_Name'].str.upper().str.strip()
        crop_clean['District_Name'] = crop_clean['District_Name'].str.upper().str.strip()

        # First merge crop and rainfall
        merged_dataset = pd.merge(
            crop_clean,
            rainfall_clean,
            left_on=['State_Name', 'District_Name'],
            right_on=['STATE_UT_NAME', 'DISTRICT'],
            how='left'
        )

        # Then merge with soil data if available
        soil_loaded = load_soil_data()
        if soil_loaded:
            soil_clean = soil_dataset.copy()
            soil_clean['State_Name'] = soil_clean['State_Name'].str.upper().str.strip()
            soil_clean['District_Name'] = soil_clean['District_Name'].str.upper().str.strip()
            
            merged_dataset = pd.merge(
                merged_dataset,
                soil_clean,
                on=['State_Name', 'District_Name'],
                how='left'
            )
            text.insert(END, "✅ Soil Data Integrated!\n", 'success')

        # Handle missing values more robustly
        rainfall_cols = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC', 'ANNUAL']
        for col in rainfall_cols:
            if col in merged_dataset.columns:
                # Fill with state average, then district average, then overall median
                state_avg = merged_dataset.groupby('State_Name')[col].transform('mean')
                district_avg = merged_dataset.groupby('District_Name')[col].transform('mean')
                overall_median = merged_dataset[col].median()
                
                merged_dataset[col].fillna(state_avg, inplace=True)
                merged_dataset[col].fillna(district_avg, inplace=True)
                merged_dataset[col].fillna(overall_median, inplace=True)

        # Fill soil data missing values
        soil_cols = ['Soil_pH', 'Soil_Organic_Carbon', 'Nitrogen_kg_ha', 'Phosphorus_kg_ha', 'Potassium_kg_ha', 
                    'Avg_Annual_Temp', 'Avg_Humidity', 'Elevation_m']
        for col in soil_cols:
            if col in merged_dataset.columns:
                # Fill with state median, then overall median
                state_median = merged_dataset.groupby('State_Name')[col].transform('median')
                overall_median = merged_dataset[col].median()
                
                merged_dataset[col].fillna(state_median, inplace=True)
                merged_dataset[col].fillna(overall_median, inplace=True)

        text.insert(END, "✅ All Datasets Merged Successfully!\n\n", 'success')
        text.insert(END, f"📊 Final Merged Dataset Shape: {merged_dataset.shape}\n", 'info')
        text.insert(END, f"🌧️ Rainfall Features: {len(rainfall_cols)}\n", 'info')
        
        if soil_loaded:
            available_soil = [col for col in soil_cols if col in merged_dataset.columns]
            text.insert(END, f"🌱 Soil Features: {len(available_soil)}\n", 'info')

        # Check for remaining missing values
        missing_values = merged_dataset.isnull().sum().sum()
        if missing_values > 0:
            text.insert(END, f"⚠️ Warning: {missing_values} missing values still present\n", 'warning')
            text.insert(END, "These will be handled during preprocessing\n", 'info')

        current_data_view = merged_dataset
        df_display = merged_dataset.copy()
        
        update_data_preview()
        update_stats_dashboard()
        
        status_bar.config(text="✅ All datasets merged successfully")

    except Exception as e:
        text.insert(END, f"❌ Error merging datasets: {str(e)}\n", 'error')
        status_bar.config(text="❌ Error merging datasets")

def preprocess():
    global weight_for_0, weight_for_1, merged_dataset, le, X, Y, Y1, X_train, X_test, y_train, y_test, imputer, available_features
    clear_output()
    try:
        if merged_dataset is None:
            text.insert(END, "❌ Please merge datasets first!\n", 'error')
            return

        processed_data = merged_dataset.copy()
        le = LabelEncoder()
        categorical_columns = ['State_Name', 'District_Name', 'Season', 'Crop', 'STATE_UT_NAME', 'DISTRICT', 'Soil_Type']

        text.insert(END, "⚙️ Data Preprocessing Started\n", 'subtitle')
        encoding_info = "🔧 Label Encoding Applied:\n"
        for col in categorical_columns:
            if col in processed_data.columns:
                processed_data[col] = le.fit_transform(processed_data[col].astype(str))
                encoding_info += f"• {col}: {len(le.classes_)} classes\n"
        text.insert(END, encoding_info + "\n", 'info')

        # Feature selection
        feature_columns = ['State_Name', 'District_Name', 'Season', 'Crop', 'Area', 'Crop_Year']
        rainfall_features = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC', 'ANNUAL']
        soil_features = ['Soil_pH', 'Soil_Organic_Carbon', 'Nitrogen_kg_ha', 'Phosphorus_kg_ha', 'Potassium_kg_ha', 'Avg_Annual_Temp']

        all_features = feature_columns + rainfall_features + soil_features
        available_features = [col for col in all_features if col in processed_data.columns]

        X = processed_data[available_features].values
        Y = processed_data['Production'].values

        # Handle any remaining missing values in X
        missing_before = np.isnan(X).sum()
        if missing_before > 0:
            text.insert(END, f"🔧 Handling {missing_before} missing values...\n", 'info')
            imputer.fit(X)
            X = imputer.transform(X)
            missing_after = np.isnan(X).sum()
            text.insert(END, f"✅ Missing values after imputation: {missing_after}\n\n", 'success')

        # Convert to classification problem (High/Low yield)
        avg = np.average(Y)
        Y1 = [1 if y >= avg else 0 for y in Y]
        Y = np.asarray(Y1, dtype='uint8')

        unique, counts = np.unique(Y, return_counts=True)
        class_dist = dict(zip(unique, counts))
        
        text.insert(END, "📈 Class Distribution Analysis\n", 'subtitle')
        text.insert(END, f"• Low Yield (0): {class_dist.get(0, 0):,} samples\n", 'info')
        text.insert(END, f"• High Yield (1): {class_dist.get(1, 0):,} samples\n", 'info')
        text.insert(END, f"• Average Production: {avg:,.0f} units\n\n", 'info')

        total = len(Y)
        weight_for_0 = (1 / class_dist[0]) * (total / 2.0) if 0 in class_dist else 1
        weight_for_1 = (1 / class_dist[1]) * (total / 2.0) if 1 in class_dist else 1

        Y = to_categorical(Y).astype('uint8')
        X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
        
        # Scale the data
        scalerX.fit(X_train)
        X_train = scalerX.transform(X_train)
        X_test = scalerX.transform(X_test)
        X = scalerX.transform(X)

        text.insert(END, "✅ Data Preprocessing Complete!\n\n", 'success')
        text.insert(END, f"📊 Dataset Split:\n", 'subtitle')
        text.insert(END, f"• Training set: {X_train.shape[0]:,} samples\n", 'info')
        text.insert(END, f"• Test set: {X_test.shape[0]:,} samples\n", 'info')
        text.insert(END, f"• Features: {len(available_features)}\n\n", 'info')
        
        text.insert(END, f"🔧 Features used ({len(available_features)}):\n", 'subtitle')
        for i, feature in enumerate(available_features, 1):
            text.insert(END, f"  {i}. {feature}\n", 'info')

        status_bar.config(text="✅ Data preprocessing complete - Ready for model training")

    except Exception as e:
        text.insert(END, f"❌ Error in preprocessing: {str(e)}\n", 'error')
        status_bar.config(text="❌ Error in preprocessing")

def train_model():
    """Train machine learning model for yield prediction"""
    global X_train, X_test, y_train, y_test, model, available_features
    
    if X_train is None:
        messagebox.showwarning("Warning", "Please preprocess data first!")
        return
    
    clear_output()
    text.insert(END, "🤖 Training Yield Prediction Model...\n", 'subtitle')
    
    try:
        # Convert back from categorical for regression
        y_train_reg = np.argmax(y_train, axis=1)
        y_test_reg = np.argmax(y_test, axis=1)
        
        # Debug info
        text.insert(END, f"📊 Data Shapes:\n", 'info')
        text.insert(END, f"• X_train: {X_train.shape}\n", 'info')
        text.insert(END, f"• y_train: {y_train_reg.shape}\n", 'info')
        text.insert(END, f"• X_test: {X_test.shape}\n", 'info')
        text.insert(END, f"• y_test: {y_test_reg.shape}\n\n", 'info')
        
        # Check for NaN values and handle them
        if np.isnan(X_train).any() or np.isnan(y_train_reg).any():
            text.insert(END, "⚠️ Handling missing values in training data...\n", 'warning')
            
            # Create mask for non-NaN rows
            train_mask = ~np.isnan(X_train).any(axis=1) & ~np.isnan(y_train_reg)
            test_mask = ~np.isnan(X_test).any(axis=1) & ~np.isnan(y_test_reg)
            
            X_train_clean = X_train[train_mask]
            y_train_clean = y_train_reg[train_mask]
            X_test_clean = X_test[test_mask]
            y_test_clean = y_test_reg[test_mask]
            
            text.insert(END, f"• Cleaned training samples: {len(X_train_clean)}\n", 'info')
            text.insert(END, f"• Cleaned test samples: {len(X_test_clean)}\n\n", 'info')
        else:
            X_train_clean = X_train
            y_train_clean = y_train_reg
            X_test_clean = X_test
            y_test_clean = y_test_reg
        
        # Check if we have enough data
        if len(X_train_clean) < 10 or len(X_test_clean) < 5:
            text.insert(END, "❌ Not enough data after cleaning!\n", 'error')
            text.insert(END, f"Training samples: {len(X_train_clean)}, Test samples: {len(X_test_clean)}\n", 'error')
            return
        
        # Train multiple models
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42, max_depth=10),
            'Linear Regression': LinearRegression(),
            'Hist Gradient Boosting': HistGradientBoostingRegressor(random_state=42, max_iter=50)
        }
        
        results = {}
        
        for name, mdl in models.items():
            try:
                text.insert(END, f"🔄 Training {name}...\n", 'info')
                
                # Train model
                mdl.fit(X_train_clean, y_train_clean)
                
                # Make predictions
                y_pred = mdl.predict(X_test_clean)
                
                # Calculate metrics
                mae = mean_absolute_error(y_test_clean, y_pred)
                mse = mean_squared_error(y_test_clean, y_pred)
                r2 = r2_score(y_test_clean, y_pred)
                
                # For classification accuracy (since we're predicting 0/1 classes)
                y_pred_class = (y_pred > 0.5).astype(int)
                accuracy = accuracy_score(y_test_clean, y_pred_class)
                
                results[name] = {
                    'model': mdl,
                    'mae': mae,
                    'mse': mse,
                    'r2': r2,
                    'accuracy': accuracy
                }
                
                text.insert(END, f"📊 {name} Results:\n", 'subtitle')
                text.insert(END, f"• MAE: {mae:.4f}\n", 'info')
                text.insert(END, f"• MSE: {mse:.4f}\n", 'info')
                text.insert(END, f"• R² Score: {r2:.4f}\n", 'info')
                text.insert(END, f"• Accuracy: {accuracy:.2%}\n\n", 'info')
                
            except Exception as model_error:
                text.insert(END, f"❌ {name} failed: {str(model_error)}\n", 'error')
                continue
        
        if not results:
            text.insert(END, "❌ All models failed to train!\n", 'error')
            return
        
        # Select best model based on R² score
        best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
        best_result = results[best_model_name]
        
        text.insert(END, f"🏆 Best Model: {best_model_name}\n", 'success')
        text.insert(END, f"📈 R² Score: {best_result['r2']:.4f}\n", 'info')
        text.insert(END, f"🎯 Accuracy: {best_result['accuracy']:.2%}\n", 'info')
        text.insert(END, f"📊 MAE: {best_result['mae']:.4f}\n\n", 'info')
        
        # Store the best model
        global model
        model = best_result['model']
        
        # Show feature importance if available
        if hasattr(model, 'feature_importances_'):
            text.insert(END, "🔍 Top 5 Important Features:\n", 'subtitle')
            feature_importance = model.feature_importances_
            top_indices = np.argsort(feature_importance)[-5:][::-1]
            
            # Get feature names
            feature_names = available_features if available_features else [f"Feature_{i}" for i in range(len(feature_importance))]
            
            for i, idx in enumerate(top_indices):
                if idx < len(feature_names):
                    text.insert(END, f"  {i+1}. {feature_names[idx]}: {feature_importance[idx]:.4f}\n", 'info')
        
        status_bar.config(text=f"✅ Model training complete - Best: {best_model_name}")
        
    except Exception as e:
        text.insert(END, f"❌ Model training error: {str(e)}\n", 'error')
        import traceback
        text.insert(END, f"Detailed error: {traceback.format_exc()}\n", 'error')
        status_bar.config(text="❌ Model training failed")

def predict_yield():
    """Predict crop yield using trained model"""
    global merged_dataset, model, imputer, available_features
    
    if merged_dataset is None:
        messagebox.showwarning("Warning", "Please load and merge data first!")
        return
    
    if model is None:
        messagebox.showwarning("Warning", "Please train model first!")
        return
    
    clear_output()
    text.insert(END, "🤖 Starting Yield Prediction...\n", 'subtitle')
    
    try:
        # Prepare features for prediction (same as preprocessing)
        processed_data = merged_dataset.copy()
        le = LabelEncoder()
        categorical_columns = ['State_Name', 'District_Name', 'Season', 'Crop', 'STATE_UT_NAME', 'DISTRICT', 'Soil_Type']
        
        for col in categorical_columns:
            if col in processed_data.columns:
                processed_data[col] = le.fit_transform(processed_data[col].astype(str))

        # Use the same features that were used during training
        if not available_features:
            feature_columns = ['State_Name', 'District_Name', 'Season', 'Crop', 'Area', 'Crop_Year']
            rainfall_features = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC', 'ANNUAL']
            soil_features = ['Soil_pH', 'Soil_Organic_Carbon', 'Nitrogen_kg_ha', 'Phosphorus_kg_ha', 'Potassium_kg_ha', 'Avg_Annual_Temp']
            
            all_features = feature_columns + rainfall_features + soil_features
            available_features = [col for col in all_features if col in processed_data.columns]
        
        # Create prediction dataset
        prediction_data = processed_data[available_features].copy()
        
        # Handle missing values
        if prediction_data.isnull().any().any():
            text.insert(END, "🔧 Handling missing values for prediction...\n", 'info')
            prediction_values = prediction_data.values
            prediction_values = imputer.transform(prediction_values)
            prediction_data = pd.DataFrame(prediction_values, columns=prediction_data.columns)
        
        # Scale the data
        prediction_scaled = scalerX.transform(prediction_data)
        
        # Make predictions
        predictions = model.predict(prediction_scaled)
        
        # Add predictions to dataset
        merged_dataset['Predicted_Production'] = predictions
        merged_dataset['Yield_Efficiency'] = (predictions / merged_dataset['Area']).round(2)
        merged_dataset['Yield_Class'] = ['High' if pred > predictions.mean() else 'Low' for pred in predictions]
        merged_dataset['Prediction_Error'] = (merged_dataset['Production'] - predictions).round(2)
        merged_dataset['Error_Percentage'] = ((merged_dataset['Prediction_Error'] / merged_dataset['Production']) * 100).round(2)
        
        text.insert(END, "✅ Yield Prediction Completed!\n\n", 'success')
        text.insert(END, f"📈 Prediction Statistics:\n", 'subtitle')
        text.insert(END, f"• Average Predicted Yield: {predictions.mean():.0f} units\n", 'info')
        text.insert(END, f"• Max Predicted Yield: {predictions.max():.0f} units\n", 'info')
        text.insert(END, f"• Min Predicted Yield: {predictions.min():.0f} units\n", 'info')
        text.insert(END, f"• Average Yield Efficiency: {merged_dataset['Yield_Efficiency'].mean():.2f} units/area\n", 'info')
        text.insert(END, f"• High Yield Predictions: {(merged_dataset['Yield_Class'] == 'High').sum()} records\n\n", 'info')
        
        # Show top predictions
        text.insert(END, "🏆 Top 5 High-Yield Predictions:\n", 'subtitle')
        top_yields = merged_dataset.nlargest(5, 'Predicted_Production')[['State_Name', 'District_Name', 'Crop', 'Area', 'Production', 'Predicted_Production', 'Yield_Efficiency']]
        text.insert(END, top_yields.to_string() + "\n\n", 'data')
        
        current_data_view = merged_dataset
        df_display = merged_dataset.copy()
        update_data_preview()
        
        # Auto-export predictions
        export_predictions_with_timestamp()
        
        status_bar.config(text="✅ Yield prediction completed - Results exported!")
        
    except Exception as e:
        text.insert(END, f"❌ Prediction error: {str(e)}\n", 'error')
        status_bar.config(text="❌ Prediction failed")

def predict_present_year():
    """Predict yield for present year data"""
    global merged_dataset, model, available_features, scalerX
    
    if merged_dataset is None:
        messagebox.showwarning("Warning", "Please load dataset first!")
        return
    
    if model is None:
        messagebox.showwarning("Warning", "Please train model first!")
        return
    
    clear_output()
    text.insert(END, "📅 Predicting for Present Year Data...\n", 'subtitle')
    
    try:
        # Get current year
        current_year = datetime.datetime.now().year
        text.insert(END, f"🎯 Predicting for year: {current_year}\n\n", 'info')
        
        # Create present year dataset (use latest available data)
        present_data = merged_dataset.copy()
        
        # Update Crop_Year to current year for prediction
        present_data['Crop_Year'] = current_year
        
        # Prepare features for prediction
        processed_data = present_data.copy()
        le = LabelEncoder()
        categorical_columns = ['State_Name', 'District_Name', 'Season', 'Crop', 'STATE_UT_NAME', 'DISTRICT', 'Soil_Type']
        
        for col in categorical_columns:
            if col in processed_data.columns:
                processed_data[col] = le.fit_transform(processed_data[col].astype(str))

        # Create prediction dataset
        prediction_data = processed_data[available_features].copy()
        
        # Handle missing values
        if prediction_data.isnull().any().any():
            prediction_values = prediction_data.values
            prediction_values = imputer.transform(prediction_values)
            prediction_data = pd.DataFrame(prediction_values, columns=prediction_data.columns)
        
        # Scale the data
        prediction_scaled = scalerX.transform(prediction_data)
        
        # Make predictions
        predictions = model.predict(prediction_scaled)
        
        # Add predictions to dataset
        present_data['Predicted_Production'] = predictions
        present_data['Yield_Efficiency'] = (predictions / present_data['Area']).round(2)
        present_data['Yield_Class'] = ['High' if pred > predictions.mean() else 'Low' for pred in predictions]
        present_data['Prediction_Year'] = current_year
        
        text.insert(END, "✅ Present Year Prediction Completed!\n\n", 'success')
        text.insert(END, f"📈 Present Year Prediction Statistics:\n", 'subtitle')
        text.insert(END, f"• Year: {current_year}\n", 'info')
        text.insert(END, f"• Average Predicted Yield: {predictions.mean():.0f} units\n", 'info')
        text.insert(END, f"• Max Predicted Yield: {predictions.max():.0f} units\n", 'info')
        text.insert(END, f"• Min Predicted Yield: {predictions.min():.0f} units\n", 'info')
        text.insert(END, f"• High Yield Predictions: {(present_data['Yield_Class'] == 'High').sum()} records\n\n", 'info')
        
        # Show top predictions for present year
        text.insert(END, "🏆 Top 5 Present Year High-Yield Predictions:\n", 'subtitle')
        top_yields = present_data.nlargest(5, 'Predicted_Production')[['State_Name', 'District_Name', 'Crop', 'Area', 'Predicted_Production', 'Yield_Efficiency']]
        text.insert(END, top_yields.to_string() + "\n\n", 'data')
        
        # Export present year predictions
        export_present_year_predictions(present_data, current_year)
        
        # Show comparison with historical data
        show_historical_comparison(present_data, current_year)
        
        status_bar.config(text=f"✅ Present year ({current_year}) prediction completed!")
        
    except Exception as e:
        text.insert(END, f"❌ Present year prediction error: {str(e)}\n", 'error')
        status_bar.config(text="❌ Present year prediction failed")

def show_historical_comparison(present_data, current_year):
    """Show comparison between present year predictions and historical data"""
    try:
        if 'Production' in merged_dataset.columns:
            text.insert(END, "📊 Historical vs Present Year Comparison:\n", 'subtitle')
            
            # Calculate historical averages
            historical_avg = merged_dataset['Production'].mean()
            present_avg = present_data['Predicted_Production'].mean()
            
            text.insert(END, f"• Historical Average Production: {historical_avg:.0f} units\n", 'info')
            text.insert(END, f"• Present Year Predicted Average: {present_avg:.0f} units\n", 'info')
            
            change_percentage = ((present_avg - historical_avg) / historical_avg) * 100
            if change_percentage > 0:
                text.insert(END, f"• Change: +{change_percentage:.1f}% 📈\n", 'success')
            else:
                text.insert(END, f"• Change: {change_percentage:.1f}% 📉\n", 'warning')
            
            text.insert(END, "\n")
            
    except Exception as e:
        text.insert(END, f"⚠️ Could not generate historical comparison: {str(e)}\n", 'warning')

def export_predictions_with_timestamp():
    """Export predictions with timestamp"""
    try:
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"results/predictions_{timestamp}.csv"
        
        # Select columns to export
        export_cols = ['State_Name', 'District_Name', 'Crop_Year', 'Season', 'Crop', 'Area', 
                      'Production', 'Predicted_Production', 'Yield_Efficiency', 'Yield_Class',
                      'Prediction_Error', 'Error_Percentage']
        
        available_cols = [col for col in export_cols if col in merged_dataset.columns]
        merged_dataset[available_cols].to_csv(filename, index=False)
        
        text.insert(END, f"💾 Predictions exported to: {filename}\n", 'success')
        
    except Exception as e:
        text.insert(END, f"❌ Export error: {str(e)}\n", 'error')

def export_present_year_predictions(present_data, current_year):
    """Export present year predictions"""
    try:
        os.makedirs('results', exist_ok=True)
        filename = f"results/present_year_predictions_{current_year}.csv"
        
        # Select columns to export
        export_cols = ['State_Name', 'District_Name', 'Crop_Year', 'Season', 'Crop', 'Area', 
                      'Predicted_Production', 'Yield_Efficiency', 'Yield_Class', 'Prediction_Year']
        
        available_cols = [col for col in export_cols if col in present_data.columns]
        present_data[available_cols].to_csv(filename, index=False)
        
        text.insert(END, f"💾 Present year predictions exported to: {filename}\n", 'success')
        
    except Exception as e:
        text.insert(END, f"❌ Present year export error: {str(e)}\n", 'error')

def enhanced_visualization():
    """Enhanced data visualization with predictions"""
    if current_data_view is None:
        messagebox.showwarning("Warning", "Please load data first!")
        return
    
    # Create enhanced visualization window
    viz_window = Toplevel(main)
    viz_window.title("Enhanced Data Visualizations")
    viz_window.geometry("1200x800")
    viz_window.configure(bg=COLORS['background'])
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(15, 12))
    fig.suptitle('Enhanced Crop Yield Analysis & Predictions', fontsize=16, fontweight='bold')
    
    try:
        # Plot 1: Actual vs Predicted Production
        ax1 = plt.subplot(2, 3, 1)
        if 'Production' in current_data_view.columns and 'Predicted_Production' in current_data_view.columns:
            plt.scatter(current_data_view['Production'], current_data_view['Predicted_Production'], alpha=0.6)
            plt.plot([current_data_view['Production'].min(), current_data_view['Production'].max()], 
                    [current_data_view['Production'].min(), current_data_view['Production'].max()], 'r--', lw=2)
            plt.xlabel('Actual Production')
            plt.ylabel('Predicted Production')
            plt.title('Actual vs Predicted Production')
        
        # Plot 2: Yield Efficiency Distribution
        ax2 = plt.subplot(2, 3, 2)
        if 'Yield_Efficiency' in current_data_view.columns:
            current_data_view['Yield_Efficiency'].hist(bins=30, alpha=0.7, color='green')
            plt.xlabel('Yield Efficiency')
            plt.ylabel('Frequency')
            plt.title('Yield Efficiency Distribution')
        
        # Plot 3: Crop-wise Average Yield
        ax3 = plt.subplot(2, 3, 3)
        if 'Crop' in current_data_view.columns and 'Predicted_Production' in current_data_view.columns:
            crop_yield = current_data_view.groupby('Crop')['Predicted_Production'].mean().nlargest(10)
            crop_yield.plot(kind='bar', color='orange')
            plt.xlabel('Crop')
            plt.ylabel('Average Predicted Yield')
            plt.title('Top 10 Crops by Predicted Yield')
            plt.xticks(rotation=45)
        
        # Plot 4: State-wise Production
        ax4 = plt.subplot(2, 3, 4)
        if 'State_Name' in current_data_view.columns and 'Predicted_Production' in current_data_view.columns:
            state_yield = current_data_view.groupby('State_Name')['Predicted_Production'].mean().nlargest(10)
            state_yield.plot(kind='bar', color='purple')
            plt.xlabel('State')
            plt.ylabel('Average Predicted Yield')
            plt.title('Top 10 States by Predicted Yield')
            plt.xticks(rotation=45)
        
        # Plot 5: Seasonal Distribution
        ax5 = plt.subplot(2, 3, 5)
        if 'Season' in current_data_view.columns:
            season_dist = current_data_view['Season'].value_counts()
            plt.pie(season_dist.values, labels=season_dist.index, autopct='%1.1f%%', startangle=90)
            plt.title('Season Distribution')
        
        # Plot 6: Yearly Trend
        ax6 = plt.subplot(2, 3, 6)
        if 'Crop_Year' in current_data_view.columns and 'Predicted_Production' in current_data_view.columns:
            yearly_trend = current_data_view.groupby('Crop_Year')['Predicted_Production'].mean()
            plt.plot(yearly_trend.index, yearly_trend.values, marker='o', linewidth=2)
            plt.xlabel('Year')
            plt.ylabel('Average Predicted Yield')
            plt.title('Yearly Yield Trend')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Embed plot in tkinter window
        canvas = FigureCanvasTkAgg(fig, master=viz_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # Add export button for the plot
        def export_enhanced_plot():
            plot_filename = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("PDF files", "*.pdf"), ("All files", "*.*")],
                title="Save enhanced visualization"
            )
            if plot_filename:
                fig.savefig(plot_filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Enhanced visualization saved as {plot_filename}")
        
        export_btn = ttk.Button(viz_window, text="💾 Save Visualization", 
                               command=export_enhanced_plot, style='Accent.TButton')
        export_btn.pack(pady=10)
        
    except Exception as e:
        messagebox.showerror("Error", f"Could not generate enhanced visualizations: {str(e)}")

# [Keep all your existing functions: search_data, sort_data, show_full_data, export_data, 
# export_filtered_data, show_data_summary, update_data_preview, update_stats_dashboard, 
# clear_output, generate_yield_report - they remain the same]

def search_data():
    """Search functionality for the dataset"""
    global df_display, current_data_view
    
    if current_data_view is None:
        messagebox.showwarning("Warning", "Please load data first!")
        return
    
    search_term = search_entry.get().strip().lower()
    
    if not search_term:
        df_display = current_data_view.copy()
        status_bar.config(text="✅ Showing all data")
    else:
        # Search across all string columns
        mask = pd.Series(False, index=current_data_view.index)
        for col in current_data_view.select_dtypes(include=['object']).columns:
            mask |= current_data_view[col].astype(str).str.lower().str.contains(search_term, na=False)
        
        df_display = current_data_view[mask].copy()
        status_bar.config(text=f"🔍 Found {len(df_display)} records matching '{search_term}'")
    
    update_data_preview()

def sort_data():
    """Sort data by selected column"""
    global df_display
    
    if df_display is None or df_display.empty:
        messagebox.showwarning("Warning", "No data to sort!")
        return
    
    # Create sort dialog
    sort_window = Toplevel(main)
    sort_window.title("Sort Data")
    sort_window.geometry("300x200")
    sort_window.configure(bg=COLORS['background'])
    
    ttk.Label(sort_window, text="Select column to sort by:", style='Subtitle.TLabel').pack(pady=10)
    
    # Column selection
    column_var = StringVar()
    column_combo = ttk.Combobox(sort_window, textvariable=column_var, state="readonly")
    column_combo['values'] = list(df_display.columns)
    if len(df_display.columns) > 0:
        column_combo.set(df_display.columns[0])
    column_combo.pack(pady=5)
    
    # Sort order
    order_var = StringVar(value="ascending")
    ttk.Radiobutton(sort_window, text="Ascending", variable=order_var, value="ascending").pack()
    ttk.Radiobutton(sort_window, text="Descending", variable=order_var, value="descending").pack()
    
    def apply_sort():
        column = column_var.get()
        ascending = order_var.get() == "ascending"
        
        if column:
            df_display.sort_values(by=column, ascending=ascending, inplace=True)
            update_data_preview()
            sort_window.destroy()
            status_bar.config(text=f"✅ Data sorted by {column} ({order_var.get()})")
    
    ttk.Button(sort_window, text="Apply Sort", command=apply_sort, style='Primary.TButton').pack(pady=10)

def show_full_data():
    """Show complete dataset in a new window"""
    global df_display
    
    if df_display is None or df_display.empty:
        messagebox.showwarning("Warning", "No data to display!")
        return
    
    # Create new window for full data
    data_window = Toplevel(main)
    data_window.title(f"Complete Dataset View - {len(df_display)} records")
    data_window.geometry("1200x700")
    
    # Create frame for treeview and scrollbars
    frame = ttk.Frame(data_window)
    frame.pack(fill=BOTH, expand=True, padx=10, pady=10)
    
    # Create treeview
    tree = ttk.Treeview(frame)
    
    # Scrollbars
    v_scroll = ttk.Scrollbar(frame, orient=VERTICAL, command=tree.yview)
    h_scroll = ttk.Scrollbar(frame, orient=HORIZONTAL, command=tree.xview)
    tree.configure(yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set)
    
    # Define columns
    tree["columns"] = list(df_display.columns)
    tree["show"] = "headings"
    
    # Create headings
    for col in df_display.columns:
        tree.heading(col, text=col)
        tree.column(col, width=100, minwidth=50)
    
    # Add data to treeview (limit to 1000 rows for performance)
    display_data = df_display.head(1000) if len(df_display) > 1000 else df_display
    for index, row in display_data.iterrows():
        tree.insert("", "end", values=list(row))
    
    # Pack everything
    tree.grid(row=0, column=0, sticky="nsew")
    v_scroll.grid(row=0, column=1, sticky="ns")
    h_scroll.grid(row=1, column=0, sticky="ew")
    
    # Configure grid weights
    frame.grid_rowconfigure(0, weight=1)
    frame.grid_columnconfigure(0, weight=1)
    
    # Add export button
    export_btn = ttk.Button(data_window, text="📥 Export This View", 
                           command=lambda: export_data(df_display), 
                           style='Accent.TButton')
    export_btn.pack(pady=10)
    
    status_bar.config(text=f"📊 Displaying {len(display_data)} records")

def export_data(data_to_export=None):
    """Export data to CSV file"""
    if data_to_export is None:
        data_to_export = df_display if df_display is not None else current_data_view
    
    if data_to_export is None or data_to_export.empty:
        messagebox.showwarning("Warning", "No data to export!")
        return
    
    filename = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        title="Export data to CSV"
    )
    
    if filename:
        try:
            data_to_export.to_csv(filename, index=False)
            messagebox.showinfo("Success", f"Data exported successfully to {filename}")
            status_bar.config(text=f"✅ Data exported to {os.path.basename(filename)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to export data: {str(e)}")
            status_bar.config(text="❌ Export failed")

def export_filtered_data():
    """Export currently filtered/search data"""
    export_data(df_display)

def show_data_summary():
    """Show comprehensive data summary"""
    global current_data_view
    
    if current_data_view is None:
        messagebox.showwarning("Warning", "Please load data first!")
        return
    
    clear_output()
    text.insert(END, "📊 COMPREHENSIVE DATA SUMMARY\n\n", 'subtitle')
    
    # Basic info
    text.insert(END, "📋 BASIC INFORMATION\n", 'subtitle')
    text.insert(END, f"• Total Records: {len(current_data_view):,}\n", 'info')
    text.insert(END, f"• Total Columns: {len(current_data_view.columns)}\n", 'info')
    text.insert(END, f"• Memory Usage: {current_data_view.memory_usage(deep=True).sum() / 1024**2:.1f} MB\n\n", 'info')
    
    # Column details
    text.insert(END, "🔍 COLUMN DETAILS\n", 'subtitle')
    for col in current_data_view.columns:
        dtype = current_data_view[col].dtype
        null_count = current_data_view[col].isnull().sum()
        unique_count = current_data_view[col].nunique()
        text.insert(END, f"• {col}: {dtype} | Null: {null_count} | Unique: {unique_count}\n", 'info')
    
    text.insert(END, "\n")
    
    # Numeric columns statistics
    numeric_cols = current_data_view.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        text.insert(END, "🔢 NUMERIC COLUMNS STATISTICS\n", 'subtitle')
        for col in numeric_cols[:8]:  # Limit to first 8 for readability
            text.insert(END, f"• {col}:\n", 'info')
            text.insert(END, f"  Mean: {current_data_view[col].mean():.2f}\n", 'data')
            text.insert(END, f"  Std: {current_data_view[col].std():.2f}\n", 'data')
            text.insert(END, f"  Min: {current_data_view[col].min():.2f}\n", 'data')
            text.insert(END, f"  Max: {current_data_view[col].max():.2f}\n", 'data')
            text.insert(END, "\n", 'data')

def update_data_preview():
    """Update the data preview section"""
    if df_display is not None:
        preview_text.delete('1.0', END)
        preview_text.insert(END, f"📋 Data Preview ({len(df_display)} records):\n\n", 'subtitle')
        
        # Show first 20 rows for preview
        preview_data = df_display.head(20)
        preview_text.insert(END, preview_data.to_string(), 'data')
        
        if len(df_display) > 20:
            preview_text.insert(END, f"\n\n... and {len(df_display) - 20} more records", 'info')
        
        # Enable/disable buttons based on data availability
        if len(df_display) > 0:
            full_data_btn.config(state=NORMAL)
            export_filtered_btn.config(state=NORMAL)
            sort_btn.config(state=NORMAL)
        else:
            full_data_btn.config(state=DISABLED)
            export_filtered_btn.config(state=DISABLED)
            sort_btn.config(state=DISABLED)

def update_stats_dashboard():
    """Update statistics dashboard"""
    if current_data_view is not None:
        stats_text.delete('1.0', END)
        stats_text.insert(END, "📊 Quick Statistics\n\n", 'subtitle')
        
        stats_text.insert(END, f"• Total Records: {len(current_data_view):,}\n", 'info')
        stats_text.insert(END, f"• Total Columns: {len(current_data_view.columns)}\n", 'info')
        stats_text.insert(END, f"• Memory Usage: {current_data_view.memory_usage(deep=True).sum() / 1024**2:.1f} MB\n\n", 'info')
        
        # Numeric columns statistics
        numeric_cols = current_data_view.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats_text.insert(END, "🔢 Numeric Columns:\n", 'subtitle')
            for col in numeric_cols[:5]:  # Show first 5 numeric columns
                stats_text.insert(END, f"• {col}: mean={current_data_view[col].mean():.2f}\n", 'info')

def clear_output():
    """Clear the main output text area"""
    text.delete('1.0', END)

def show_data_visualization():
    """Show basic data visualizations"""
    if current_data_view is None:
        messagebox.showwarning("Warning", "Please load data first!")
        return
    
    # Create visualization window
    viz_window = Toplevel(main)
    viz_window.title("Data Visualizations")
    viz_window.geometry("1000x700")
    viz_window.configure(bg=COLORS['background'])
    
    # Create figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Crop Yield Data Analysis', fontsize=16, fontweight='bold')
    
    try:
        # Plot 1: Crop distribution
        if 'Crop' in current_data_view.columns:
            top_crops = current_data_view['Crop'].value_counts().head(10)
            ax1.barh(range(len(top_crops)), top_crops.values)
            ax1.set_yticks(range(len(top_crops)))
            ax1.set_yticklabels(top_crops.index, fontsize=8)
            ax1.set_title('Top 10 Crops by Frequency')
            ax1.set_xlabel('Count')
        
        # Plot 2: Production distribution
        if 'Production' in current_data_view.columns:
            current_data_view['Production'].hist(bins=50, ax=ax2, alpha=0.7)
            ax2.set_title('Production Distribution')
            ax2.set_xlabel('Production')
            ax2.set_ylabel('Frequency')
        
        # Plot 3: Yearly trend
        if 'Crop_Year' in current_data_view.columns:
            yearly_production = current_data_view.groupby('Crop_Year')['Production'].mean()
            ax3.plot(yearly_production.index, yearly_production.values, marker='o')
            ax3.set_title('Average Production Trend')
            ax3.set_xlabel('Year')
            ax3.set_ylabel('Average Production')
        
        # Plot 4: Seasonal distribution
        if 'Season' in current_data_view.columns:
            season_counts = current_data_view['Season'].value_counts()
            ax4.pie(season_counts.values, labels=season_counts.index, autopct='%1.1f%%')
            ax4.set_title('Season Distribution')
        
        plt.tight_layout()
        
        # Embed plot in tkinter window
        canvas = FigureCanvasTkAgg(fig, master=viz_window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=BOTH, expand=True, padx=10, pady=10)
        
        # Add export button for the plot
        def export_plot():
            plot_filename = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("All files", "*.*")],
                title="Save visualization as PNG"
            )
            if plot_filename:
                fig.savefig(plot_filename, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved as {plot_filename}")
        
        export_plot_btn = ttk.Button(viz_window, text="💾 Save Plot", 
                                    command=export_plot, style='Accent.TButton')
        export_plot_btn.pack(pady=10)
        
    except Exception as e:
        messagebox.showerror("Error", f"Could not generate visualizations: {str(e)}")

def generate_yield_report():
    """Generate comprehensive yield analysis report"""
    global merged_dataset
    
    if merged_dataset is None:
        messagebox.showwarning("Warning", "No data available for report!")
        return
    
    clear_output()
    text.insert(END, "📊 GENERATING YIELD ANALYSIS REPORT\n\n", 'subtitle')
    
    try:
        # Basic statistics
        text.insert(END, "📈 YIELD STATISTICS\n", 'subtitle')
        if 'Production' in merged_dataset.columns:
            text.insert(END, f"• Average Production: {merged_dataset['Production'].mean():.0f} units\n", 'info')
            text.insert(END, f"• Total Production: {merged_dataset['Production'].sum():,} units\n", 'info')
            text.insert(END, f"• Production Std Dev: {merged_dataset['Production'].std():.0f} units\n", 'info')
        
        if 'Predicted_Production' in merged_dataset.columns:
            text.insert(END, f"• Average Predicted: {merged_dataset['Predicted_Production'].mean():.0f} units\n", 'info')
            text.insert(END, f"• Prediction Range: {merged_dataset['Predicted_Production'].min():.0f} - {merged_dataset['Predicted_Production'].max():.0f} units\n", 'info')
        
        text.insert(END, "\n")
        
        # Crop performance
        text.insert(END, "🌾 CROP PERFORMANCE ANALYSIS\n", 'subtitle')
        if 'Crop' in merged_dataset.columns and 'Production' in merged_dataset.columns:
            crop_performance = merged_dataset.groupby('Crop').agg({
                'Production': ['mean', 'sum', 'count'],
                'Area': 'mean'
            }).round(0)
            crop_performance.columns = ['Avg_Production', 'Total_Production', 'Records', 'Avg_Area']
            crop_performance['Yield_per_Area'] = (crop_performance['Avg_Production'] / crop_performance['Avg_Area']).round(2)
            
            text.insert(END, "Top performing crops by yield efficiency:\n", 'info')
            top_crops = crop_performance.nlargest(5, 'Yield_per_Area')
            for idx, (crop, row) in enumerate(top_crops.iterrows(), 1):
                text.insert(END, f"{idx}. {crop}: {row['Yield_per_Area']} units/area\n", 'data')
        
        text.insert(END, "\n")
        
        # Regional analysis
        text.insert(END, "🗺️ REGIONAL ANALYSIS\n", 'subtitle')
        if 'State_Name' in merged_dataset.columns and 'Production' in merged_dataset.columns:
            state_perf = merged_dataset.groupby('State_Name')['Production'].mean().nlargest(5).round(0)
            text.insert(END, "Top 5 states by average production:\n", 'info')
            for idx, (state, prod) in enumerate(state_perf.items(), 1):
                text.insert(END, f"{idx}. {state}: {prod:.0f} units\n", 'data')
        
        text.insert(END, "\n")
        
        # Soil analysis
        text.insert(END, "🌱 SOIL ANALYSIS\n", 'subtitle')
        if 'Soil_Type' in merged_dataset.columns:
            soil_yield = merged_dataset.groupby('Soil_Type')['Production'].mean().nlargest(5).round(0)
            text.insert(END, "Best performing soil types:\n", 'info')
            for soil, yield_val in soil_yield.items():
                text.insert(END, f"• {soil}: {yield_val:.0f} units\n", 'data')
                
        status_bar.config(text="✅ Comprehensive report generated")
                
    except Exception as e:
        text.insert(END, f"❌ Report generation error: {str(e)}\n", 'error')
        status_bar.config(text="❌ Report generation failed")

# -------------------- Enhanced GUI --------------------
main = Tk()
main.title("🌾 Advanced Crop Yield Prediction with Present Year Forecast")
main.geometry("1400x900")
main.configure(bg=COLORS['background'])

# Apply modern styling
apply_modern_style()

# Main container with modern layout
main_container = ttk.Frame(main)
main_container.pack(fill=BOTH, expand=True, padx=20, pady=20)

# Header Section
header_frame = ttk.Frame(main_container)
header_frame.pack(fill=X, pady=(0, 20))

title_label = ttk.Label(header_frame, 
                       text="🌾 Advanced Crop Yield Prediction with Present Year Forecast", 
                       style='Title.TLabel')
title_label.pack()

subtitle_label = ttk.Label(header_frame, 
                          text="Machine Learning Powered Agricultural Analytics Platform", 
                          style='Subtitle.TLabel')
subtitle_label.pack()

# Control Panel
control_frame = ttk.Frame(main_container)
control_frame.pack(fill=X, pady=10)

# Search and Filter Section
search_frame = ttk.Frame(control_frame)
search_frame.pack(fill=X, pady=5)

ttk.Label(search_frame, text="🔍 Search Data:", style='Subtitle.TLabel').pack(side=LEFT, padx=5)
search_entry = ttk.Entry(search_frame, width=40, font=('Arial', 10))
search_entry.pack(side=LEFT, padx=5)
search_btn = ttk.Button(search_frame, text="Search", command=search_data, style='Secondary.TButton')
search_btn.pack(side=LEFT, padx=5)
clear_search_btn = ttk.Button(search_frame, text="Clear", command=lambda: [search_entry.delete(0, END), search_data()], style='Secondary.TButton')
clear_search_btn.pack(side=LEFT, padx=5)

# Action Buttons
button_frame = ttk.Frame(control_frame)
button_frame.pack(fill=X, pady=10)

# Row 1 buttons
row1_frame = ttk.Frame(button_frame)
row1_frame.pack(fill=X, pady=5)

upload_btn = ttk.Button(row1_frame, text="📁 Upload Dataset", command=upload, style='Primary.TButton')
upload_btn.pack(side=LEFT, padx=5)

merge_btn = ttk.Button(row1_frame, text="🔄 Merge Datasets", command=enhanced_merge_datasets, style='Primary.TButton')
merge_btn.pack(side=LEFT, padx=5)

preprocess_btn = ttk.Button(row1_frame, text="⚙️ Preprocess Data", command=preprocess, style='Primary.TButton')
preprocess_btn.pack(side=LEFT, padx=5)

train_btn = ttk.Button(row1_frame, text="🤖 Train Model", command=train_model, style='Accent.TButton')
train_btn.pack(side=LEFT, padx=5)

predict_btn = ttk.Button(row1_frame, text="🎯 Predict Yield", command=predict_yield, style='Accent.TButton')
predict_btn.pack(side=LEFT, padx=5)

# Row 2 buttons
row2_frame = ttk.Frame(button_frame)
row2_frame.pack(fill=X, pady=5)

present_year_btn = ttk.Button(row2_frame, text="📅 Predict Present Year", command=predict_present_year, style='Accent.TButton')
present_year_btn.pack(side=LEFT, padx=5)

enhanced_viz_btn = ttk.Button(row2_frame, text="📊 Enhanced Visualizations", command=enhanced_visualization, style='Secondary.TButton')
enhanced_viz_btn.pack(side=LEFT, padx=5)

viz_btn = ttk.Button(row2_frame, text="📈 Basic Visualizations", command=show_data_visualization, style='Secondary.TButton')
viz_btn.pack(side=LEFT, padx=5)

report_btn = ttk.Button(row2_frame, text="📋 Generate Report", command=generate_yield_report, style='Secondary.TButton')
report_btn.pack(side=LEFT, padx=5)

# Content Area
content_frame = ttk.Frame(main_container)
content_frame.pack(fill=BOTH, expand=True, pady=10)

# Left Panel - Output and Data Preview
left_frame = ttk.Frame(content_frame)
left_frame.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 10))

# Main Output Text
output_label = ttk.Label(left_frame, text="📋 Processing Output", style='Subtitle.TLabel')
output_label.pack(anchor=W)

text_frame = ttk.Frame(left_frame)
text_frame.pack(fill=BOTH, expand=True, pady=5)

text = Text(text_frame, height=20, width=80, font=('Consolas', 9), wrap=WORD, bg='white', relief='solid', bd=1)
text_scrollbar = ttk.Scrollbar(text_frame, orient=VERTICAL, command=text.yview)
text.configure(yscrollcommand=text_scrollbar.set)

text.pack(side=LEFT, fill=BOTH, expand=True)
text_scrollbar.pack(side=RIGHT, fill=Y)

# Configure text tags for styling
text.tag_configure('success', foreground=COLORS['success'], font=('Consolas', 9, 'bold'))
text.tag_configure('error', foreground=COLORS['danger'], font=('Consolas', 9, 'bold'))
text.tag_configure('warning', foreground=COLORS['warning'], font=('Consolas', 9))
text.tag_configure('info', foreground=COLORS['info'], font=('Consolas', 9))
text.tag_configure('subtitle', foreground=COLORS['primary'], font=('Consolas', 10, 'bold'))
text.tag_configure('data', foreground=COLORS['text'], font=('Consolas', 8))

# Data Preview with controls
preview_controls_frame = ttk.Frame(left_frame)
preview_controls_frame.pack(fill=X, pady=(10, 5))

preview_label = ttk.Label(preview_controls_frame, text="👀 Data Preview", style='Subtitle.TLabel')
preview_label.pack(side=LEFT)

# Data control buttons
full_data_btn = ttk.Button(preview_controls_frame, text="📊 View Full Data", 
                          command=show_full_data, style='Secondary.TButton')
full_data_btn.pack(side=RIGHT, padx=5)

sort_btn = ttk.Button(preview_controls_frame, text="🔽 Sort Data", 
                     command=sort_data, style='Secondary.TButton')
sort_btn.pack(side=RIGHT, padx=5)

export_filtered_btn = ttk.Button(preview_controls_frame, text="📥 Export Filtered", 
                                command=export_filtered_data, style='Secondary.TButton')
export_filtered_btn.pack(side=RIGHT, padx=5)

preview_frame = ttk.Frame(left_frame)
preview_frame.pack(fill=BOTH, expand=False, pady=5)

preview_text = Text(preview_frame, height=8, width=80, font=('Consolas', 8), wrap=NONE, bg='white', relief='solid', bd=1)
preview_scrollbar = ttk.Scrollbar(preview_frame, orient=VERTICAL, command=preview_text.yview)
preview_text.configure(yscrollcommand=preview_scrollbar.set)

preview_text.pack(side=LEFT, fill=BOTH, expand=True)
preview_scrollbar.pack(side=RIGHT, fill=Y)

preview_text.tag_configure('subtitle', foreground=COLORS['primary'], font=('Consolas', 9, 'bold'))
preview_text.tag_configure('info', foreground=COLORS['info'], font=('Consolas', 8))
preview_text.tag_configure('data', foreground=COLORS['text'], font=('Consolas', 7))

# Right Panel - Statistics and Quick Actions
right_frame = ttk.Frame(content_frame)
right_frame.pack(side=RIGHT, fill=BOTH, expand=False, padx=(10, 0))

# Statistics Dashboard
stats_label = ttk.Label(right_frame, text="📊 Statistics Dashboard", style='Subtitle.TLabel')
stats_label.pack(anchor=W, pady=(0, 5))

stats_frame = ttk.Frame(right_frame, relief='solid', borderwidth=1)
stats_frame.pack(fill=BOTH, expand=True, pady=5)

stats_text = Text(stats_frame, height=15, width=35, font=('Arial', 9), wrap=WORD, bg='white')
stats_text.pack(fill=BOTH, expand=True, padx=5, pady=5)

stats_text.tag_configure('subtitle', foreground=COLORS['primary'], font=('Arial', 10, 'bold'))
stats_text.tag_configure('info', foreground=COLORS['text'], font=('Arial', 9))

# Quick Actions
actions_label = ttk.Label(right_frame, text="⚡ Quick Actions", style='Subtitle.TLabel')
actions_label.pack(anchor=W, pady=(10, 5))

actions_frame = ttk.Frame(right_frame)
actions_frame.pack(fill=X, pady=5)

# Working quick action buttons
summary_btn = ttk.Button(actions_frame, text="📈 View Data Summary", 
                        command=show_data_summary, style='Secondary.TButton')
summary_btn.pack(fill=X, pady=2)

export_all_btn = ttk.Button(actions_frame, text="💾 Export All Data", 
                           command=export_data, style='Secondary.TButton')
export_all_btn.pack(fill=X, pady=2)

# Status Bar
status_bar = ttk.Label(main, text="🚀 Ready - Upload datasets to begin analysis", 
                      relief='sunken', anchor=W)
status_bar.pack(side=BOTTOM, fill=X)

# Initialize with welcome message
clear_output()
text.insert(END, "🌾 Welcome to Advanced Crop Yield Prediction System\n\n", 'subtitle')
text.insert(END, "This system helps predict crop yields using machine learning algorithms\n", 'info')
text.insert(END, "with integrated rainfall and soil data for improved accuracy.\n\n", 'info')
text.insert(END, "📋 Enhanced Features:\n", 'subtitle')
text.insert(END, "• Historical data prediction & export\n", 'info')
text.insert(END, "• Present year forecasting\n", 'info')
text.insert(END, "• Enhanced visualizations\n", 'info')
text.insert(END, "• Auto-export of results\n\n", 'info')
text.insert(END, "🔍 Use the search feature to filter and explore your data\n", 'info')

# Initialize data preview and disable buttons initially
preview_text.insert(END, "Data preview will appear here after loading datasets...", 'info')
stats_text.insert(END, "Statistics will appear here after loading data...", 'info')

# Initially disable data control buttons
full_data_btn.config(state=DISABLED)
export_filtered_btn.config(state=DISABLED)
sort_btn.config(state=DISABLED)

# Bind Enter key to search
main.bind('<Return>', lambda event: search_data())

main.mainloop()