# CropYield AI — Crop Yield Prediction Web Application

A Flask web application that predicts agricultural crop yield in **tonnes per hectare (`ton/ha`)** using a pre-trained Scikit-learn regression model (`GradientBoostingRegressor`) and saved preprocessing transformers (`StandardScaler` and `OneHotEncoder`) stored in `best_crop_yield_model.pkl`.

## Project Structure

```text
├── app.py                      # Flask backend, validation, preprocessing & prediction
├── best_crop_yield_model.pkl   # Saved model, encoder, scaler, and feature metadata
├── requirements.txt            # Python dependencies
├── README.md                   # Setup and run guide
├── templates/
│   └── index.html              # Responsive AgriTech dashboard UI
└── static/
    └── style.css               # Custom CSS3 styles
```

## Setup & Installation

1. Clone or open the project directory.
2. Create and activate a virtual environment (`.venv`):

```bash
python -m venv .venv
```

- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Ensure `best_crop_yield_model.pkl` is placed in the root directory alongside `app.py`, then start the Flask server:

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

## Testing a Sample Prediction

On the web form, enter the following sample values and click **Predict Crop Yield**:

- **Soil & Nutrient Information:**
  - `N`: `90` | `P`: `42` | `K`: `43`
  - `Soil_pH`: `6.5` | `Soil_Moisture`: `35.0` | `Organic_Carbon`: `1.2` | `Altitude`: `250`
- **Weather & Climate Information:**
  - `Temperature`: `26.4` | `Humidity`: `72.0` | `Rainfall`: `210.5` | `Sunlight_Hours`: `7.5` | `Wind_Speed`: `12.0`
- **Farming & Agricultural Information:**
  - `Fertilizer_Used`: `120.0` | `Pesticide_Used`: `4.5`
  - `Soil_Type`: `Loamy` | `Region`: `North` | `Season`: `Kharif` | `Crop_Type`: `Rice` | `Irrigation_Type`: `Drip`
