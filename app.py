import os
import sys

import joblib
import numpy as np
import pandas as pd
from flask import Flask, redirect, render_template, request, url_for

app = Flask(__name__)

# Load the saved model and preprocessing objects
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_crop_yield_model.pkl")

try:
    # Compatibility fix for models saved with scikit-learn 1.7.x when loaded in 1.8+/1.9+
    if "_loss" not in sys.modules:
        try:
            import sklearn._loss._loss as _sklearn_loss

            sys.modules["_loss"] = _sklearn_loss
        except ImportError:
            pass

    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    encoder = artifact["encoder"]
    scaler = artifact["scaler"]
    num_cols = artifact["num_cols"]
    cat_cols = artifact["cat_cols"]
    feature_columns = artifact["feature_columns"]
    target = artifact["target"]
    artifact_error = None

    # Get dropdown choices from the encoder used during training
    category_maps = {
        col: {str(value): value for value in categories}
        for col, categories in zip(cat_cols, encoder.categories_)
    }
    dropdown_options = {
        col: list(category_maps[col].keys()) for col in cat_cols
    }

except Exception as error:
    artifact = None
    artifact_error = f"Could not load the model file: {error}"
    dropdown_options = {}
    category_maps = {}


def show_page(form_values=None, prediction=None, errors=None):
    """Display the form and any prediction or validation messages."""
    return render_template(
        "index.html",
        dropdown_options=dropdown_options,
        form_values=form_values or {},
        prediction=prediction,
        errors=errors or [],
        artifact_error=artifact_error,
        model_ready=artifact is not None,
        model_name=type(model).__name__ if artifact is not None else "Not Loaded",
        target_name=target if artifact is not None else "Crop Yield",
        feature_count=len(feature_columns) if artifact is not None else None,
    )


@app.route("/")
def home():
    return show_page()


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return redirect(url_for("home"))

    if artifact is None:
        return show_page(
            form_values=request.form.to_dict(),
            errors=[artifact_error or "Model is not available."]
        ), 503

    form_values = request.form.to_dict()
    input_values = {}
    errors = []

    # Read and validate numerical inputs
    for col in num_cols:
        value = form_values.get(col, "").strip()

        if not value:
            errors.append(f"{col} is required.")
            continue

        try:
            number = float(value)
            if not np.isfinite(number):
                raise ValueError
            input_values[col] = number
        except ValueError:
            errors.append(f"Enter a valid number for {col}.")

    # Read and validate categorical inputs
    for col in cat_cols:
        value = form_values.get(col, "").strip()

        if value not in category_maps[col]:
            errors.append(f"Please select a valid {col}.")
        else:
            input_values[col] = category_maps[col][value]

    if errors:
        return show_page(form_values=form_values, errors=errors), 400

    try:
        # Build DataFrame with original feature names
        raw_df = pd.DataFrame([input_values], columns=num_cols + cat_cols)

        # Apply saved scaler and encoder (never refit)
        scaled_values = scaler.transform(raw_df[num_cols])
        scaled_df = pd.DataFrame(scaled_values, columns=num_cols, index=raw_df.index)

        encoded_values = encoder.transform(raw_df[cat_cols])
        if hasattr(encoded_values, "toarray"):
            encoded_values = encoded_values.toarray()
        encoded_cols = list(encoder.get_feature_names_out(cat_cols))
        encoded_df = pd.DataFrame(encoded_values, columns=encoded_cols, index=raw_df.index)

        # Combine and match the exact training feature order
        combined_df = pd.concat([scaled_df, encoded_df], axis=1)
        final_df = combined_df[feature_columns]

        # Predict crop yield in tonnes per hectare
        predicted_yield = round(float(model.predict(final_df)[0]), 2)
        return show_page(form_values=form_values, prediction=predicted_yield)

    except Exception as error:
        return show_page(
            form_values=form_values,
            errors=[f"Prediction failed: {error}"],
        ), 500


if __name__ == "__main__":
    app.run(debug=True)