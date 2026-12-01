# NutriScan

**A clearer first step in understanding crop health.**

NutriScan is a Streamlit application that screens a crop photo for visual signs
associated with common nutrient deficiencies. Upload a leaf image or take a
photo, review the model's classification, and use the field guide to inform
further checks.

> **Important:** NutriScan provides an initial visual screening, not an
> agronomic diagnosis. Similar symptoms can have different causes. Confirm
> suspected deficiencies with soil or plant testing and local agricultural
> expertise before making treatment decisions.

## What it does

- Accepts PNG and JPEG images, or a photo captured from a supported camera.
- Converts the image to RGB and resizes it to the model's 224 × 224 input.
- Classifies the image into one of four categories:
  - Healthy plant
  - Nitrogen deficiency
  - Phosphorus deficiency
  - Potassium deficiency
- Includes a field guide with educational notes for each category.
- Caches the loaded model to reduce repeated setup during a session.

## Get started

### Requirements

- Python with the packages listed in [`requirements.txt`](requirements.txt)
- The trained model file, `weights.hdf5`, in the project root

### Install and run

From the project directory, create and activate a virtual environment, then
install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the application from the project directory:

```powershell
streamlit run app.py
```

Streamlit will print the local URL to open in your browser.

## Use NutriScan

1. Open **Diagnose** from the navigation.
2. Choose **Upload a photo** or **Use camera**.
3. Select a clear, well-lit image focused on the plant leaf.
4. Review the preview and select **Analyze crop**.
5. Review the screening result and consult the **Field guide** for general
   information.

For best results, use a sharp, well-lit photo with the leaf clearly visible.
The model returns one of its four trained categories; it does not provide a
confidence score.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, image preprocessing, and model inference |
| `weights.hdf5` | Trained Keras model used for classification |
| `ig.jpg` | Overview-page crop image |
| `.streamlit/config.toml` | Application theme settings |
| `requirements.txt` | Python dependencies |
