from pathlib import Path
import json
import pandas as pd
import streamlit as st
import joblib
ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = ROOT / 'data/processed/LaoAgri_Arabica_Suitability_Predictions_V3.csv.gz'
MODEL_PATH = ROOT / 'models/laoagri_best_model_v3.joblib'
META_PATH = ROOT / 'outputs/model_metadata.json'
CLASSES = ['Low', 'Fair', 'Good', 'Very Good']
BINS = [0, 50, 70, 85, 100.000001]

def classify(scores):
    return pd.cut(scores, bins=BINS, labels=CLASSES, right=False, include_lowest=True).astype(str)

@st.cache_data(show_spinner='Loading national grid predictions…')
def load_predictions(path, modified):
    df = pd.read_csv(path)
    score = 'ml_predicted_suitability' if 'ml_predicted_suitability' in df else 'target_y'
    df['display_band'] = classify(df[score])
    return df, score

@st.cache_resource(show_spinner='Loading trained model…')
def load_bundle(path, modified):
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def load_metadata(path, modified):
    return json.loads(Path(path).read_text(encoding='utf-8'))

@st.cache_data(show_spinner=False)
def _read_csv(path, modified):
    return pd.read_csv(path)

def diagnostic(filename):
    p = ROOT / 'outputs' / filename
    return _read_csv(str(p), p.stat().st_mtime) if p.is_file() else pd.DataFrame()

def get_context():
    missing = [str(p.relative_to(ROOT)) for p in (PRED_PATH, MODEL_PATH, META_PATH) if not p.is_file()]
    if missing:
        st.error('Missing required project artifacts: ' + ', '.join(missing))
        st.info('Apply this UI update over the existing LaoAgri repository, including its model and prediction files.')
        st.stop()
    df, score = load_predictions(str(PRED_PATH), PRED_PATH.stat().st_mtime)
    meta = load_metadata(str(META_PATH), META_PATH.stat().st_mtime)
    return df, score, meta
