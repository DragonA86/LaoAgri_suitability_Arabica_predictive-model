import numpy as np
import pandas as pd
from src.scoring import MODEL_FEATURES, WEIGHTS, score_single_site
from services.data_loader import MODEL_PATH, load_bundle, classify

def bundle():
    return load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

def predict_site(payload):
    b = bundle()
    rule_score, components, rule_band = score_single_site(payload, b['scoring_reference'])
    aspect_rad = np.deg2rad(payload['aspect_deg'])
    defined = payload['aspect_is_defined']
    row = {k: payload[k] for k in ('elevation_m','temperature_c','rainfall_mm_year','soil_ph','slope_pct','bio14_driest_month_mm','bio15_seasonality_cv','soc_0_30cm_g_kg')}
    row.update(aspect_sin=float(np.sin(aspect_rad)) if defined else 0.0, aspect_cos=float(np.cos(aspect_rad)) if defined else 0.0, aspect_is_defined=int(defined))
    site_row = pd.DataFrame([row], columns=MODEL_FEATURES).astype('float32')
    model_score = float(np.clip(b['model'].predict(site_row)[0], 0, 100))
    return rule_score, rule_band, model_score, str(classify([model_score])[0]), components
