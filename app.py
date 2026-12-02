import streamlit as st
from pathlib import Path
st.set_page_config(page_title='LaoAgri | Arabica Suitability',page_icon='🌱',layout='wide',initial_sidebar_state='auto')
from services.data_loader import get_context
from components.sidebar import sidebar
from components.header import footer
from views import overview, suitability_map, site_simulator, model_methods, data_downloads
ROOT = Path(__file__).resolve().parent
st.markdown('<style>'+ (ROOT/'assets/styles.css').read_text(encoding='utf-8') +'</style>', unsafe_allow_html=True)
df, score, meta = get_context()
page, lao = sidebar(meta,len(df))
{'overview':overview,'map':suitability_map,'site':site_simulator,'methods':model_methods,'data':data_downloads}[page].render(df,score,meta,lao)
footer()
