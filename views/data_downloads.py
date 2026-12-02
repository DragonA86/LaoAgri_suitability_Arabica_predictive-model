import streamlit as st
from components.header import header,tr
from services.data_loader import ROOT,PRED_PATH

def render(df,score,meta,lao):
    header(tr(lao,'Data & Downloads','ຂໍ້ມູນ ແລະ ດາວໂຫຼດ'),'Research artifacts · Dataset V2 · Model V3',lao)
    st.caption(f'{len(df):,} grid cells · ~928 m · FAO GAUL 2024 · WorldClim 2.1 · Copernicus DEM · SoilGrids 2.0')
    st.subheader('National prediction preview')
    cols=[c for c in ['grid_id','lon','lat','target_y','ml_predicted_suitability','display_band'] if c in df]
    st.dataframe(df[cols].head(30),hide_index=True,use_container_width=True)
    st.subheader('Research data catalog')
    files=[(PRED_PATH,'National prediction layer','CSV.GZ','application/gzip'),*((ROOT/'outputs'/f,label,fmt,mime) for f,label,fmt,mime in [('model_comparison_spatial_cv.csv','Spatial CV model comparison','CSV','text/csv'),('heldout_spatial_test_metrics.csv','Held-out test metrics','CSV','text/csv'),('vif_diagnostic.csv','VIF diagnostics','CSV','text/csv'),('permutation_feature_importance.csv','Permutation feature importance','CSV','text/csv'),('model_metadata.json','Model metadata','JSON','application/json')])]
    for path,label,fmt,mime in files:
        with st.container(border=True):
            a,b=st.columns([3,1]); a.markdown(f'**{label}**'); a.caption(f'{fmt} · {path.name}')
            if path.is_file(): b.download_button('Download',path.read_bytes(),path.name,mime,key=f'dl_{path.name}')
            else: b.caption('Unavailable')
