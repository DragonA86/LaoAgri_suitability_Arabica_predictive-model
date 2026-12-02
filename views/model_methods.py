import pandas as pd
import plotly.express as px
import streamlit as st
from components.header import header,tr
from components.charts import dark
from services.data_loader import diagnostic
from services.model_service import WEIGHTS

def render(df,score,meta,lao):
    header(tr(lao,'Model & Methods','ແບບຈຳລອງ ແລະ ວິທີການ'),'Scientific transparency · Rule emulation',lao)
    st.metric('Selected model',meta.get('model_name','Unknown'))
    st.caption('5-fold spatial GroupKFold · 0.5° × 0.5° blocks · Lowest mean spatial CV RMSE')
    with st.container(border=True):
        st.subheader('Model benchmarking')
        cv=diagnostic('model_comparison_spatial_cv.csv')
        if cv.empty: st.info('Benchmark artifact unavailable.')
        else:
            st.plotly_chart(dark(px.bar(cv.sort_values('Mean_RMSE'),x='model',y='Mean_RMSE',error_y='SD_RMSE',color_discrete_sequence=['#34D399'])),use_container_width=True)
            st.dataframe(cv,hide_index=True,use_container_width=True)
            x=cv[cv.model=='XGBoost']; h=cv[cv.model=='HistGradientBoosting']
            if not x.empty and not h.empty: st.info(f'XGBoost RMSE advantage: {h.iloc[0].Mean_RMSE-x.iloc[0].Mean_RMSE:.3f} points. Model selection is close, not decisive.')
        st.subheader('Held-out spatial test')
        st.dataframe(pd.DataFrame([meta.get('heldout_spatial_test_metrics',{})]),hide_index=True,use_container_width=True)
    with st.container(border=True):
        st.subheader('Predictor multicollinearity (VIF)')
        vif=diagnostic('vif_diagnostic.csv')
        if vif.empty: st.info('VIF artifact unavailable.')
        else:
            fig=px.bar(vif.sort_values('VIF'),x='VIF',y='feature',orientation='h',color_discrete_sequence=['#34D399'])
            fig.add_vline(x=5,line_dash='dash',line_color='#EABF65',annotation_text='VIF 5'); fig.add_vline(x=10,line_dash='dot',line_color='#EF7070',annotation_text='VIF 10')
            st.plotly_chart(dark(fig),use_container_width=True); st.dataframe(vif,hide_index=True,use_container_width=True)
        st.caption('VIF diagnoses predictor redundancy, not agronomic weights.')
    with st.container(border=True):
        st.subheader('Permutation feature importance')
        imp=diagnostic('permutation_feature_importance.csv')
        if imp.empty: st.info('Feature importance artifact unavailable.')
        else: st.plotly_chart(dark(px.bar(imp.sort_values('importance_mean'),x='importance_mean',y='feature',error_x='importance_std',orientation='h',color_discrete_sequence=['#34D399'])),use_container_width=True)
        st.caption('Contribution to reproducing the pseudo-target, not causal agronomic importance.')
        st.subheader('V3 scoring weights')
        w=pd.DataFrame({'Factor':list(WEIGHTS),'Weight (%)':list(WEIGHTS.values())})
        st.plotly_chart(dark(px.bar(w.sort_values('Weight (%)'),x='Weight (%)',y='Factor',orientation='h',color_discrete_sequence=['#34D399'])),use_container_width=True)
    with st.expander('Research limitations and assumptions',expanded=True):
        st.markdown('''- The target is computed from environmental predictors; metrics measure rule emulation, not independently validated suitability.
- FAO GAUL 2024 defines the boundary, not the weights.
- Weights and curve anchors are project assumptions informed by agronomic literature.
- Temperature and elevation remain collinear despite a combined 40% index weight.
- WorldClim climate normals cover 1970–2000.
- The ~928 m grid supports regional screening, not farm-plot selection.''')
