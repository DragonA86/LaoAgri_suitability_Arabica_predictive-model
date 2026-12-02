import pandas as pd
import streamlit as st
from components.header import header,tr
from components.cards import metrics,format_metric
from components.charts import map_figure,distribution_chart
from services.data_loader import CLASSES,diagnostic

def render(df,score,meta,lao):
    header(tr(lao,'National Overview','ພາບລວມລະດັບຊາດ'),'Arabica Land Suitability Explorer · Lao PDR · ~928 m grid',lao)
    n=len(df); good=df.display_band.isin(['Good','Very Good'])
    metrics([(tr(lao,'Total grid cells','ຈຳນວນ Grid Cells'),f'{n:,}','Dataset V2'),(tr(lao,'Mean suitability index','ຄະແນນສະເລ່ຍ'),f'{df[score].mean():.1f}/100','V3 screening index'),('Good + Very Good',f'{good.mean()*100:.1f}%',f'{good.sum():,} cells · Score ≥ 70'),('Selected model',meta.get('model_name','Unknown'),'Spatial CV')])
    left,right=st.columns([7,5])
    with left:
        with st.container(border=True):
            st.subheader('National Spatial Overview')
            st.plotly_chart(map_figure(df,score,14000,42,500),use_container_width=True)
            st.caption('Sampled grid cells for responsiveness; not field observations.')
    with right:
        with st.container(border=True):
            st.subheader('Suitability Distribution')
            counts=df.display_band.value_counts().reindex(CLASSES,fill_value=0)
            dist=pd.DataFrame({'Class':counts.index,'Grid cells':counts.values,'Percent':counts.values/n*100})
            st.plotly_chart(distribution_chart(dist),use_container_width=True)
            st.dataframe(dist,hide_index=True,use_container_width=True,column_config={'Percent':st.column_config.NumberColumn(format='%.2f%%')})
    left,right=st.columns([5,7])
    with left:
        with st.container(border=True):
            st.subheader('Model validation')
            m=meta.get('heldout_spatial_test_metrics',{})
            for label,key,d in [('Spatial test RMSE','RMSE_points',3),('Spatial test MAE','MAE_points',3),('Spatial test R²','R2',4)]: st.metric(label,format_metric(m.get(key),d))
            st.caption(f"Held-out cells: {m.get('test_rows','Unavailable')} · Blocks: {m.get('test_blocks','Unavailable')} · Rule emulation only")
    with right:
        with st.container(border=True):
            st.subheader('Spatial CV Model Benchmark')
            cv=diagnostic('model_comparison_spatial_cv.csv')
            if cv.empty: st.info('Benchmark artifact unavailable.')
            else: st.dataframe(cv[['model','Mean_RMSE','Mean_MAE','Mean_R2']].style.format({'Mean_RMSE':'{:.3f}','Mean_MAE':'{:.3f}','Mean_R2':'{:.4f}'}),hide_index=True,use_container_width=True)
            st.caption('Selected by mean spatial CV RMSE; XGBoost and HistGradientBoosting were close in the documented V3 benchmark.')
