import streamlit as st
from components.header import header,tr
from components.charts import map_figure,COLORS
from services.data_loader import CLASSES

def render(df,score,meta,lao):
    header(tr(lao,'Suitability Map','ແຜນທີ່ຄວາມເໝາະສົມ'),'Spatial explorer · Arabica · Lao PDR',lao)
    a,b,c=st.columns(3)
    selected=a.multiselect('Suitability class',CLASSES,default=['Good','Very Good'])
    minimum=b.slider('Minimum index',0,100,0)
    limit=c.select_slider('Map detail (sample cells)',options=[3000,8000,15000,25000],value=8000)
    filtered=df[df.display_band.isin(selected)&(df[score]>=minimum)]
    st.caption(f'{len(filtered):,} matching cells of {len(df):,}')
    st.caption('Low: 0–<50 · Fair: 50–<70 · Good: 70–<85 · Very Good: 85–100')
    if filtered.empty:
        st.warning('No grid cells match the current filters.'); return
    with st.container(border=True):
        st.plotly_chart(map_figure(filtered,score,limit,7,640),use_container_width=True)
        st.caption(f'Map displays up to {limit:,} sampled matching cells; download includes all matching cells.')
    cols=['grid_id','lon','lat',score,'display_band','elevation_m','temperature_c','rainfall_mm_year','soil_ph','slope_pct']
    st.subheader('Filtered grid cells')
    st.dataframe(filtered[cols].head(500),hide_index=True,use_container_width=True)
    st.download_button('Download filtered CSV',filtered[cols].to_csv(index=False).encode('utf-8'),'LaoAgri_filtered_suitability_cells.csv','text/csv')
