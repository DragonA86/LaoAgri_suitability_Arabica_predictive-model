import pandas as pd
import streamlit as st
import plotly.express as px
from components.header import header,tr
from components.charts import dark
from services.model_service import predict_site, WEIGHTS

def render(df,score,meta,lao):
    header(tr(lao,'Site Simulator','ຈຳລອງພື້ນທີ່'),'Compare V3 rule index and ML estimate',lao)
    left,right=st.columns([1,1])
    with left:
        with st.form('site_simulator'):
            st.subheader('Environmental inputs')
            def num(key,label,lo,hi,step,fmt=None):
                kwargs={'format':fmt} if fmt else {}
                return st.number_input(label,float(lo),float(hi),float(df[key].median()),step=float(step),**kwargs)
            st.markdown('**Climate**')
            payload={'temperature_c':num('temperature_c','Annual mean temperature (°C)',0,40,.1),'rainfall_mm_year':num('rainfall_mm_year','Annual rainfall (mm)',0,6000,25),'bio14_driest_month_mm':num('bio14_driest_month_mm','BIO14 — driest month (mm)',0,500,1),'bio15_seasonality_cv':num('bio15_seasonality_cv','BIO15 — seasonality CV',0,300,1)}
            st.markdown('**Topography**')
            payload.update(elevation_m=num('elevation_m','Elevation (m)',0,3500,10),slope_pct=num('slope_pct','Slope (%)',0,200,1),aspect_deg=st.number_input('Aspect (degrees)',0.,359.9,180.,step=5.),aspect_is_defined=st.checkbox('Aspect is defined (non-flat terrain)',True))
            st.markdown('**Soil properties**')
            payload.update(soil_ph=num('soil_ph','Soil pH (H₂O)',3,9,.05,'%.2f'),soc_0_30cm_g_kg=num('soc_0_30cm_g_kg','SOC 0–30 cm (g/kg)',0,300,.5))
            submitted=st.form_submit_button('Calculate suitability estimate',type='primary',use_container_width=True)
    with right:
        with st.container(border=True):
            st.subheader('Suitability results')
            if submitted:
                st.session_state.pop('site_result',None)
                try:
                    with st.spinner('Calculating…'): st.session_state['site_result']=(payload.copy(),predict_site(payload))
                except Exception as exc: st.error(f'Prediction failed: {exc}')
            previous=st.session_state.get('site_result')
            if previous is None: st.info('Enter environmental conditions and calculate to view the two index estimates.'); return
            prior,result=previous
            if prior!=payload: st.caption('Showing last submitted conditions. Calculate again to update.')
            rule,rb,ml,mb,components=result
            a,b=st.columns(2); a.metric('V3 rule index',f'{rule:.1f}/100'); a.caption(rb); b.metric('ML estimate',f'{ml:.1f}/100'); b.caption(mb)
            st.metric('Absolute difference',f'{abs(ml-rule):.2f} points')
            st.info('Agreement measures rule emulation, not real-world Arabica crop performance.')
            comp=pd.DataFrame({'Factor':list(components),'Component score':list(components.values()),'Weight (%)':[WEIGHTS[k] for k in components]})
            fig=px.bar(comp.sort_values('Component score'),x='Component score',y='Factor',orientation='h',hover_data=['Weight (%)'],color_discrete_sequence=['#34D399'],range_x=[0,100])
            st.plotly_chart(dark(fig,390),use_container_width=True)
