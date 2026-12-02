import plotly.graph_objects as go
import plotly.express as px
import numpy as np
from services.data_loader import CLASSES
COLORS = dict(zip(CLASSES, ['#D96B52','#EABF65','#86EFAC','#34D399']))
SCALE = [[0,COLORS['Low']],[.5,COLORS['Low']],[.5,COLORS['Fair']],[.7,COLORS['Fair']],[.7,COLORS['Good']],[.85,COLORS['Good']],[.85,COLORS['Very Good']],[1,COLORS['Very Good']]]

def dark(fig, height=None):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#111114',plot_bgcolor='#111114',font=dict(color='#F4F4F5',family='Inter, Noto Sans Lao, sans-serif'),margin=dict(l=12,r=12,t=24,b=12))
    if height: fig.update_layout(height=height)
    fig.update_xaxes(gridcolor='#27272A'); fig.update_yaxes(gridcolor='#27272A')
    return fig

def map_figure(df, score, limit=8000, seed=7, height=600):
    sample = df.sample(min(limit,len(df)),random_state=seed)
    custom = np.column_stack([sample[score],sample['display_band'],sample['elevation_m'],sample['temperature_c']])
    fig = go.Figure(go.Scattergeo(lon=sample.lon,lat=sample.lat,text=sample.grid_id,mode='markers',customdata=custom,marker=dict(size=4,color=sample[score],colorscale=SCALE,cmin=0,cmax=100,opacity=.78,colorbar=dict(title='Index',tickvals=[0,50,70,85,100])),hovertemplate='Grid: %{text}<br>Index: %{customdata[0]}<br>Class: %{customdata[1]}<br>Elevation: %{customdata[2]} m<br>Temperature: %{customdata[3]} °C<extra></extra>'))
    fig.update_geos(lonaxis_range=[100,108.5],lataxis_range=[13.5,23],showcountries=True,showland=True,landcolor='#1A1A1F',countrycolor='#52525B',showocean=True,oceancolor='#000000',bgcolor='#000000',projection_type='mercator')
    return dark(fig,height)

def distribution_chart(df):
    fig = px.bar(df,x='Percent',y='Class',orientation='h',color='Class',color_discrete_map=COLORS,category_orders={'Class':CLASSES},text_auto='.1f')
    fig.update_layout(showlegend=False,xaxis_title='Share (%)',yaxis_title=None)
    return dark(fig,280)
