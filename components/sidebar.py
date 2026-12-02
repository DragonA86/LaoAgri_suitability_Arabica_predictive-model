import streamlit as st
from services.data_loader import ROOT
PAGES = {'overview':('Overview','ພາບລວມ'), 'map':('Suitability Map','ແຜນທີ່ຄວາມເໝາະສົມ'), 'site':('Site Simulator','ຈຳລອງພື້ນທີ່'), 'methods':('Model & Methods','ແບບຈຳລອງ ແລະ ວິທີການ'), 'data':('Data & Downloads','ຂໍ້ມູນ ແລະ ດາວໂຫຼດ')}

def sidebar(meta, n):
    with st.sidebar:
        st.image(str(ROOT/'assets/logo.svg'), width=48)
        st.markdown('### LaoAgri')
        st.caption('Geospatial Intelligence')
        lang = st.radio('Language / ພາສາ', ['ລາວ','English'], horizontal=True, key='language')
        lao = lang == 'ລາວ'
        page = st.radio('ເມນູ' if lao else 'Workspace', list(PAGES), format_func=lambda p: PAGES[p][int(lao)], key='navigation')
        st.divider()
        st.caption(f'Dataset V2 · {n:,} grid cells')
        st.caption(f"Model V3 · {meta.get('model_name','Unknown')}")
        st.caption('Research prototype')
    return page, lao
