import streamlit as st
from html import escape

def tr(lao, en, lo):
    return lo if lao else en

def header(title, description, lao):
    st.title(title)
    st.caption(description + ' · V3 Research Prototype')
    notice = tr(lao, 'Provisional environmental screening index — not field-validated land suitability or yield prediction.', 'ດັດຊະນີຄັດກອງສິ່ງແວດລ້ອມເບື້ອງຕົ້ນ — ບໍ່ແມ່ນຄວາມເໝາະສົມ ຫຼື ຜົນຜະລິດທີ່ຢືນຢັນຈາກພາກສະໜາມ.')
    st.markdown(f'<div class="la-notice" role="note">{escape(notice)}</div>', unsafe_allow_html=True)

def footer():
    st.divider()
    st.caption('LaoAgri-Suitability · Arabica Coffee · Lao PDR · V3 provisional screening index · Not a guarantee of yield or profitability')
