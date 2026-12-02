import streamlit as st

def metrics(items):
    for col, (label, value, help_text) in zip(st.columns(len(items)), items):
        with col:
            st.metric(label, value)
            if help_text: st.caption(help_text)

def format_metric(value, decimals):
    try: return f'{float(value):.{decimals}f}'
    except (TypeError, ValueError): return 'Unavailable'
