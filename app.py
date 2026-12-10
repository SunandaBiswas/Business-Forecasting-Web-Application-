"""Entry point: sets the sidebar page names. The main forecast page lives in all_business.py."""
import streamlit as st

pages = [
    st.Page("all_business.py", title="All Business", icon="📈", default=True),
    st.Page("pages/1_Premium_vs_Claims.py", title="Premium vs Claims", icon="⚖️"),
    st.Page("pages/2_Client_Outlook.py", title="Client Outlook", icon="🔭"),
    st.Page("pages/3_Claims_Forecast_Models.py", title="Claims Forecast Models", icon="🧮"),
    st.Page("pages/4_Growth_Rate_vs_Forecast_Models.py", title="Growth Rate vs Forecast Models", icon="📐"),
    st.Page("pages/5_Excel_Report_Builder.py", title="Excel Report Builder", icon="📊"),
    st.Page("pages/6_Ask_the_Forecast.py", title="Ask the Forecast", icon="💬"),
]
st.navigation(pages).run()
