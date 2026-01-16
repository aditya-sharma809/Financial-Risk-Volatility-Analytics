import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# 1. Page Configuration (Corporate Look)
st.set_page_config(page_title="Executive Risk Dashboard", layout="wide")

st.title("📊 Global Business Operations & Risk Analytics")
st.markdown("### Executive Thinking Project for Infosys InStep")

# 2. Load Data
@st.cache_data # इससे डेटा बार-बार लोड नहीं होगा और ऐप फ़ास्ट चलेगी
def load_data():
    df = pd.read_csv('business_data.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

# 3. Sidebar Filters
st.sidebar.header("Filter Analytics")
region = st.sidebar.multiselect("Select Region", options=df['Region'].unique(), default=df['Region'].unique())
dept = st.sidebar.multiselect("Select Department", options=df['Department'].unique(), default=df['Department'].unique())

# Filtering logic
filtered_df = df[(df['Region'].isin(region)) & (df['Department'].isin(dept))]

# 4. Top Row Metrics (The "Heart" of CXO Dashboard)
total_rev = filtered_df['Revenue'].sum()
total_prof = filtered_df['Profit'].sum()
avg_risk = filtered_df['Profit'].std()

col1, col2, col3 = st.columns(3)
col1.metric("Total Revenue", f"${total_rev:,.0f}", delta="12% vs LY")
col2.metric("Net Profit", f"${total_prof:,.0f}", delta="5% vs LY")
col3.metric("Volatility Index (Risk)", f"{avg_risk:,.2f}", delta="-2% (Stable)", delta_color="inverse")

st.divider()

# Volatility Score calculate karein (Standard Deviation based)
volatility_score = filtered_df['Profit'].std() / 100  # Scale karne ke liye

# Business Volatility Gauge Chart
fig_gauge = go.Figure(go.Indicator(
    mode = "gauge+number",
    value = volatility_score,
    title = {'text': "Business Volatility Score (Risk)"},
    gauge = {
        'axis': {'range': [None, 100]},
        'bar': {'color': "black"},
        'steps' : [
            {'range': [0, 30], 'color': "green"},
            {'range': [30, 70], 'color': "yellow"},
            {'range': [70, 100], 'color': "red"}],
        'threshold': {
            'line': {'color': "red", 'width': 4},
            'thickness': 0.75,
            'value': 90}}))

# Ise ek column mein dikhayein
st.plotly_chart(fig_gauge, use_container_width=True)

# 5. Visuals (Charts)
c1, c2 = st.columns(2)

with c1:
    # Trend Analysis
    monthly_data = filtered_df.set_index('Date').resample('ME').sum().reset_index()
    fig_trend = px.line(monthly_data, x='Date', y='Revenue', title="Revenue Market Trends")
    st.plotly_chart(fig_trend, use_container_width=True)

with c2:
    # Profitability & Risk per Dept
    fig_dept = px.bar(filtered_df.groupby('Department')['Profit'].mean().reset_index(), 
                      x='Department', y='Profit', title="Operational Performance by Dept",
                      color='Department')
    st.plotly_chart(fig_dept, use_container_width=True)

# 6. Risk Observation Table
st.subheader("⚠️ High-Risk Transaction Monitoring")
st.dataframe(filtered_df.sort_values(by='Profit').head(10), use_container_width=True)



from sklearn.linear_model import LinearRegression
import numpy as np
import datetime

st.divider()
st.subheader("🔮 AI Revenue Forecasting (Next 30 Days)")

# 1. Data Preparation
daily_rev = df.groupby('Date')['Revenue'].sum().reset_index()
daily_rev['Day_Num'] = (daily_rev['Date'] - daily_rev['Date'].min()).dt.days

X = daily_rev[['Day_Num']] 
y = daily_rev['Revenue']

# 2. Model Training
model = LinearRegression()
model.fit(X, y)

# 3. Future Predictions (Next 30 Days)
last_day = daily_rev['Day_Num'].max()
future_days = np.array([last_day + i for i in range(1, 31)]).reshape(-1, 1)
future_preds = model.predict(future_days)

# 4. Correct Date Formatting (Isse 1970 wala error theek hoga)
last_date = daily_rev['Date'].max()
future_dates = [last_date + datetime.timedelta(days=i) for i in range(1, 31)]

forecast_df = pd.DataFrame({'Date': future_dates, 'Forecast': future_preds})

# 5. Visualizing with Correct Dates
fig_forecast = go.Figure()

# Historical Data
fig_forecast.add_trace(go.Scatter(x=daily_rev['Date'], y=daily_rev['Revenue'], 
                                 name='Past Revenue', line=dict(color='royalblue')))

# Future Forecast
fig_forecast.add_trace(go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], 
                                 name='AI Forecast', line=dict(dash='dash', color='firebrick')))

fig_forecast.update_layout(title="Revenue Projection with Proper Timeline",
                          xaxis_title="Date", yaxis_title="Revenue ($)")

st.plotly_chart(fig_forecast, use_container_width=True)