import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pickle

# ══════════════════════════════════════════════
#   PAGE CONFIG
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="Supermarket AI Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Supermarket Sales — AI Dashboard")
st.caption("Interactive EDA + Customer Rating Predictor | Built with Python & scikit-learn")

# ══════════════════════════════════════════════
#   LOAD DATA
# ══════════════════════════════════════════════
@st.cache_data
def load_data():
    df = pd.read_csv('cleaned_sales.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

# ══════════════════════════════════════════════
#   SIDEBAR FILTERS
# ══════════════════════════════════════════════
st.sidebar.header("🔍 Filters")
cities = st.sidebar.multiselect(
    "Select City",
    options=df['City'].unique(),
    default=df['City'].unique()
)
product_lines = st.sidebar.multiselect(
    "Select Product Line",
    options=df['Product line'].unique(),
    default=df['Product line'].unique()
)
payment_filter = st.sidebar.multiselect(
    "Payment Method",
    options=df['Payment'].unique(),
    default=df['Payment'].unique()
)

filtered = df[
    (df['City'].isin(cities)) &
    (df['Product line'].isin(product_lines)) &
    (df['Payment'].isin(payment_filter))
]

# ══════════════════════════════════════════════
#   METRICS ROW
# ══════════════════════════════════════════════
col1, col2, col3, col4 = st.columns(4)
col1.metric("💰 Total Revenue", f"${filtered['Total'].sum():,.0f}")
col2.metric("🧾 Transactions", f"{len(filtered):,}")
col3.metric("⭐ Avg Rating", f"{filtered['Rating'].mean():.2f}")
col4.metric("🛒 Avg Basket Size", f"${filtered['Total'].mean():.2f}")

st.markdown("---")

# ══════════════════════════════════════════════
#   CHARTS — ROW 1
# ══════════════════════════════════════════════
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("Sales by Product Line")
    pl_sales = (filtered.groupby('Product line')['Total']
                .sum().reset_index()
                .sort_values('Total'))
    fig1 = px.bar(pl_sales, x='Total', y='Product line',
                  orientation='h', color='Total',
                  color_continuous_scale='Blues',
                  labels={'Total': 'Revenue ($)'})
    fig1.update_layout(coloraxis_showscale=False, height=320)
    st.plotly_chart(fig1, use_container_width=True)

with col_b:
    st.subheader("Rating Distribution")
    fig2 = px.histogram(filtered, x='Rating', nbins=25,
                        color_discrete_sequence=['#c84b2f'])
    fig2.update_layout(height=320)
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════
#   CHARTS — ROW 2
# ══════════════════════════════════════════════
col_c, col_d = st.columns(2)

with col_c:
    st.subheader("Revenue by City & Gender")
    city_gender = (filtered.groupby(['City', 'Gender'])['Total']
                   .sum().reset_index())
    fig3 = px.bar(city_gender, x='City', y='Total', color='Gender',
                  barmode='group',
                  color_discrete_map={'Male': '#2a5f8f', 'Female': '#c84b2f'})
    fig3.update_layout(height=320)
    st.plotly_chart(fig3, use_container_width=True)

with col_d:
    st.subheader("Payment Method Share")
    pay_counts = filtered['Payment'].value_counts().reset_index()
    pay_counts.columns = ['Payment', 'Count']
    fig4 = px.pie(pay_counts, names='Payment', values='Count',
                  color_discrete_sequence=['#1a1410', '#c84b2f', '#2a5f8f'])
    fig4.update_layout(height=320)
    st.plotly_chart(fig4, use_container_width=True)

# ══════════════════════════════════════════════
#   SALES OVER TIME
# ══════════════════════════════════════════════
st.subheader("📈 Sales Over Time")
daily = filtered.groupby('Date')['Total'].sum().reset_index()
fig5 = px.line(daily, x='Date', y='Total',
               color_discrete_sequence=['#2a5f8f'],
               labels={'Total': 'Daily Revenue ($)'})
fig5.update_traces(line_width=2)
fig5.update_layout(height=280)
st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════
#   TOP PRODUCTS TABLE
# ══════════════════════════════════════════════
st.subheader("📋 Product Line Summary Table")
summary = filtered.groupby('Product line').agg(
    Total_Revenue=('Total', 'sum'),
    Transactions=('Total', 'count'),
    Avg_Rating=('Rating', 'mean'),
    Avg_Basket=('Total', 'mean')
).round(2).reset_index().sort_values('Total_Revenue', ascending=False)
st.dataframe(summary, use_container_width=True, hide_index=True)

st.markdown("---")

# ══════════════════════════════════════════════
#   AI PREDICTOR
# ══════════════════════════════════════════════
st.subheader("🤖 AI Customer Rating Predictor")
st.write("Fill in the sale details — our Random Forest model will predict if the customer gives a **HIGH rating (≥7)**.")

with st.form("predict_form"):
    c1, c2, c3 = st.columns(3)

    branch   = c1.selectbox("Branch", ['A', 'B', 'C'])
    city_opt = c1.selectbox("City", ['Yangon', 'Mandalay', 'Naypyitaw'])
    ctype    = c2.selectbox("Customer Type", ['Member', 'Normal'])
    gender   = c2.selectbox("Gender", ['Male', 'Female'])
    product  = c3.selectbox("Product Line", df['Product line'].unique())
    payment  = c3.selectbox("Payment Method", ['Cash', 'Ewallet', 'Credit card'])

    unit_price = st.slider("Unit Price ($)", 10, 100, 50)
    quantity   = st.slider("Quantity", 1, 10, 3)
    total      = unit_price * quantity * 1.05  # including tax

    submitted = st.form_submit_button("🔮 Predict Rating", use_container_width=True)

    if submitted:
        try:
            with open('model.pkl', 'rb') as f:
                model = pickle.load(f)

            encode = {
                'Branch':        {'A': 0, 'B': 1, 'C': 2},
                'City':          {'Mandalay': 0, 'Naypyitaw': 1, 'Yangon': 2},
                'Customer type': {'Member': 0, 'Normal': 1},
                'Gender':        {'Female': 0, 'Male': 1},
                'Product line':  {v: i for i, v in enumerate(sorted(df['Product line'].unique()))},
                'Payment':       {'Cash': 0, 'Credit card': 1, 'Ewallet': 2}
            }

            row = [[
                encode['Branch'][branch],
                encode['City'][city_opt],
                encode['Customer type'][ctype],
                encode['Gender'][gender],
                encode['Product line'][product],
                encode['Payment'][payment],
                unit_price,
                quantity,
                round(total, 2)
            ]]

            pred = model.predict(row)[0]
            prob = model.predict_proba(row)[0].max()

            if pred == 1:
                st.success(f"⭐ **HIGH Rating predicted!** This customer is likely satisfied. ({prob:.0%} confidence)")
            else:
                st.warning(f"📉 **LOW Rating predicted.** Consider improving service for this segment. ({prob:.0%} confidence)")

            col_r1, col_r2, col_r3 = st.columns(3)
            col_r1.metric("Unit Price", f"${unit_price}")
            col_r2.metric("Quantity", quantity)
            col_r3.metric("Total (w/ tax)", f"${total:.2f}")

        except FileNotFoundError:
            st.error("⚠️ model.pkl not found. Run `python model.py` first to train the model.")

# ══════════════════════════════════════════════
#   FOOTER
# ══════════════════════════════════════════════
st.markdown("---")
st.caption("📊 AI Sales Dashboard · Built with Python, pandas, plotly, scikit-learn & Streamlit · Portfolio project for internship applications")
