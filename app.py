import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats

st.set_page_config(page_title="Population Census AI Predictor", layout="wide")
st.title("Population Census AI Predictor")
st.caption("Real Census Data | Machine Learning | Probability | Statistical Sampling | Hypothesis Testing | AI Clustering")

data = {
"Bidar":[int(1.502219*1000000),int(1.703300*1000000),952,71.0],
"Bengaluru Urban":[int(6.537124*1000000),int(9.621551*1000000),908,87.7],
"Mysuru":[int(2.641904*1000000),int(3.001127*1000000),985,72.8],
"Kalaburagi":[int(2.175404*1000000),int(2.566326*1000000),962,64.9],
"Belagavi":[int(4.214314*1000000),int(4.779661*1000000),969,73.5],
"Hubballi-Dharwad":[int(1.604236*1000000),int(1.847023*1000000),960,80.0],
"Ballari":[int(2.027140*1000000),int(2.452595*1000000),978,67.4],
"Vijayapura":[int(1.806918*1000000),int(2.177331*1000000),960,67.2],
"Shivamogga":[int(1.642911*1000000),int(1.752753*1000000),995,80.5],
"Tumakuru":[int(2.584711*1000000),int(2.678980*1000000),984,75.1],
"Raichur":[int(1.669282*1000000),int(1.928812*1000000),992,59.6],
"Hassan":[int(1.721644*1000000),int(1.776421*1000000),1010,76.1],
"Mandya":[int(1.763705*1000000),int(1.805769*1000000),995,70.1],
"Kolar":[int(1.387115*1000000),int(1.540231*1000000),979,74.4],
"Davanagere":[int(1.790238*1000000),int(1.945497*1000000),967,75.7],
"Chitradurga":[int(1.512088*1000000),int(1.660378*1000000),969,73.7],
"Bagalkot":[int(1.651892*1000000),int(1.889752*1000000),980,68.8],
"Gadag":[int(0.971835*1000000),int(1.064570*1000000),982,75.1],
"Haveri":[int(1.439129*1000000),int(1.597668*1000000),970,77.4],
"Koppal":[int(1.191211*1000000),int(1.389920*1000000),986,67.3],
"Yadgir":[int(0.956180*1000000),int(1.174271*1000000),982,51.8],
"Chikkaballapur":[int(1.149246*1000000),int(1.255104*1000000),968,69.8],
"Ramanagara":[int(1.015276*1000000),int(1.082739*1000000),976,69.2],
"Chamarajanagar":[int(0.965462*1000000),int(1.020791*1000000),989,61.4],
"Dakshina Kannada":[int(1.897360*1000000),int(2.089649*1000000),1018,88.6],
"Udupi":[int(1.112959*1000000),int(1.177361*1000000),1094,86.2],
"Uttara Kannada":[int(1.353644*1000000),int(1.437169*1000000),987,84.1],
"Kodagu":[int(0.548561*1000000),int(0.554519*1000000),1019,82.6],
"Chikkamagaluru":[int(1.140905*1000000),int(1.137961*1000000),1008,79.2],
"Karnataka":[int(52.850562*1000000),int(61.130704*1000000),973,75.4],
"India":[int(1.028737436*1000000000),int(1.210854977*1000000000),943,74.0]
}

current_population = {
    "India": int(1.482344 * 1000000000),
    "Karnataka": int(67.00 * 1000000)
}

place = st.sidebar.selectbox("Select District", list(data.keys()))
p2001, p2011, sex_ratio, literacy = data[place]
cagr = ((p2011/p2001)**(1/10)-1)*100
r = st.sidebar.slider("Growth Rate %", 0.1, 3.5, float(round(cagr, 2)))/100
migration = st.sidebar.slider("Migration per Year (people)", -20000, 100000, 0, 5000)
st.sidebar.success(f"Real CAGR 2001-2011: {cagr:.2f}%")
st.sidebar.info("Tip: Select India to see current population in Billion.")

# FIX 1: hash() hataya - ab stable seed hai, har refresh pe same data aayega
def make_pop(district_name, sex_ratio_val, literacy_val):
    seed = sum(ord(c) for c in district_name)  # Stable - har baar same
    rng = np.random.default_rng(seed)
    p_female = sex_ratio_val / (1000 + sex_ratio_val)
    p_urban = 0.35 + (literacy_val - 75) / 200
    p_urban = float(np.clip(p_urban, 0.15, 0.75))
    return pd.DataFrame({
        "Age": rng.integers(1, 85, 20000),
        "Gender": rng.choice(["Male", "Female"], 20000, p=[1-p_female, p_female]),
        "Area": rng.choice(["Urban", "Rural"], 20000, p=[p_urban, 1-p_urban]),
        "Literate": rng.choice([1, 0], 20000, p=[literacy_val/100, 1-literacy_val/100])
    })

pop = make_pop(place, sex_ratio, literacy)

def predict(year, rate=r, mig=migration, base=p2011):
    if place in current_population and year >= 2026:
        current = current_population[place]
        current_rate = 0.0089 if place == "India" else rate
        return int(current*(1+current_rate)**(year-2026) + mig*(year-2026))
    return int(base*(1+rate)**(year-2011) + mig*(year-2011))

# FIX 2 ke liye helper: Low / Medium / High teeno isi se banenge
def predict_with_rate(year, rate_val):
    if place in current_population and year >= 2026:
        current = current_population[place]
        cr = 0.0089 if place == "India" else rate_val
        return int(current*(1+cr)**(year-2026) + migration*(year-2026))
    # 2026 se pehle sabka base same - p2001 se
    return int(p2001*(1+rate_val)**(year-2001))

def fmt(n):
    if n >= 1000000000:
        return f"{n/1000000000:.2f} Billion"
    if n >= 10000000:
        return f"{n/1000000:.2f} Million"
    if n >= 100000:
        return f"{n/100000:.2f} Lakh"
    return f"{n:,}"

rows = []
for name, v in data.items():
    g = ((v[1]/v[0])**(1/10)-1)*100
    if name in current_population:
        p2026 = current_population[name]
        rate2 = 0.0089 if name == "India" else g/100
        p2031 = int(p2026*(1+rate2)**5)
    else:
        p2026 = int(v[1]*(1+g/100)**15); p2031 = int(v[1]*(1+g/100)**20)
    rows.append({"District": name, "2011 Population": fmt(v[1]), "2026 Current": fmt(p2026),
                 "2031 Predicted": fmt(p2031), "Growth %": round(g, 2),
                 "Literacy %": v[3], "Sex Ratio": v[2]})
all_df = pd.DataFrame(rows)

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
"Dashboard", "AI Forecast 2051", "District Comparison", "Age Pyramid",
"Statistics Lab", "District vs District", "AI Advanced Lab"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("2011 Population", fmt(p2011))
    c2.metric("2026 Current Predicted", fmt(predict(2026)))
    c3.metric("2031 Predicted", fmt(predict(2031)))
    c4.metric("Sex Ratio / Literacy", f"{sex_ratio} / {literacy}%")
    st.success(f"{place}: 2011 Census = {fmt(p2011)} | 2026 Current = {fmt(predict(2026))} | 2031 = {fmt(predict(2031))} | 2051 = {fmt(predict(2051))}")
    if place == "India":
        st.info("India Current Population 2026: 1.48 Billion (1482.34 Million / 148.2 Crore) as per United Nations population projection. Future prediction starts from this current value, not from 2011.")
    years = list(range(2001, 2052))
    # FIX 2: Ab teeno line same helper se ban rahi hai - koi jump nahi
    df = pd.DataFrame({"Year": years,
        "Medium (Million)": [round(predict_with_rate(y, r)/1000000, 2) for y in years],
        "Low (Million)": [round(predict_with_rate(y, r*0.6)/1000000, 2) for y in years],
        "High (Million)": [round(predict_with_rate(y, r*1.5)/1000000, 2) for y in years]})
    st.plotly_chart(px.line(df, x="Year", y=df.columns[1:], title=place+" Forecast in Million"), use_container_width=True)
    st.info(f"Insight: {place} may reach {fmt(predict(2031))} by 2031 and {fmt(predict(2051))} by 2051.")
    report = f"POPULATION CENSUS REPORT - {place}\n2011 Census: {fmt(p2011)}\n2026 Current: {fmt(predict(2026))}\n2031: {fmt(predict(2031))}\n2051: {fmt(predict(2051))}\nGrowth Rate: {r*100:.2f}%\nSex Ratio: {sex_ratio}\nLiteracy: {literacy}%"
    st.download_button("Download Full Report", report, "census_report.txt")
    st.download_button("Download Data CSV", df.to_csv(index=False), "census_data.csv")

with tab2:
    st.header("3 AI Models and Accuracy Test")
