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

# FIX 2: District-specific synthetic population
# Har district ka alag seed + uske Sex Ratio / Literacy se banta hai
def make_pop(district_name, sex_ratio_val, literacy_val):
    seed = abs(hash(district_name)) % 10000
    rng = np.random.default_rng(seed)
    # Sex Ratio se Female probability: e.g. 950 -> 950/1950 = 0.487
    p_female = sex_ratio_val / (1000 + sex_ratio_val)
    # Urban share thoda district ke hisaab se vary karega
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
    df = pd.DataFrame({"Year": years,
        "Medium (Million)": [round(predict(y)/1000000, 2) if y >= 2026 else round(int(p2001*(1+r)**(y-2001))/1000000, 2) for y in years],
        "Low (Million)": [round(int(p2001*(1+r*0.6)**(y-2001))/1000000, 2) for y in years],
        "High (Million)": [round(int(p2001*(1+r*1.5)**(y-2001))/1000000, 2) for y in years]})
    st.plotly_chart(px.line(df, x="Year", y=df.columns[1:], title=place+" Forecast in Million"), use_container_width=True)
    st.info(f"Insight: {place} may reach {fmt(predict(2031))} by 2031 and {fmt(predict(2051))} by 2051.")
    report = f"POPULATION CENSUS REPORT - {place}\n2011 Census: {fmt(p2011)}\n2026 Current: {fmt(predict(2026))}\n2031: {fmt(predict(2031))}\n2051: {fmt(predict(2051))}\nGrowth Rate: {r*100:.2f}%\nSex Ratio: {sex_ratio}\nLiteracy: {literacy}%"
    st.download_button("Download Full Report", report, "census_report.txt")
    st.download_button("Download Data CSV", df.to_csv(index=False), "census_data.csv")

with tab2:
    st.header("3 AI Models and Accuracy Test")
    pred2011 = int(p2001*(1+r)**10)
    st.success(f"Accuracy Test: Predicted 2011 {fmt(pred2011)} vs Actual {fmt(p2011)} | Error {abs(pred2011-p2011)/p2011*100:.2f}%")
    st.warning("Note: We have only 2 real Census points (2001 & 2011). So ML Regression is limited. Exponential model is our main model. Logistic curve below is illustrative.")
    model = LinearRegression().fit(np.array([2001, 2011]).reshape(-1, 1), np.array([p2001, p2011]))
    fy = [2021, 2026, 2031, 2041, 2051]
    # FIX 4: Logistic ko illustrative likha hai, fixed constants ko explain kiya
    carrying_capacity = predict(2026) * 1.4  # Assumed max - illustrative only
    df = pd.DataFrame({"Year": fy,
        "Exponential": [fmt(predict(y)) for y in fy],
        "Logistic (Illustrative)": [fmt((carrying_capacity)/(1+0.4*np.exp(-0.02*(y-2026)))) for y in fy],
        "ML Regression (2-point)": [fmt(x) for x in model.predict(np.array(fy).reshape(-1, 1))]})
    st.dataframe(df, use_container_width=True)
    chart = pd.DataFrame({"Year": fy,
        "Exponential (Million)": [round(predict(y)/1000000, 2) for y in fy],
        "ML Regression (Million)": [round(x/1000000, 2) for x in model.predict(np.array(fy).reshape(-1, 1))]})
    st.plotly_chart(px.line(chart, x="Year", y=chart.columns[1:], title="Population in Million"), use_container_width=True)
    st.write("**Exponential:** Same growth forever. **Logistic:** Growth slows due to limited resources. **ML Regression:** Learns trend from past data (limited to 2 points here).")

with tab3:
    search = st.text_input("Search District")
    df = all_df.sort_values("Growth %", ascending=False)
    if search:
        df = df[df["District"].str.contains(search, case=False)]
    st.dataframe(df, use_container_width=True)
    districts_only = all_df[~all_df.District.isin(["Karnataka", "India"])]
    st.plotly_chart(px.bar(districts_only.sort_values("Growth %", ascending=False).head(10), x="District", y="Growth %", title="Top 10 Fastest Growing Districts"), use_container_width=True)
    st.plotly_chart(px.scatter(districts_only, x="Literacy %", y="Growth %", text="District", title="Literacy vs Growth"), use_container_width=True)
    corr = districts_only["Literacy %"].corr(districts_only["Growth %"])
    st.info(f"Correlation between Literacy and Growth = {corr:.2f}. Negative correlation means educated districts grow slower.")

with tab4:
    st.caption("Note: Age Pyramid is Synthetic Sample Data (20,000 people) generated from this district's Sex Ratio & Literacy. It is for demo / learning, not real Census micro-data.")
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 85]
    labels = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70+"]
    pop["AgeGroup"] = pd.cut(pop.Age, bins, labels=labels)
    pyr = pop.groupby(["AgeGroup", "Gender"], observed=True).size().unstack(fill_value=0).reindex(labels, fill_value=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=pyr.index, x=-pyr["Male"], name="Male", orientation="h"))
    fig.add_trace(go.Bar(y=pyr.index, x=pyr["Female"], name="Female", orientation="h"))
    fig.update_layout(title=place+" Age Pyramid (Synthetic Sample)", barmode="relative", xaxis_title="Population", yaxis_title="Age Group", xaxis=dict(range=[-2000, 2000]))
    st.plotly_chart(fig, use_container_width=True)
    dep = len(pop[(pop.Age < 15) | (pop.Age > 60)]); work = len(pop[(pop.Age >= 15) & (pop.Age <= 60)])
    st.metric("Dependency Ratio", f"{dep/work*100:.1f}")
    st.write(f"{dep/work*100:.1f} means there are {dep/work*100:.1f} dependents for every 100 working people.")

with tab5:
    st.header("Statistics Lab")
    st.caption("All tests below use the synthetic sample for this district (see Age Pyramid note).")
    st.subheader("1. Monte Carlo Simulation")
    n = st.slider("Sample Size", 100, 2000, 500)
    if st.button("Run 1000 Simulations"):
        means = [pop.sample(n).Age.mean() for _ in range(1000)]
        st.plotly_chart(px.histogram(x=means, title="Average Age of 1000 Samples"), use_container_width=True)
        st.success(f"True Average: {pop.Age.mean():.2f} | Simulation Average: {np.mean(means):.2f}")
    st.subheader("2. Sampling Error")
    for size in [10, 100, 500, 1000, 5000]:
        err = abs(pop.sample(size).Age.mean()-pop.Age.mean())/pop.Age.mean()*100
        st.write(f"Sample Size {size}: Error = **{err:.2f}%**")
    st.subheader("3. Probability and Confidence Interval")
    s = pop.sample(1000, random_state=42)
    st.write(f"P(Female) = {(s.Gender=='Female').mean():.2f} | P(Literate) = {s.Literate.mean():.2f} | P(Age above 60) = {(s.Age>60).mean():.2f}")
    margin = 1.96*s.Age.std()/np.sqrt(1000)
    st.success(f"95% Confidence Interval: {s.Age.mean()-margin:.1f} to {s.Age.mean()+margin:.1f} years")
    st.subheader("4. Chi-Square Test: Does Literacy Depend on Gender?")
    table = pd.crosstab(pop.Gender, pop.Literate)
    chi2, p, _, _ = stats.chi2_contingency(table)
    st.dataframe(table)
    st.write(f"Chi-Square Value = {chi2:.2f}, p-value = {p:.4f}")
    st.info("p-value below 0.05 means the relationship is real. This is Hypothesis Testing.")

with tab6:
    st.header("District vs District Comparison")
    col1, col2 = st.columns(2)
    d1 = col1.selectbox("District 1", list(data.keys()), index=0)
    d2 = col2.selectbox("District 2", list(data.keys()), index=1)
    comp = all_df[all_df["District"].isin([d1, d2])]
    st.dataframe(comp, use_container_width=True)
    years = list(range(2001, 2052))
    def series(name):
        v = data[name]; g = ((v[1]/v[0])**(1/10)-1)
        return [round(int(v[0]*(1+g)**(y-2001))/1000000, 2) for y in years]
    cdf = pd.DataFrame({"Year": years, d1+" (Million)": series(d1), d2+" (Million)": series(d2)})
    st.plotly_chart(px.line(cdf, x="Year", y=cdf.columns[1:], title=d1+" vs "+d2+" till 2051 in Million"), use_container_width=True)
    a = all_df[all_df.District == d1].iloc[0]; b = all_df[all_df.District == d2].iloc[0]
    st.success(f"Faster Growing: {d1 if a['Growth %']>b['Growth %'] else d2} | Higher Literacy: {d1 if a['Literacy %']>b['Literacy %'] else d2} | Better Sex Ratio: {d1 if a['Sex Ratio']>b['Sex Ratio'] else d2}")

with tab7:
    st.header("AI Advanced Lab")
    st.subheader("1. K-Means AI Clustering of Districts")
    cdf2 = all_df[~all_df.District.isin(["Karnataka", "India"])].copy()
    X = cdf2[["Growth %", "Literacy %", "Sex Ratio"]]
    # FIX 1: Scaling is MUST - warna Sex Ratio (~970) sabko daba dega
    X_scaled = StandardScaler().fit_transform(X)
    cdf2["Cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_scaled)
    names = cdf2.groupby("Cluster")["Growth %"].mean().sort_values(ascending=False).index
    label = {names[0]: "Fast Growing", names[1]: "Medium Growing", names[2]: "Slow Growing"}
    cdf2["Category"] = cdf2["Cluster"].map(label)
    st.plotly_chart(px.scatter(cdf2, x="Literacy %", y="Growth %", color="Category", text="District", title="AI Groups Districts Automatically"), use_container_width=True)
    st.dataframe(cdf2[["District", "2011 Population", "2026 Current", "Growth %", "Literacy %", "Category"]].sort_values("Growth %", ascending=False), use_container_width=True)
    st.write("K-Means is Unsupervised Machine Learning. We do not give labels, AI finds 3 groups itself. Features are StandardScaled before clustering.")
    st.subheader("2. Smart City Planner for "+place)
    schools = st.number_input("Current Schools", 100, 10000, 500)
    hospitals = st.number_input("Current Hospital Beds", 100, 50000, 2000)
    need_schools = predict(2031)//5000
    need_beds = predict(2031)//1000
    c1, c2 = st.columns(2)
    c1.metric("Schools Needed in 2031", f"{need_schools:,}", f"Shortage {max(0, need_schools-schools):,}")
    c2.metric("Hospital Beds Needed in 2031", f"{need_beds:,}", f"Shortage {max(0, need_beds-hospitals):,}")
    st.subheader("3. What-If Simulator")
    birth = st.slider("Birth Rate %", 0.5, 3.0, 1.8, 0.1)
    death = st.slider("Death Rate %", 0.1, 1.5, 0.7, 0.1)
    mig2 = st.slider("Extra Migration per Year", -10000, 50000, 0, 1000)
    net = (birth-death)/100
    base2026 = predict(2026)
    result = int(base2026*(1+net)**5 + mig2*5)
    st.success(f"If birth rate is {birth}% and death rate is {death}%, {place} population in 2031 will be {fmt(result)}")
    st.subheader("4. Outlier Detection using Z-Score")
    cdf2["Z-Score"] = (cdf2["Growth %"]-cdf2["Growth %"].mean())/cdf2["Growth %"].std()
    out = cdf2[abs(cdf2["Z-Score"]) > 2][["District", "2011 Population", "Growth %", "Z-Score"]]
    st.dataframe(out, use_container_width=True)
    st.write("Z-Score above 2 means abnormal district. Bengaluru Urban is an outlier because of job migration.")

st.sidebar.info("Population Census AI Predictor | Real Data + Machine Learning + Statistics")
