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
st.caption("Real Census Data | Machine Learning | Probability | Statistics | AI Clustering")

data = {
"Bidar": [1502219, 1703300, 952, 71.0],
"Bengaluru Urban": [6537124, 9621551, 908, 87.7],
"Mysuru": [2641904, 3001127, 985, 72.8],
"Kalaburagi": [2175404, 2566326, 962, 64.9],
"Belagavi": [4214314, 4779661, 969, 73.5],
"Hubballi-Dharwad": [1604236, 1847023, 960, 80.0],
"Ballari": [2027140, 2452595, 978, 67.4],
"Vijayapura": [1806918, 2177331, 960, 67.2],
"Shivamogga": [1642911, 1752753, 995, 80.5],
"Tumakuru": [2584711, 2678980, 984, 75.1],
"Raichur": [1669282, 1928812, 992, 59.6],
"Hassan": [1721644, 1776421, 1010, 76.1],
"Mandya": [1763705, 1805769, 995, 70.1],
"Kolar": [1387115, 1540231, 979, 74.4],
"Davanagere": [1790238, 1945497, 967, 75.7],
"Chitradurga": [1512088, 1660378, 969, 73.7],
"Bagalkot": [1651892, 1889752, 980, 68.8],
"Gadag": [971835, 1064570, 982, 75.1],
"Haveri": [1439129, 1597668, 970, 77.4],
"Koppal": [1191211, 1389920, 986, 67.3],
"Yadgir": [956180, 1174271, 982, 51.8],
"Chikkaballapur": [1149246, 1255104, 968, 69.8],
"Ramanagara": [1015276, 1082739, 976, 69.2],
"Chamarajanagar": [965462, 1020791, 989, 61.4],
"Dakshina Kannada": [1897360, 2089649, 1018, 88.6],
"Udupi": [1112959, 1177361, 1094, 86.2],
"Uttara Kannada": [1353644, 1437169, 987, 84.1],
"Kodagu": [548561, 554519, 1019, 82.6],
"Chikkamagaluru": [1140905, 1137961, 1008, 79.2],
"Karnataka": [52850562, 61130704, 973, 75.4],
"India": [1028737436, 1210854977, 943, 74.0],
}
current_pop = {"India": 1482344000, "Karnataka": 67000000}

place = st.sidebar.selectbox("Select District", list(data.keys()))
p2001, p2011, sex_ratio, literacy = data[place]
cagr = ((p2011 / p2001) ** (1/10) - 1) * 100
real_cagr = cagr / 100
default_rate = 0.89 if place == "India" else float(round(cagr, 2))
r = st.sidebar.slider("Growth Rate %", 0.1, 3.5, default_rate) / 100
migration = st.sidebar.slider("Migration per Year (people)", -20000, 100000, 0, 5000)
st.sidebar.success(f"Real CAGR 2001-2011: {cagr:.2f}%")
if place == "India":
    st.sidebar.info("India default is UN rate 0.89%. Move slider to test What-If.")

def fmt(n):
    n = int(n)
    if n >= 1000000000:
        return f"{n/1000000000:.2f} Billion"
    if n >= 10000000:
        return f"{n/1000000:.2f} Million"
    if n >= 100000:
        return f"{n/100000:.2f} Lakh"
    return f"{n:,}"

def mig_term(year):
    return migration * max(0, year - 2011)

def predict(year, rate_val=r):
    if place in current_pop and year >= 2026:
        cur = current_pop[place]
        return int(cur * (1 + rate_val) ** (year - 2026) + mig_term(year))
    return int(p2011 * (1 + rate_val) ** (year - 2011) + mig_term(year))

def predict_with_rate(year, rate_val):
    if place in current_pop:
        implied = (current_pop[place] / p2001) ** (1/25) - 1
        if year <= 2026:
            adj = implied + (rate_val - real_cagr)
            return int(p2001 * (1 + adj) ** (year - 2001) + mig_term(year))
        return int(current_pop[place] * (1 + rate_val) ** (year - 2026) + mig_term(year))
    return int(p2001 * (1 + rate_val) ** (year - 2001) + mig_term(year))

def make_pop(district_name, sex_val, lit_val, growth_val):
    seed = 0
    for ch in district_name:
        seed = (seed * 31 + ord(ch)) % 100000
    rng = np.random.default_rng(seed)
    p_female = sex_val / (1000 + sex_val)
    p_urban = float(np.clip(0.35 + (lit_val - 75) / 200, 0.15, 0.75))
    # AGE PYRAMID FIX: Growth se Age shape badlega
    # Bengaluru growth 3.9 -> peak 12 (young zyada), Kodagu growth 0.1 -> peak 28 (old zyada)
    peak_age = float(np.clip(28 - growth_val * 4, 12, 28))
    ages = np.clip(rng.triangular(1, peak_age, 85, 20000).astype(int), 1, 84)
    genders = rng.choice(["Male", "Female"], 20000, p=[1-p_female, p_female])
    areas = rng.choice(["Urban", "Rural"], 20000, p=[p_urban, 1-p_urban])
    lit_probs = []
    for g, a in zip(genders, ages):
        if a < 7:
            lit_probs.append(0.0)
        elif g == "Male":
            lit_probs.append(min(0.98, lit_val/100 + 0.05))
        else:
            lit_probs.append(max(0.05, lit_val/100 - 0.05))
    literate = (rng.random(20000) < np.array(lit_probs)).astype(int)
    return pd.DataFrame({"Age": ages, "Gender": genders, "Area": areas, "Literate": literate})

pop = make_pop(place, sex_ratio, literacy, cagr)

rows = []
for name, v in data.items():
    g = ((v[1]/v[0]) ** (1/10) - 1) * 100
    if name in current_pop:
        p2026 = current_pop[name]
        rate2 = 0.0089 if name == "India" else g/100
        p2031 = int(p2026 * (1+rate2) ** 5)
    else:
        p2026 = int(v[1] * (1+g/100) ** 15)
        p2031 = int(v[1] * (1+g/100) ** 20)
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
    st.success(f"{place}: 2011 = {fmt(p2011)} | 2026 = {fmt(predict(2026))} | 2031 = {fmt(predict(2031))} | 2051 = {fmt(predict(2051))}")
    if place == "India":
        st.info("India 2026: 1.48 Billion as per UN projection.")
    years_list = list(range(2001, 2052))
    chart1_df = pd.DataFrame({
        "Year": years_list,
        "Medium": [round(predict_with_rate(y, r)/1000000, 2) for y in years_list],
        "Low": [round(predict_with_rate(y, r*0.6)/1000000, 2) for y in years_list],
        "High": [round(predict_with_rate(y, r*1.5)/1000000, 2) for y in years_list],
    })
    st.plotly_chart(px.line(chart1_df, x="Year", y=["Medium", "Low", "High"], title=place + " Forecast in Million"), use_container_width=True)
    st.info(f"Insight: {place} may reach {fmt(predict(2031))} by 2031 and {fmt(predict(2051))} by 2051.")
    report = f"POPULATION CENSUS REPORT - {place}\n2011 Census: {fmt(p2011)}\n2026 Current: {fmt(predict(2026))}\n2031: {fmt(predict(2031))}\n2051: {fmt(predict(2051))}\nGrowth Rate: {r*100:.2f}%\nSex Ratio: {sex_ratio}\nLiteracy: {literacy}%"
    st.download_button("Download Full Report", report, "census_report.txt")
    st.download_button("Download Data CSV", chart1_df.to_csv(index=False), "census_data.csv")

with tab2:
    st.header("3 AI Models and Accuracy Test")
    pred2011 = int(p2001 * (1 + real_cagr) ** 10)
    st.success(f"Accuracy Test (using Real CAGR {real_cagr*100:.2f}%): Predicted 2011 {fmt(pred2011)} vs Actual {fmt(p2011)} | Error {abs(pred2011-p2011)/p2011*100:.2f}%")
    st.warning("Note: We have only 2 real Census points (2001 & 2011). So ML Regression is limited. Exponential is our main model. Logistic is illustrative.")
    model = LinearRegression().fit(np.array([2001, 2011]).reshape(-1, 1), np.array([p2001, p2011]))
    fy = [2021, 2026, 2031, 2041, 2051]
    carrying = predict(2026) * 1.4
    tab2_df = pd.DataFrame({
        "Year": fy,
        "Exponential": [fmt(predict(y)) for y in fy],
        "Logistic (Illustrative)": [fmt(carrying / (1 + 0.4 * np.exp(-0.02 * (y - 2026)))) for y in fy],
        "ML Regression (2-point)": [fmt(x) for x in model.predict(np.array(fy).reshape(-1, 1))]
    }).reset_index(drop=True)
    st.dataframe(tab2_df, use_container_width=True, hide_index=True)
    chart2_df = pd.DataFrame({
        "Year": fy,
        "Exponential": [round(predict(y)/1000000, 2) for y in fy],
        "ML Regression": [round(x/1000000, 2) for x in model.predict(np.array(fy).reshape(-1, 1))]
    })
    st.plotly_chart(px.line(chart2_df, x="Year", y=["Exponential", "ML Regression"], title="Population in Million"), use_container_width=True)
    st.write("**Exponential:** Same growth forever. **Logistic:** Growth slows due to limited resources. **ML Regression:** Learns trend from past data (limited to 2 points).")

with tab3:
    search = st.text_input("Search District", key="search3")
    tab3_df = all_df.sort_values("Growth %", ascending=False).reset_index(drop=True)
    if search:
        tab3_df = tab3_df[tab3_df["District"].str.contains(search, case=False, na=False)].reset_index(drop=True)
    st.dataframe(tab3_df, use_container_width=True, hide_index=True)
    dist_only = all_df[~all_df["District"].isin(["Karnataka", "India"])].copy()
    top10 = dist_only.sort_values("Growth %", ascending=False).head(10)
    st.plotly_chart(px.bar(top10, x="District", y="Growth %", title="Top 10 Fastest Growing Districts"), use_container_width=True)
    st.plotly_chart(px.scatter(dist_only, x="Literacy %", y="Growth %", text="District", title="Literacy vs Growth"), use_container_width=True)
    corr = dist_only["Literacy %"].corr(dist_only["Growth %"])
    st.info(f"Correlation between Literacy and Growth = {corr:.2f}. Negative correlation means educated districts grow slower.")

with tab4:
    st.caption("Note: Age Pyramid is Synthetic Sample Data (20,000 people). Pyramid shape depends on district Growth Rate - Fast growing districts have more young people.")
    pop2 = pop.copy()
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 85]
    labels = ["0-10", "10-20", "20-30", "30-40", "40-50", "50-60", "60-70", "70+"]
    pop2["AgeGroup"] = pd.cut(pop2["Age"], bins=bins, labels=labels)
    pyr = pop2.groupby(["AgeGroup", "Gender"], observed=True).size().unstack(fill_value=0).reindex(labels, fill_value=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=list(pyr.index), x=[-x for x in pyr["Male"]], name="Male", orientation="h"))
    fig.add_trace(go.Bar(y=list(pyr.index), x=list(pyr["Female"]), name="Female", orientation="h"))
    fig.update_layout(title=place + " Age Pyramid (Synthetic Sample)", barmode="relative", xaxis_title="Population", yaxis_title="Age Group")
    st.plotly_chart(fig, use_container_width=True)
    dep = len(pop[(pop["Age"] < 15) | (pop["Age"] > 60)])
    work = len(pop[(pop["Age"] >= 15) & (pop["Age"] <= 60)])
    st.metric("Dependency Ratio", f"{dep/work*100:.1f}")
    st.write(f"{dep/work*100:.1f} dependents for every 100 working people.")

with tab5:
    st.header("Statistics Lab")
    st.caption("All tests use the synthetic sample for this district.")
    st.subheader("1. Monte Carlo Simulation")
    n = st.slider("Sample Size", 100, 2000, 500, key="n5")
    if st.button("Run 1000 Simulations", key="btn5"):
        means = [pop.sample(n, random_state=1000+i)["Age"].mean() for i in range(1000)]
        st.plotly_chart(px.histogram(x=means, title="Average Age of 1000 Samples"), use_container_width=True)
        st.success(f"True Average: {pop['Age'].mean():.2f} | Simulation Average: {np.mean(means):.2f}")
    st.subheader("2. Sampling Error")
    for size in [10, 100, 500, 1000, 5000]:
        err = abs(pop.sample(size, random_state=42)["Age"].mean() - pop["Age"].mean()) / pop["Age"].mean() * 100
        st.write(f"Sample Size {size}: Error = **{err:.2f}%**")
    st.subheader("3. Probability and Confidence Interval")
    s = pop.sample(1000, random_state=42)
    s7 = s[s["Age"] >= 7]
    st.write(f"P(Female) = {(s['Gender']=='Female').mean():.2f} | P(Literate | Age 7+) = {s7['Literate'].mean():.2f} | P(Age above 60) = {(s['Age']>60).mean():.2f}")
    st.caption("P(Literate) is calculated on Age 7+ only, same as Census definition.")
    margin = 1.96 * s["Age"].std() / np.sqrt(1000)
    st.success(f"95% Confidence Interval: {s['Age'].mean()-margin:.1f} to {s['Age'].mean()+margin:.1f} years")
    st.subheader("4. Chi-Square Test: Does Literacy Depend on Gender?")
    table = pd.crosstab(pop["Gender"], pop["Literate"])
    chi2, pval, _, _ = stats.chi2_contingency(table)
    st.dataframe(table)
    st.write(f"Chi-Square Value = {chi2:.2f}, p-value = {pval:.4f}")
    st.info("In our synthetic data, Male literacy is kept +5% and Female -5% vs district average to show a realistic gender gap.")

with tab6:
    st.header("District vs District Comparison")
    st.caption("Note: This uses Historical CAGR (2001-2011) for fair comparison, not the sidebar slider.")
    col1, col2 = st.columns(2)
    d1 = col1.selectbox("District 1", list(data.keys()), index=0, key="d1")
    d2 = col2.selectbox("District 2", list(data.keys()), index=1, key="d2")
    comp_df = all_df[all_df["District"].isin([d1, d2])].reset_index(drop=True)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    years2 = list(range(2001, 2052))
    def series_fn(name):
        v = data[name]
        g = ((v[1]/v[0]) ** (1/10) - 1)
        return [round(int(v[0] * (1+g) ** (y-2001)) / 1000000, 2) for y in years2]
    comp_chart = pd.DataFrame({"Year": years2, d1: series_fn(d1), d2: series_fn(d2)})
    st.plotly_chart(px.line(comp_chart, x="Year", y=[d1, d2], title=d1 + " vs " + d2 + " till 2051 in Million"), use_container_width=True)
    a = all_df[all_df["District"] == d1].iloc[0]
    b = all_df[all_df["District"] == d2].iloc[0]
    st.success(f"Faster Growing: {d1 if a['Growth %']>b['Growth %'] else d2} | Higher Literacy: {d1 if a['Literacy %']>b['Literacy %'] else d2} | Better Sex Ratio: {d1 if a['Sex Ratio']>b['Sex Ratio'] else d2}")

with tab7:
    st.header("AI Advanced Lab")
    st.subheader("1. K-Means AI Clustering of Districts")
    cdf2 = all_df[~all_df["District"].isin(["Karnataka", "India"])].copy()
    X = cdf2[["Growth %", "Literacy %", "Sex Ratio"]]
    X_scaled = StandardScaler().fit_transform(X)
    cdf2["Cluster"] = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(X_scaled)
    names = cdf2.groupby("Cluster")["Growth %"].mean().sort_values(ascending=False).index.tolist()
    label_map = {names[0]: "Fast Growing", names[1]: "Medium Growing", names[2]: "Slow Growing"}
    cdf2["Category"] = cdf2["Cluster"].map(label_map)
    st.plotly_chart(px.scatter(cdf2, x="Literacy %", y="Growth %", color="Category", text="District", title="AI Groups Districts Automatically"), use_container_width=True)
    kmeans_df = cdf2[["District", "2011 Population", "2026 Current", "Growth %", "Literacy %", "Category"]].sort_values("Growth %", ascending=False).reset_index(drop=True)
    st.dataframe(kmeans_df, use_container_width=True, hide_index=True)
    st.write("K-Means is Unsupervised ML. Features are StandardScaled before clustering.")
    st.subheader("2. Smart City Planner for " + place)
    if place in ["India", "Karnataka"]:
        st.info("Smart City Planner is for districts only. Please select a district like Bidar or Mysuru.")
    else:
        schools = st.number_input("Current Schools", 100, 10000, 500, key="sch")
        hospitals = st.number_input("Current Hospital Beds", 100, 50000, 2000, key="hosp")
        need_schools = predict(2031) // 5000
        need_beds = predict(2031) // 1000
        cc1, cc2 = st.columns(2)
        cc1.metric("Schools Needed in 2031", f"{need_schools:,}", f"Shortage {max(0, need_schools-schools):,}")
        cc2.metric("Hospital Beds Needed in 2031", f"{need_beds:,}", f"Shortage {max(0, need_beds-hospitals):,}")
    st.subheader("3. What-If Simulator")
    birth = st.slider("Birth Rate %", 0.5, 3.0, 1.8, 0.1, key="birth")
    death = st.slider("Death Rate %", 0.1, 1.5, 0.7, 0.1, key="death")
    mig2 = st.slider("Extra Migration per Year", -10000, 50000, 0, 1000, key="mig2")
    net = (birth - death) / 100
    base2026 = predict(2026)
    result = int(base2026 * (1 + net) ** 5 + mig2 * 5)
    st.success(f"If birth rate is {birth}% and death rate is {death}%, {place} population in 2031 will be {fmt(result)}")
    st.subheader("4. Outlier Detection using Z-Score")
    cdf2["Z-Score"] = (cdf2["Growth %"] - cdf2["Growth %"].mean()) / cdf2["Growth %"].std()
    out_df = cdf2[abs(cdf2["Z-Score"]) > 2][["District", "2011 Population", "Growth %", "Z-Score"]].reset_index(drop=True)
    if len(out_df) == 0:
        st.write("No district has Z-Score above 2.")
    else:
        st.dataframe(out_df, use_container_width=True, hide_index=True)
    st.write("Z-Score above 2 means abnormal district. Bengaluru Urban is an outlier because of job migration.")

st.sidebar.info("Population Census AI Predictor | Real Data + Machine Learning + Statistics")
