"""Census Studio. Run: streamlit run census_studio.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Census Studio", layout="wide")

# name: (pop 2001, pop 2011, females per 1000 males, literacy %)
DATA = {
    "Bidar": (1502219, 1703300, 952, 71.0), "Bengaluru Urban": (6537124, 9621551, 908, 87.7),
    "Mysuru": (2641904, 3001127, 985, 72.8), "Kalaburagi": (2175404, 2566326, 962, 64.9),
    "Belagavi": (4214314, 4779661, 969, 73.5), "Hubballi-Dharwad": (1604236, 1847023, 960, 80.0),
    "Ballari": (2027140, 2452595, 978, 67.4), "Vijayapura": (1806918, 2177331, 960, 67.2),
    "Shivamogga": (1642911, 1752753, 995, 80.5), "Tumakuru": (2584711, 2678980, 984, 75.1),
    "Raichur": (1669282, 1928812, 992, 59.6), "Hassan": (1721644, 1776421, 1010, 76.1),
    "Mandya": (1763705, 1805769, 995, 70.1), "Kolar": (1387115, 1540231, 979, 74.4),
    "Davanagere": (1790238, 1945497, 967, 75.7), "Chitradurga": (1512088, 1660378, 969, 73.7),
    "Bagalkot": (1651892, 1889752, 980, 68.8), "Gadag": (971835, 1064570, 982, 75.1),
    "Haveri": (1439129, 1597668, 970, 77.4), "Koppal": (1191211, 1389920, 986, 67.3),
    "Yadgir": (956180, 1174271, 982, 51.8), "Chikkaballapur": (1149246, 1255104, 968, 69.8),
    "Ramanagara": (1015276, 1082739, 976, 69.2), "Chamarajanagar": (965462, 1020791, 989, 61.4),
    "Dakshina Kannada": (1897360, 2089649, 1018, 88.6), "Udupi": (1112959, 1177361, 1094, 86.2),
    "Uttara Kannada": (1353644, 1437169, 987, 84.1), "Kodagu": (548561, 554519, 1019, 82.6),
    "Chikkamagaluru": (1140905, 1137961, 1008, 79.2),
    "Karnataka": (52850562, 61095297, 973, 75.4), "India": (1028737436, 1210854977, 943, 74.0),
}
ESTIMATE_2026 = {"India": 1_482_344_000, "Karnataka": 67_000_000}  # assumed, not census counts
AGGREGATES = list(ESTIMATE_2026)
AGES = [f"{a}-{a+4}" for a in range(0, 80, 5)] + ["80+"]
YEARS = list(range(2001, 2052))


def cagr(name):
    p1, p2 = DATA[name][:2]
    return (p2 / p1) ** 0.1 - 1


def default_rate(name):
    return 0.0089 if name == "India" else cagr(name)


def forecast(name, year, rate=None, migration=0):
    """Geometric interpolation between known points, then projection from the last one."""
    rate = default_rate(name) if rate is None else rate
    p2001, p2011 = DATA[name][:2]
    if year <= 2011:
        return p2001 * (p2011 / p2001) ** ((year - 2001) / 10)
    base_year, base = 2011, p2011
    if name in ESTIMATE_2026:
        base_year, base = 2026, ESTIMATE_2026[name]
        if year <= base_year:
            return p2011 * (base / p2011) ** ((year - 2011) / 15)
    n = year - base_year
    return max(0, base * (1 + rate) ** n + migration * n)


def fmt(n):
    if abs(n) >= 1e7:
        return f"{n/1e7:,.2f} Cr"
    if abs(n) >= 1e5:
        return f"{n/1e5:,.2f} Lakh"
    return f"{n:,.0f}"


@st.cache_data
def cohort_projection(name, tfr):
    """Illustrative cohort model: {year: (male, female)} in 5-year age groups."""
    p2011, ratio = DATA[name][1], DATA[name][2]
    surv_m = np.array([.985, .995, .994, .991, .988, .985, .981, .975,
                       .965, .950, .925, .888, .835, .755, .650, .520, .300])
    surv_f = np.minimum(surv_m * 1.012, .997)
    # Assumed 2011 shape: older groups are smaller through growth and mortality
    shape = np.exp(-max(cagr(name), .005) * np.arange(2.5, 85, 5))
    shape *= np.cumprod(np.r_[1, surv_m[:-1]])
    shape[-1] *= .7
    shape /= shape.sum()
    female = ratio / (1000 + ratio)
    m, f = p2011 * (1 - female) * shape, p2011 * female * shape
    out = {2011: (m, f)}
    for year in range(2016, 2052, 5):
        births = f[3:10].sum() * tfr / 7  # women aged 15-49, over 5 years
        new_m, new_f = np.zeros(17), np.zeros(17)
        new_m[1:], new_f[1:] = m[:-1] * surv_m[:-1], f[:-1] * surv_f[:-1]
        new_m[-1] += m[-1] * surv_m[-1]
        new_f[-1] += f[-1] * surv_f[-1]
        new_m[0], new_f[0] = births * .515 * .97, births * .485 * .97
        m, f = new_m, new_f
        out[year] = (m, f)
    return out


@st.cache_data
def district_table():
    return pd.DataFrame([
        {"District": name, "Pop 2011": p2, "Pop 2026": round(forecast(name, 2026)),
         "Pop 2031": round(forecast(name, 2031)), "Growth %": round(cagr(name) * 100, 2),
         "Literacy %": lit, "Sex Ratio": ratio}
        for name, (_, p2, ratio, lit) in DATA.items()])


@st.cache_data
def synthetic_sample(name, size=20000):
    ratio, lit = DATA[name][2:]
    rng = np.random.default_rng(list(DATA).index(name))
    m, f = cohort_projection(name, 1.8)[2011]
    group = rng.choice(17, size, p=(m + f) / (m + f).sum())
    age = group * 5 + rng.integers(0, 5, size)
    female = rng.random(size) < ratio / (1000 + ratio)
    p_lit = np.clip(lit / 100 + np.where(female, -.05, .05), 0, .98)
    literate = (age >= 7) & (rng.random(size) < p_lit)
    return pd.DataFrame({"Age": age, "Gender": np.where(female, "Female", "Male"),
                         "Literate": np.where(literate, "Yes", "No")})


def show(fig):
    st.plotly_chart(fig, use_container_width=True)


def table(df):
    st.dataframe(df, use_container_width=True, hide_index=True)


place = st.sidebar.selectbox("District / region", list(DATA))
rate = st.sidebar.slider("Growth rate % per year", -1.0, 5.0, round(default_rate(place) * 100, 2),
                         0.01, key=f"r_{place}") / 100
migration = st.sidebar.number_input("Net migration per year", -100000, 200000, 0, 5000)


def pred(year):
    return forecast(place, year, rate, migration)


p2001, p2011, sex_ratio, literacy = DATA[place]
districts = district_table().query("District not in @AGGREGATES").copy()

st.title("Census Studio")
st.caption("2001 and 2011 census figures with scenario projections. Later years are estimates.")
tabs = st.tabs(["Dashboard", "Age pyramid", "Forecast", "Compare", "Statistics lab", "AI lab"])

with tabs[0]:
    c = st.columns(4)
    c[0].metric("2011 census", fmt(p2011), f"{(p2011/p2001-1)*100:.1f}% since 2001")
    c[1].metric("2026 estimate", fmt(pred(2026)))
    c[2].metric("2031 projection", fmt(pred(2031)))
    c[3].metric("Sex ratio / literacy", f"{sex_ratio} / {literacy}%")
    scen = pd.DataFrame({"Year": YEARS})
    for label, shift in (("Low", -.004), ("Medium", 0), ("High", .004)):
        scen[label] = [forecast(place, y, rate + shift, migration) for y in YEARS]
    show(px.line(scen, x="Year", y=["Low", "Medium", "High"], title=f"{place}: three scenarios",
                 labels={"value": "Population", "variable": "Scenario"}))
    st.download_button("Download scenarios (CSV)", scen.to_csv(index=False), f"{place}_scenarios.csv")

with tabs[1]:
    a, b = st.columns(2)
    year = a.select_slider("Year", list(range(2011, 2052, 5)), 2026)
    tfr = b.slider("Children per woman", 1.0, 3.5, 1.7, 0.1)
    m, f = cohort_projection(place, tfr)[year]
    scale = pred(year) / (m.sum() + f.sum())  # match the headline forecast
    m, f = m * scale, f * scale
    total = m.sum() + f.sum()
    fig = go.Figure()
    for label, vals, sign, color in (("Male", m, -1, "#2a6f97"), ("Female", f, 1, "#c8553d")):
        fig.add_bar(y=AGES, x=sign * vals / total * 100, name=label, orientation="h",
                    marker_color=color, customdata=[fmt(v) for v in vals],
                    hovertemplate="%{y}: %{customdata}")
    limit = max(m.max(), f.max()) / total * 110
    ticks = np.linspace(-limit, limit, 5)
    fig.update_layout(barmode="relative", height=600, title=f"{place}, {year}", yaxis_title="Age",
                      xaxis=dict(title="% of population", tickvals=ticks,
                                 ticktext=[f"{abs(t):.1f}" for t in ticks]))
    show(fig)
    both = m + f
    young, working, old = both[:3].sum(), both[3:12].sum(), both[12:].sum()
    k = st.columns(4)
    k[0].metric("Age 0-14", f"{young/total:.1%}")
    k[1].metric("Age 15-59", f"{working/total:.1%}")
    k[2].metric("Age 60+", f"{old/total:.1%}")
    k[3].metric("Dependents per 100 working", f"{(young+old)/working*100:.0f}")
    st.info("Ages are modelled from assumed survival and fertility rates, not census age data.")

with tabs[2]:
    years = [2021, 2026, 2031, 2041, 2051]
    cap = st.slider("Logistic ceiling (times 2011 population)", 1.2, 3.0, 1.8, 0.1)
    K = p2011 * cap
    g = max(cagr(place), .001)
    models = pd.DataFrame({
        "Year": years,
        "Geometric": [pred(y) for y in years],
        "Linear": [p2011 + (p2011 - p2001) / 10 * (y - 2011) for y in years],
        "Logistic": [K / (1 + (cap - 1) * np.exp(-g * cap / (cap - 1) * (y - 2011))) for y in years],
    })
    show(px.line(models, x="Year", y=["Geometric", "Linear", "Logistic"], markers=True))
    table(models.round(0))
    actual = districts["Pop 2011"].to_numpy()
    start = np.array([DATA[d][0] for d in districts["District"]])
    ratios = actual / start
    guess = start * (ratios.sum() - ratios) / (len(ratios) - 1)
    st.metric("Average error: a district's 2011 predicted from the others' growth",
              f"{np.mean(np.abs(guess - actual) / actual):.2%}")
    st.caption("This is a simple check. Two census points cannot validate a long forecast.")

with tabs[3]:
    picks = st.multiselect("Districts to compare", list(DATA), ["Bidar", "Mysuru"])
    if picks:
        lines = pd.DataFrame({"Year": YEARS, **{d: [forecast(d, y) for y in YEARS] for d in picks}})
        show(px.line(lines, x="Year", y=picks, labels={"value": "Population", "variable": "Region"}))
        table(district_table().query("District in @picks"))
    st.subheader("All districts")
    table(district_table().sort_values("Growth %", ascending=False))
    show(px.bar(districts.nlargest(10, "Growth %"), x="District", y="Growth %", title="Top 10 by growth"))

with tabs[4]:
    st.caption("Uses a synthetic sample, so results show the method, not real findings.")
    sample = synthetic_sample(place)
    n = st.slider("Sample size", 100, 5000, 500, 100)
    rng = np.random.default_rng(1)
    ages = sample["Age"].to_numpy()
    means = [rng.choice(ages, n, replace=False).mean() for _ in range(1000)]
    show(px.histogram(x=means, title="Mean age across 1,000 samples", labels={"x": "Mean age"}))
    one = sample.sample(n, random_state=42)
    low, high = stats.t.interval(.95, n - 1, loc=one["Age"].mean(), scale=stats.sem(one["Age"]))
    st.write(f"95% confidence interval for mean age: **{low:.1f} to {high:.1f}** (true: {ages.mean():.1f})")
    st.write(f"P(female) = {(one['Gender']=='Female').mean():.2f}, "
             f"P(literate, age 7+) = {(one.loc[one['Age']>=7, 'Literate']=='Yes').mean():.2f}")
    adults = sample[sample["Age"] >= 7]
    cross = pd.crosstab(adults["Gender"], adults["Literate"])
    chi2, p, _, _ = stats.chi2_contingency(cross)
    st.dataframe(cross)
    st.write(f"Chi-square = {chi2:.1f}, p = {p:.2g}. The gender gap was built into the sample.")

with tabs[5]:
    st.subheader("District clusters (K-Means)")
    X = StandardScaler().fit_transform(districts[["Growth %", "Literacy %", "Sex Ratio"]])
    k_count = st.slider("Number of clusters", 2, 6, 3)
    labels = KMeans(k_count, random_state=42, n_init=10).fit_predict(X)
    districts["Cluster"] = [f"Group {i+1}" for i in labels]
    show(px.scatter(districts, x="Literacy %", y="Growth %", color="Cluster", hover_name="District"))
    st.caption(f"Silhouette score: {silhouette_score(X, labels):.2f} (closer to 1 means clearer groups)")

    st.subheader("Outliers (growth Z-score above 2)")
    z = stats.zscore(districts["Growth %"].to_numpy(), ddof=1)
    table(districts.assign(Z=z.round(2))[np.abs(z) > 2][["District", "Growth %", "Z"]])

    if place not in AGGREGATES:
        st.subheader(f"Planner for {place}, 2031")
        a, b = st.columns(2)
        schools = a.number_input("Current schools", 0, 20000, 500)
        beds = b.number_input("Current hospital beds", 0, 100000, 2000)
        a.metric("School shortage (1 per 5,000)", f"{max(0, int(pred(2031)/5000) - schools):,}")
        b.metric("Bed shortage (1 per 1,000)", f"{max(0, int(pred(2031)/1000) - beds):,}")

    st.subheader("What if")
    birth = st.slider("Birth rate %", 0.5, 3.0, 1.6, 0.1)
    death = st.slider("Death rate %", 0.1, 1.5, 0.7, 0.1)
    result = pred(2026) * (1 + (birth - death) / 100) ** 5 + migration * 5
    st.metric(f"{place} in 2031", fmt(result), fmt(result - pred(2026)) + " vs 2026")
    
