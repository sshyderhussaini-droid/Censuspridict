"""Population Census Predictor. Run: streamlit run census_app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Population Census Predictor", layout="wide")

# name: (population 2001, population 2011, sex ratio, literacy %)
DATA = {
    "Bidar": (1502219, 1703300, 952, 71.0),
    "Bengaluru Urban": (6537124, 9621551, 908, 87.7),
    "Mysuru": (2641904, 3001127, 985, 72.8),
    "Kalaburagi": (2175404, 2566326, 962, 64.9),
    "Belagavi": (4214314, 4779661, 969, 73.5),
    "Hubballi-Dharwad": (1604236, 1847023, 960, 80.0),
    "Ballari": (2027140, 2452595, 978, 67.4),
    "Vijayapura": (1806918, 2177331, 960, 67.2),
    "Shivamogga": (1642911, 1752753, 995, 80.5),
    "Tumakuru": (2584711, 2678980, 984, 75.1),
    "Raichur": (1669282, 1928812, 992, 59.6),
    "Hassan": (1721644, 1776421, 1010, 76.1),
    "Mandya": (1763705, 1805769, 995, 70.1),
    "Kolar": (1387115, 1540231, 979, 74.4),
    "Davanagere": (1790238, 1945497, 967, 75.7),
    "Chitradurga": (1512088, 1660378, 969, 73.7),
    "Bagalkot": (1651892, 1889752, 980, 68.8),
    "Gadag": (971835, 1064570, 982, 75.1),
    "Haveri": (1439129, 1597668, 970, 77.4),
    "Koppal": (1191211, 1389920, 986, 67.3),
    "Yadgir": (956180, 1174271, 982, 51.8),
    "Chikkaballapur": (1149246, 1255104, 968, 69.8),
    "Ramanagara": (1015276, 1082739, 976, 69.2),
    "Chamarajanagar": (965462, 1020791, 989, 61.4),
    "Dakshina Kannada": (1897360, 2089649, 1018, 88.6),
    "Udupi": (1112959, 1177361, 1094, 86.2),
    "Uttara Kannada": (1353644, 1437169, 987, 84.1),
    "Kodagu": (548561, 554519, 1019, 82.6),
    "Chikkamagaluru": (1140905, 1137961, 1008, 79.2),
    "Karnataka": (52850562, 61095297, 973, 75.4),
    "India": (1028737436, 1210854977, 943, 74.0),
}
AGGREGATES = ["Karnataka", "India"]
# Assumed 2026 estimates (not census counts)
ESTIMATE_2026 = {"India": 1_482_344_000, "Karnataka": 67_000_000}
YEARS = np.arange(2001, 2052)


def cagr(name):
    p2001, p2011 = DATA[name][:2]
    return (p2011 / p2001) ** 0.1 - 1


def default_rate(name):
    return 0.0089 if name == "India" else cagr(name)


def forecast(name, years, rate, migration=0):
    """One model used everywhere, so cards, charts and tables always agree.

    Past years interpolate between known points. Future years compound from
    the latest point, plus yearly net migration from that point onward.
    """
    known = {2001: DATA[name][0], 2011: DATA[name][1]}
    if name in ESTIMATE_2026:
        known[2026] = ESTIMATE_2026[name]
    base_year = max(known)
    years = np.asarray(years)
    past = np.exp(np.interp(years, list(known), np.log(list(known.values()))))
    ahead = np.maximum(years - base_year, 0)
    future = known[base_year] * (1 + rate) ** ahead + migration * ahead
    return np.where(years <= base_year, past, future)


def logistic(name, years, rate, capacity_factor=1.4):
    """Illustrative S-curve from 2026 whose starting growth matches `rate`."""
    p0 = float(forecast(name, 2026, rate))
    k = p0 * capacity_factor
    intrinsic = np.log1p(rate) / (1 - p0 / k)
    t = np.asarray(years) - 2026
    return k / (1 + (k / p0 - 1) * np.exp(-intrinsic * t))


def fmt(n):
    n = int(round(float(n)))
    if abs(n) >= 10_000_000:
        return f"{n / 10_000_000:.2f} Crore"
    if abs(n) >= 100_000:
        return f"{n / 100_000:.2f} Lakh"
    return f"{n:,}"


def show(df):
    st.dataframe(df, use_container_width=True, hide_index=True)


def plot(fig):
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data
def summary_table():
    rows = []
    for name, (_, p2011, sex, lit) in DATA.items():
        p2026, p2031 = forecast(name, [2026, 2031], default_rate(name))
        rows.append({"District": name, "2011": p2011, "2026 est.": int(p2026),
                     "2031 forecast": int(p2031), "Growth %": round(cagr(name) * 100, 2),
                     "Literacy %": lit, "Sex ratio": sex})
    return pd.DataFrame(rows)


@st.cache_data
def synthetic_sample(name, size=20_000):
    """Made-up individuals for teaching statistics. Not census microdata."""
    _, _, sex, lit = DATA[name]
    rng = np.random.default_rng(list(name.encode()))
    peak = np.clip(28 - cagr(name) * 400, 12, 28)
    age = np.clip(rng.triangular(1, peak, 85, size).astype(int), 1, 84)
    female = rng.random(size) < sex / (1000 + sex)
    p_lit = np.clip(lit / 100 + np.where(female, -0.05, 0.05), 0.05, 0.98)
    literate = (rng.random(size) < p_lit) & (age >= 7)
    return pd.DataFrame({"Age": age, "Gender": np.where(female, "Female", "Male"),
                         "Literate": np.where(literate, "Yes", "No")})


# ---------- Tabs ----------
def dashboard(place, rate, migration):
    _, p2011, sex, lit = DATA[place]
    p2026, p2031, p2051 = forecast(place, [2026, 2031, 2051], rate, migration)
    cols = st.columns(4)
    cols[0].metric("2011 census", fmt(p2011))
    cols[1].metric("2026 estimate", fmt(p2026))
    cols[2].metric("2031 forecast", fmt(p2031))
    cols[3].metric("Sex ratio / literacy", f"{sex} / {lit}%")

    df = pd.DataFrame({"Year": YEARS})
    for label, factor in [("Low", 0.6), ("Medium", 1.0), ("High", 1.5)]:
        df[label] = forecast(place, YEARS, rate * factor, migration).round().astype(int)
    plot(px.line(df, x="Year", y=["Low", "Medium", "High"],
                 labels={"value": "Population", "variable": "Scenario"},
                 title=f"{place}: forecast scenarios"))

    report = (f"POPULATION REPORT: {place}\n2011 census: {fmt(p2011)}\n"
              f"2026 estimate: {fmt(p2026)}\n2031 forecast: {fmt(p2031)}\n"
              f"2051 forecast: {fmt(p2051)}\nGrowth rate: {rate:.2%}\n"
              f"Net migration per year: {migration:,}\n")
    left, right = st.columns(2)
    left.download_button("Download report", report, f"{place}_report.txt")
    right.download_button("Download data (CSV)", df.to_csv(index=False), f"{place}_forecast.csv")


def models(place, rate, migration):
    st.warning("Only two census points (2001 and 2011) are available, so no model's "
               "accuracy can be tested here. Treat these as scenarios.")
    years = np.array([2021, 2026, 2031, 2041, 2051])
    p2001, p2011 = DATA[place][:2]
    df = pd.DataFrame({
        "Year": years,
        "Exponential": forecast(place, years, rate, migration),
        "Logistic (illustrative)": logistic(place, years, rate),
        "Linear trend": p2011 + (p2011 - p2001) / 10 * (years - 2011),
    })
    show(df.set_index("Year").map(fmt).reset_index())
    plot(px.line(df, x="Year", y=df.columns[1:], labels={"value": "Population", "variable": "Model"}))
    st.caption("Exponential: constant % growth. Logistic: slows toward an assumed limit "
               "(1.4 × the 2026 value, no migration). Linear: same number added each year.")


def comparison():
    table = summary_table()
    query = st.text_input("Search district")
    view = table[table["District"].str.contains(query, case=False, regex=False)]
    show(view.sort_values("Growth %", ascending=False))
    districts = table[~table["District"].isin(AGGREGATES)]
    plot(px.bar(districts.nlargest(10, "Growth %"), x="District", y="Growth %",
                title="10 fastest growing districts (2001–2011)"))
    plot(px.scatter(districts, x="Literacy %", y="Growth %", hover_name="District",
                    title="Literacy and growth"))
    corr = districts["Literacy %"].corr(districts["Growth %"])
    st.info(f"Correlation: {corr:.2f}. Correlation alone does not show that one causes the other.")


def statistics(place):
    st.caption("All results here use a synthetic (made-up) sample, not real census records.")
    pop = synthetic_sample(place)
    ages = pop["Age"].to_numpy()

    st.subheader("Sampling simulation")
    n = st.slider("Sample size", 100, 2000, 500)
    rng = np.random.default_rng(42)
    means = [rng.choice(ages, n, replace=False).mean() for _ in range(1000)]
    plot(px.histogram(x=means, labels={"x": "Mean age"}, title="Mean age across 1,000 samples"))
    st.write(f"Full mean: {ages.mean():.2f}. Average of sample means: {np.mean(means):.2f}.")

    st.subheader("Probability and confidence interval")
    s = pop.sample(1000, random_state=42)
    cols = st.columns(3)
    cols[0].metric("P(female)", f"{(s['Gender'] == 'Female').mean():.2f}")
    cols[1].metric("P(literate, age 7+)", f"{(s.loc[s['Age'] >= 7, 'Literate'] == 'Yes').mean():.2f}")
    cols[2].metric("P(age over 60)", f"{(s['Age'] > 60).mean():.2f}")
    low, high = stats.t.interval(0.95, len(s) - 1, loc=s["Age"].mean(), scale=stats.sem(s["Age"]))
    st.write(f"95% confidence interval for mean age: {low:.1f} to {high:.1f} years.")

    st.subheader("Chi-square: literacy and gender (age 7+)")
    adults = pop[pop["Age"] >= 7]
    table = pd.crosstab(adults["Gender"], adults["Literate"])
    chi2, p, _, _ = stats.chi2_contingency(table)
    st.dataframe(table)
    st.write(f"Chi-square = {chi2:.2f}, p-value = {p:.3g}")
    st.info("The gender gap was built into the synthetic data, so this demonstrates "
            "the test and is not a finding.")


def head_to_head():
    names = list(DATA)
    left, right = st.columns(2)
    a = left.selectbox("First place", names, index=0)
    b = right.selectbox("Second place", names, index=1)
    if a == b:
        st.info("Choose two different places.")
        return
    table = summary_table().set_index("District").loc[[a, b]]
    show(table.reset_index())
    df = pd.DataFrame({"Year": YEARS, a: forecast(a, YEARS, default_rate(a)),
                       b: forecast(b, YEARS, default_rate(b))})
    plot(px.line(df, x="Year", y=[a, b], labels={"value": "Population"}))
    for column, label in [("Growth %", "Faster growing"), ("Literacy %", "Higher literacy"),
                          ("Sex ratio", "Higher sex ratio")]:
        x, y = table[column]
        st.write(f"**{label}:** {'Tie' if x == y else table[column].idxmax()}")


def advanced(place, rate, migration):
    table = summary_table()
    districts = table[~table["District"].isin(AGGREGATES)].copy()

    st.subheader("District clusters (K-Means)")
    features = StandardScaler().fit_transform(districts[["Growth %", "Literacy %", "Sex ratio"]])
    labels = KMeans(n_clusters=3, random_state=42, n_init=10).fit_predict(features)
    districts["Cluster"] = [f"Group {i + 1}" for i in labels]
    plot(px.scatter(districts, x="Literacy %", y="Growth %", color="Cluster", hover_name="District"))
    st.caption("Average values of each group")
    show(districts.groupby("Cluster")[["Growth %", "Literacy %", "Sex ratio"]].mean().round(2).reset_index())

    st.subheader(f"Planner for {place}")
    p2031 = float(forecast(place, 2031, rate, migration))
    if place in AGGREGATES:
        st.info("Select a district to use the planner.")
    else:
        left, right = st.columns(2)
        schools = left.number_input("Current schools", 0, 100_000, 500)
        beds = right.number_input("Current hospital beds", 0, 100_000, 2000)
        per_school = left.number_input("People per school (assumption)", 500, 50_000, 5000)
        per_bed = right.number_input("People per bed (assumption)", 100, 10_000, 1000)
        for col, label, need, have in [(left, "Schools", p2031 / per_school, schools),
                                       (right, "Beds", p2031 / per_bed, beds)]:
            need = int(np.ceil(need))
            col.metric(f"{label} needed in 2031", f"{need:,}")
            col.write(f"Shortage: {max(0, need - have):,}")

    st.subheader("What-if: births, deaths, migration")
    birth = st.slider("Birth rate %", 0.5, 3.0, 1.8, 0.1)
    death = st.slider("Death rate %", 0.1, 1.5, 0.7, 0.1)
    moved = st.slider("Net migration per year", -20_000, 100_000, 0, 1000)
    result = float(forecast(place, 2026, rate, migration))
    for _ in range(5):
        result = result * (1 + (birth - death) / 100) + moved
    st.success(f"{place} in 2031: {fmt(result)}")

    st.subheader("Unusual districts (Z-score of growth)")
    g = districts["Growth %"]
    districts["Z-score"] = ((g - g.mean()) / g.std()).round(2)
    outliers = districts[districts["Z-score"].abs() > 2]
    if outliers.empty:
        st.write("No district is more than 2 standard deviations from the mean.")
    else:
        show(outliers[["District", "Growth %", "Z-score"]])


AGES = [f"{a}-{a+4}" for a in range(0, 80, 5)] + ["80+"]


@st.cache_data
def cohorts(name, tfr):
    """Illustrative cohort model: {year: (male, female)} in 5-year age groups."""
    p2011, sex = DATA[name][1:3]
    surv_m = np.array([.985, .995, .994, .991, .988, .985, .981, .975, .965,
                       .950, .925, .888, .835, .755, .650, .520, .300])
    surv_f = np.minimum(surv_m * 1.012, .997)
    # Assumed 2011 shape: older groups are smaller through growth and mortality
    shape = np.exp(-max(cagr(name), .005) * np.arange(2.5, 85, 5))
    shape *= np.cumprod(np.r_[1, surv_m[:-1]])
    shape[-1] *= .7
    shape /= shape.sum()
    female = sex / (1000 + sex)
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


def pyramid(place, rate, migration):
    left, right = st.columns(2)
    year = left.select_slider("Year", list(range(2011, 2052, 5)), 2026)
    tfr = right.slider("Children per woman", 1.0, 3.5, 1.7, 0.1)
    m, f = cohorts(place, tfr)[year]
    scale = float(forecast(place, year, rate, migration)) / (m.sum() + f.sum())
    m, f = m * scale, f * scale  # match the headline forecast
    total = m.sum() + f.sum()
    fig = go.Figure()
    for label, values, sign, color in [("Male", m, -1, "#2a6f97"), ("Female", f, 1, "#c8553d")]:
        fig.add_bar(y=AGES, x=sign * values / total * 100, name=label, orientation="h",
                    marker_color=color, customdata=[fmt(v) for v in values],
                    hovertemplate="%{y}: %{customdata}")
    limit = max(m.max(), f.max()) / total * 110
    ticks = np.linspace(-limit, limit, 5)
    fig.update_layout(barmode="relative", height=600, title=f"{place}, {year}",
                      yaxis_title="Age", xaxis=dict(title="% of population", tickvals=ticks,
                      ticktext=[f"{abs(t):.1f}" for t in ticks]))
    plot(fig)
    both = m + f
    young, working, old = both[:3].sum(), both[3:12].sum(), both[12:].sum()
    cols = st.columns(4)
    cols[0].metric("Age 0-14", f"{young / total:.1%}")
    cols[1].metric("Age 15-59", f"{working / total:.1%}")
    cols[2].metric("Age 60+", f"{old / total:.1%}")
    cols[3].metric("Dependents per 100 working", f"{(young + old) / working * 100:.0f}")
    st.info("Age structure is modelled from assumed survival and fertility rates. "
            "It is not census age data.")
    df = pd.DataFrame({"Age": AGES, "Male": m.round(), "Female": f.round()})
    st.download_button("Download pyramid (CSV)", df.to_csv(index=False), f"{place}_{year}_pyramid.csv")


def main():
    st.title("Population Census Predictor")
    st.caption("Census 2001 and 2011 data with forecasting, statistics and clustering")

    place = st.sidebar.selectbox("District or region", list(DATA))
    # key includes the place, so each place starts at its own default rate
    rate = st.sidebar.slider("Growth rate %", -0.5, 5.0, round(default_rate(place) * 100, 2),
                             0.01, key=f"rate_{place}") / 100
    migration = st.sidebar.slider("Extra net migration per year", -20_000, 100_000, 0, 1000)
    st.sidebar.success(f"2001–2011 growth: {cagr(place):.2%} a year")

    tabs = st.tabs(["Dashboard", "Forecast to 2051", "All districts",
                    "Statistics lab", "Head to head", "Advanced lab", "Age pyramid"])
    with tabs[0]:
        dashboard(place, rate, migration)
    with tabs[1]:
        models(place, rate, migration)
    with tabs[2]:
        comparison()
    with tabs[3]:
        statistics(place)
    with tabs[4]:
        head_to_head()
    with tabs[5]:
        advanced(place, rate, migration)
    with tabs[6]:
        pyramid(place, rate, migration)


main()
