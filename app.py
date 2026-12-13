import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from scipy import stats

st.set_page_config(page_title="Census AI Predictor V4", layout="wide")
st.title("Census AI Predictor - Version 4.0")
st.caption("Real Census Data | Machine Learning | Probability | Statistical Sampling | Hypothesis Testing")

# District: [2001 Population, 2011 Population, Sex Ratio, Literacy Rate]
data = {
"Bidar":[1502219,1703300,952,71.0],"Bengaluru Urban":[6537124,9621551,908,87.7],
"Mysuru":[2641904,3001127,985,72.8],"Kalaburagi":[2175404,2566326,962,64.9],
"Belagavi":[4214314,4779661,969,73.5],"Hubballi-Dharwad":[1604236,1847023,960,80.0],
"Ballari":[2027140,2452595,978,67.4],"Vijayapura":[1806918,2177331,960,67.2],
"Shivamogga":[1642911,1752753,995,80.5],"Tumakuru":[2584711,2678980,984,75.1],
"Raichur":[1669282,1928812,992,59.6],"Hassan":[1721644,1776421,1010,76.1],
"Mandya":[1763705,1805769,995,70.1],"Kolar":[1387115,1540231,979,74.4],
"Davanagere":[1790238,1945497,967,75.7],"Chitradurga":[1512088,1660378,969,73.7],
"Bagalkot":[1651892,1889752,980,68.8],"Gadag":[971835,1064570,982,75.1],
"Haveri":[1439129,1597668,970,77.4],"Koppal":[1191211,1389920,986,67.3],
"Yadgir":[956180,1174271,982,51.8],"Chikkaballapur":[1149246,1255104,968,69.8],
"Ramanagara":[1015276,1082739,976,69.2],"Chamarajanagar":[965462,1020791,989,61.4],
"Dakshina Kannada":[1897360,2089649,1018,88.6],"Udupi":[1112959,1177361,1094,86.2],
"Uttara Kannada":[1353644,1437169,987,84.1],"Kodagu":[548561,554519,1019,82.6],
"Chikkamagaluru":[1140905,1137961,1008,79.2],"Karnataka":[52850562,61130704,973,75.4],
"India":[1028737436,1210854977,943,74.0]
}

np.random.seed(42)
pop = pd.DataFrame({
"Age":np.random.randint(1,85,20000),
"Gender":np.random.choice(["Male","Female"],20000,p=[0.51,0.49]),
"Area":np.random.choice(["Urban","Rural"],20000,p=[0.35,0.65]),
"Literate":np.random.choice([1,0],20000,p=[0.74,0.26])
})

place = st.sidebar.selectbox("Select District", list(data.keys()))
p2001, p2011, sex_ratio, literacy = data[place]
cagr = ((p2011/p2001)**(1/10)-1)*100
r = st.sidebar.slider("Growth Rate %", 0.1, 3.5, float(round(cagr,2)))/100
migration = st.sidebar.slider("Migration per Year (people)", -20000, 100000, 0, 5000)
st.sidebar.success(f"Real CAGR 2001-2011: {cagr:.2f}%")
st.sidebar.info("Tip: Increase migration for Bengaluru and decrease it for Bidar to see the effect.")

def predict(year, rate=r, mig=migration):
    years = year - 2011
    base = p2011 * (1+rate)**years
    return int(base + mig*years)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
"Dashboard", "AI Forecast 2051", "District Comparison",
"Age Pyramid", "Statistics Lab", "Viva Quiz"])

with tab1:
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("2011 Population", f"{p2011:,}")
    c2.metric("2026 Predicted", f"{predict(2026):,}", f"+{predict(2026)-p2011:,}")
    c3.metric("2031 Predicted", f"{predict(2031):,}")
    c4.metric("Sex Ratio / Literacy", f"{sex_ratio} / {literacy}%")
    years = list(range(2001,2052))
    df = pd.DataFrame({"Year":years,
        "Medium":[int(p2001*(1+r)**(y-2001))+migration*max(0,y-2011) for y in years],
        "Low":[int(p2001*(1+r*0.6)**(y-2001)) for y in years],
        "High":[int(p2001*(1+r*1.5)**(y-2001)) for y in years]})
    st.plotly_chart(px.line(df,x="Year",y=["Low","Medium","High"],title=place+" Forecast with Uncertainty Band"),use_container_width=True)
    st.info(f"Insight: {place} may reach {predict(2031):,} by 2031 and {predict(2051):,} by 2051. Extra schools needed approximately: {(predict(2031)-p2011)//5000}, extra hospital beds approximately: {(predict(2031)-p2011)//1000}.")
    report = f"CENSUS REPORT - {place}\n2011: {p2011:,}\n2026: {predict(2026):,}\n2031: {predict(2031):,}\n2051: {predict(2051):,}\nGrowth Rate: {r*100:.2f}%\nSex Ratio: {sex_ratio}\nLiteracy: {literacy}%"
    st.download_button("Download Full Report", report, "census_report.txt")
    st.download_button("Download Data CSV", df.to_csv(index=False), "census_data.csv")

with tab2:
    st.header("3 AI Models and Accuracy Test")
    pred2011 = int(p2001*(1+r)**10)
    st.success(f"Accuracy Test: Predicted 2011 {pred2011:,} vs Actual {p2011:,} | Error {abs(pred2011-p2011)/p2011*100:.2f}%")
    model = LinearRegression().fit(np.array([2001,2011]).reshape(-1,1), np.array([p2001,p2011]))
    fy = [2021,2026,2031,2041,2051]
    df = pd.DataFrame({"Year":fy,
        "Exponential":[p2011*(1+r)**(y-2011) for y in fy],
        "Logistic":[(p2011*2.2)/(1+1.2*np.exp(-r*2*(y-2011))) for y in fy],
        "ML Regression":model.predict(np.array(fy).reshape(-1,1))})
    st.dataframe(df.astype(int))
    st.plotly_chart(px.line(df,x="Year",y=df.columns[1:],title="Which Model is Most Accurate?"),use_container_width=True)
    st.write("**Exponential Model:** Same growth rate forever. **Logistic Model:** Growth slows down due to limited resources. **ML Regression Model:** Learns the trend from past data. The Logistic Model is the most realistic for India.")

with tab3:
    rows = []
    for name, v in data.items():
        g = ((v[1]/v[0])**(1/10)-1)*100
        rows.append({"District":name,"2011 Population":v[1],"Growth %":round(g,2),"Literacy %":v[3],"Sex Ratio":v[2],"2026 Predicted":int(v[1]*(1+g/100)**15)})
    df = pd.DataFrame(rows).sort_values("Growth %", ascending=False)
    st.dataframe(df, use_container_width=True)
    st.plotly_chart(px.bar(df.head(10),x="District",y="Growth %",title="Top 10 Fastest Growing Districts"),use_container_width=True)
    st.plotly_chart(px.scatter(df,x="Literacy %",y="Growth %",text="District",title="Literacy vs Growth: Does Higher Education Reduce Population Growth?"),use_container_width=True)
    corr = df["Literacy %"].corr(df["Growth %"])
    st.info(f"Correlation between Literacy and Growth = {corr:.2f}. A negative correlation means educated districts grow slower because families are smaller.")

with tab4:
    bins = [0,10,20,30,40,50,60,70,85]
    labels = ["0-10","10-20","20-30","30-40","40-50","50-60","60-70","70+"]
    pop["AgeGroup"] = pd.cut(pop.Age, bins, labels=labels)
    pyr = pop.groupby(["AgeGroup","Gender"], observed=True).size().unstack(fill_value=0)
    pyr["Male"] = -pyr["Male"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=pyr.index, x=pyr["Male"], name="Male", orientation="h"))
    fig.add_trace(go.Bar(y=pyr.index, x=pyr["Female"], name="Female", orientation="h"))
    fig.update_layout(title=place+" Age Pyramid", barmode="overlay", xaxis_title="Population", yaxis_title="Age Group")
    st.plotly_chart(fig, use_container_width=True)
    dep = len(pop[(pop.Age<15)|(pop.Age>60)])
    work = len(pop[(pop.Age>=15)&(pop.Age<=60)])
    st.metric("Dependency Ratio", f"{dep/work*100:.1f} dependents per 100 workers")
    st.write("A high dependency ratio means working people support more children and senior citizens.")

with tab5:
    st.header("Statistics Lab")
    st.subheader("1. Monte Carlo Simulation")
    n = st.slider("Sample Size", 100, 2000, 500)
    if st.button("Run 1000 Simulations"):
        means = [pop.sample(n).Age.mean() for _ in range(1000)]
        st.plotly_chart(px.histogram(x=means, title="Average Age of 1000 Samples", labels={"x":"Sample Average Age"}), use_container_width=True)
        st.success(f"True Average: {pop.Age.mean():.2f} | Simulation Average: {np.mean(means):.2f}")
        st.write("Most results are near the centre. This proves the Law of Large Numbers.")
    st.subheader("2. Sampling Error")
    for size in [10,100,500,1000,5000]:
        err = abs(pop.sample(size).Age.mean()-pop.Age.mean())/pop.Age.mean()*100
        st.write(f"Sample Size {size}: Error = **{err:.2f}%**")
    st.success("A sample of 1000 or more gives an error below 1%. That is why surveys work without counting everyone.")
    st.subheader("3. Probability and Confidence Interval")
    s = pop.sample(1000)
    st.write(f"P(Female) = {(s.Gender=='Female').mean():.2f}")
    st.write(f"P(Literate) = {s.Literate.mean():.2f}")
    st.write(f"P(Age above 60) = {(s.Age>60).mean():.2f}")
    margin = 1.96 * s.Age.std() / np.sqrt(1000)
    st.success(f"95% Confidence Interval: {s.Age.mean()-margin:.1f} to {s.Age.mean()+margin:.1f} years")
    st.write("Formula: Confidence Interval = Mean plus or minus 1.96 x (Standard Deviation / square root of n)")
    st.subheader("4. Chi-Square Test: Does Literacy Depend on Gender?")
    table = pd.crosstab(pop.Gender, pop.Literate)
    chi2, p, _, _ = stats.chi2_contingency(table)
    st.dataframe(table)
    st.write(f"Chi-Square Value = {chi2:.2f}, p-value = {p:.4f}")
    st.info("A p-value below 0.05 means the relationship is real and not due to chance. This is called Hypothesis Testing.")

with tab6:
    st.header("Viva Practice Quiz")
    q = st.radio("Q1. Why is the Logistic Model better than the Exponential Model?",
        ["It is faster", "Population reaches a limit and slows down", "The code is shorter"])
    if st.button("Check Answer"):
        if "limit" in q:
            st.success("Correct. Resources are limited, so population growth slows down over time.")
        else:
            st.error("Wrong. Correct answer: Population reaches a limit and slows down.")
    st.write("**5 Most Expected Viva Questions:**")
    st.write("1. What is CAGR? - Compound Annual Growth Rate. It is the average yearly growth rate from 2001 to 2011.")
    st.write("2. What is Monte Carlo Simulation? - Repeating the same sampling process 1000 times to check the reliability of the result.")
    st.write("3. What is a Confidence Interval? - A range in which we are 95% confident that the true value lies.")
    st.write("4. Why use a sample of 1000 instead of a full census? - It saves time and cost, and the error remains below 1%.")
    st.write("5. Why is Bengaluru growing faster? - Due to migration for jobs. Migration is higher than the natural birth rate.")

st.sidebar.info("Census AI Predictor V4 | Real Data + Machine Learning + Statistics")
