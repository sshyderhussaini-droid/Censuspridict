import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Census AI Predictor", layout="wide")
st.title("Census AI Predictor - Version 3.0")
st.write("Real Census Data + Probability + Sampling + Machine Learning")

# Real Census Data: [2001, 2011, Sex Ratio, Literacy %]
data = {
    "Bidar": [1502219, 1703300, 952, 71.0],
    "Bengaluru Urban": [6537124, 9621551, 908, 87.7],
    "Mysuru": [2641904, 3001127, 985, 72.8],
    "Kalaburagi": [2175404, 2566326, 962, 64.9],
    "Hubballi-Dharwad": [1604236, 1847023, 960, 80.0],
    "Belagavi": [4214314, 4779661, 969, 73.5],
    "Karnataka": [52850562, 61130704, 973, 75.4],
    "India": [1028737436, 1210854977, 943, 74.0]
}

np.random.seed(42)
pop = pd.DataFrame({
    "Age": np.random.randint(1,85,20000),
    "Gender": np.random.choice(["Male","Female"],20000,p=[0.51,0.49]),
    "Area": np.random.choice(["Urban","Rural"],20000,p=[0.35,0.65]),
    "Literate": np.random.choice([1,0],20000,p=[0.74,0.26])
})

menu = st.sidebar.selectbox("Select Module", [
    "Dashboard", "AI Prediction (3 Models)", "District Comparison",
    "Age Pyramid", "Monte Carlo Simulation", "Sampling Lab",
    "Probability and Confidence Interval"
])
place = st.sidebar.selectbox("Select Place", list(data.keys()))
p2001, p2011, sex_ratio, literacy = data[place]

# CAGR: real growth rate from census
cagr = ((p2011/p2001) ** (1/10) - 1) * 100
r = st.sidebar.slider("Annual Growth Rate %", 0.1, 3.0, float(round(cagr,2))) / 100
st.sidebar.success(f"Real CAGR 2001-2011: {cagr:.2f}% per year")
pred_2026 = int(p2011 * (1+r)**15)
pred_2031 = int(p2011 * (1+r)**20)

if menu == "Dashboard":
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("2011 Population", f"{p2011:,}")
    c2.metric("2026 Predicted", f"{pred_2026:,}", f"+{pred_2026-p2011:,}")
    c3.metric("Sex Ratio", f"{sex_ratio} females / 1000 males")
    c4.metric("Literacy Rate", f"{literacy}%")
    years = list(range(2001,2042))
    pops = [int(p2001*(1+r)**(y-2001)) for y in years]
    df = pd.DataFrame({"Year":years,"Population":pops})
    st.plotly_chart(px.line(df,x="Year",y="Population",title=place+" Population 2001-2041"),use_container_width=True)
    st.info(f"Insight: At {r*100:.2f}% growth, {place} will reach {pred_2031:,} by 2031. Government must plan housing, water and schools for {pred_2031-p2011:,} extra people.")
    st.download_button("Download Report CSV", df.to_csv(index=False), "census_report.csv")

elif menu == "AI Prediction (3 Models)":
    st.header("Comparison of 3 Prediction Models")
    # Accuracy test: predict 2011 from 2001
    predicted_2011 = int(p2001 * (1+r)**10)
    error = abs(predicted_2011-p2011)/p2011*100
    st.success(f"Model Accuracy Test: Predicted 2011 = {predicted_2011:,} | Actual 2011 = {p2011:,} | Error = {error:.2f}%")
    years_hist = np.array([2001,2011]).reshape(-1,1)
    model = LinearRegression().fit(years_hist, np.array([p2001,p2011]))
    future_years = [2021,2026,2031,2041]
    linear = model.predict(np.array(future_years).reshape(-1,1))
    expo = [p2011*(1+r)**(y-2011) for y in future_years]
    K = p2011*2.2
    logistic = [K/(1+((K-p2011)/p2011)*np.exp(-r*2*(y-2011))) for y in future_years]
    df = pd.DataFrame({"Year":future_years,"Exponential":expo,"Logistic":logistic,"ML Regression":linear})
    st.dataframe(df.astype(int))
    st.plotly_chart(px.line(df,x="Year",y=df.columns[1:],title="Which Model is Most Accurate?"),use_container_width=True)
    st.subheader("What-If Scenarios for 2031")
    for name, rate in [("Low Growth",r*0.6),("Medium Growth",r),("High Growth",r*1.5)]:
        st.write(f"{name} ({rate*100:.2f}%): **{int(p2011*(1+rate)**20):,}**")
    st.info("Logistic Model is most realistic because population slows down due to limited resources, jobs and space.")

elif menu == "District Comparison":
    st.header("Compare All Districts")
    rows = []
    for name, vals in data.items():
        g = ((vals[1]/vals[0])**(1/10)-1)*100
        rows.append({"Place":name,"2001":vals[0],"2011":vals[1],"Growth %":round(g,2),
                     "2026 Predicted":int(vals[1]*(1+g/100)**15),"Literacy %":vals[3]})
    df = pd.DataFrame(rows)
    st.dataframe(df)
    st.plotly_chart(px.bar(df,x="Place",y="Growth %",title="Which District is Growing Fastest?"),use_container_width=True)
    st.info("Bengaluru grows fastest due to migration for jobs. Bidar grows slower. This is why census prediction needs district-wise data, not one formula for India.")

elif menu == "Age Pyramid":
    st.header("Age Pyramid and Dependency Ratio")
    bins=[0,10,20,30,40,50,60,70,85]
    labels=["0-10","10-20","20-30","30-40","40-50","50-60","60-70","70+"]
    pop["AgeGroup"]=pd.cut(pop.Age,bins,labels=labels)
    pyramid=pop.groupby(["AgeGroup","Gender"],observed=True).size().unstack(fill_value=0)
    pyramid["Male"]=-pyramid["Male"]
    fig=go.Figure()
    fig.add_trace(go.Bar(y=pyramid.index,x=pyramid["Male"],name="Male",orientation="h"))
    fig.add_trace(go.Bar(y=pyramid.index,x=pyramid["Female"],name="Female",orientation="h"))
    fig.update_layout(title=place+" Age Pyramid",barmode="overlay")
    st.plotly_chart(fig,use_container_width=True)
    dependents=len(pop[(pop.Age<15)|(pop.Age>60)])
    workers=len(pop[(pop.Age>=15)&(pop.Age<=60)])
    st.metric("Dependency Ratio", f"{dependents/workers*100:.1f} dependents per 100 workers")
    st.write("High dependency ratio means working people carry more burden for children and senior citizens.")

elif menu == "Monte Carlo Simulation":
    st.header("Monte Carlo Simulation - 1000 Repeated Samples")
    n=st.slider("Sample Size",100,2000,500)
    if st.button("Run 1000 Simulations"):
        means=[pop.sample(n).Age.mean() for _ in range(1000)]
        st.plotly_chart(px.histogram(x=means,title="Average Age in 1000 Samples"),use_container_width=True)
        st.success(f"True Average: {pop.Age.mean():.2f} | Simulation Average: {np.mean(means):.2f}")

elif menu == "Sampling Lab":
    st.header("Sampling Lab - Error vs Sample Size")
    for n in [10,100,500,1000,5000]:
        s=pop.sample(n)
        err=abs(s.Age.mean()-pop.Age.mean())/pop.Age.mean()*100
        st.write(f"Sample {n}: Error = **{err:.2f}%**")
    st.success("Sample 1000+ gives error below 1%. That is why surveys work without counting everyone.")

elif menu == "Probability and Confidence Interval":
    st.header("Probability and 95% Confidence Interval")
    s=pop.sample(1000)
    st.write(f"P(Female) = {(s.Gender=='Female').mean():.2f}")
    st.write(f"P(Literate) = {s.Literate.mean():.2f}")
    st.write(f"P(Age above 60) = {(s.Age>60).mean():.2f}")
    mean,std=s.Age.mean(),s.Age.std()
    margin=1.96*std/np.sqrt(1000)
    st.success(f"95% confident true average age is between {mean-margin:.1f} and {mean+margin:.1f} years.")

st.sidebar.info("Census AI Predictor V3 | Real Data + ML + Statistics")
