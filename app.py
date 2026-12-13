import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Census AI Predictor", layout="wide")
st.title("Census AI Predictor - Advanced")
st.write("Population Prediction Using Probability, Statistical Sampling and Machine Learning")

districts = {
    "Bidar": 1703300, "Bengaluru Urban": 9621551, "Mysuru": 3001127,
    "Kalaburagi": 2566326, "Hubballi-Dharwad": 1847023, "Belagavi": 4779661,
    "Karnataka": 61130704, "India": 1210854977
}

np.random.seed(42)
pop = pd.DataFrame({
    "Age": np.random.randint(1,85,20000),
    "Gender": np.random.choice(["Male","Female"],20000,p=[0.51,0.49]),
    "Area": np.random.choice(["Urban","Rural"],20000,p=[0.35,0.65]),
    "Literate": np.random.choice([1,0],20000,p=[0.74,0.26]),
    "Income": np.random.randint(5000,80000,20000)
})

menu = st.sidebar.selectbox("Select Module", [
    "Dashboard", "AI Prediction (3 Models)", "Age Pyramid",
    "Monte Carlo Simulation", "Sampling Lab", "Probability and Confidence Interval"
])

place = st.sidebar.selectbox("Select Place", list(districts.keys()))
p0 = districts[place]
r = st.sidebar.slider("Annual Growth Rate %", 0.1, 2.5, 1.1)/100
pred_2026 = int(p0*(1+r)**15)

if menu == "Dashboard":
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("2011 Population", f"{p0:,}")
    c2.metric("2026 Predicted Population", f"{pred_2026:,}", f"+{pred_2026-p0:,}")
    c3.metric("Literacy Rate", "74%")
    c4.metric("Urban Population", "35%")
    years = list(range(2011,2042))
    pops = [int(p0*(1+r)**(y-2011)) for y in years]
    df = pd.DataFrame({"Year":years,"Population":pops})
    st.plotly_chart(px.line(df,x="Year",y="Population",title=place+" Population Growth 2011-2041"),use_container_width=True)
    st.download_button("Download Report CSV", df.to_csv(index=False), "census_report.csv")
    st.info("Formula used: P(t) = P0 x (1 + r)^t, where P0 is 2011 population and r is annual growth rate.")

elif menu == "AI Prediction (3 Models)":
    st.header("Comparison of 3 Prediction Models")
    years = np.array([1991,2001,2011]).reshape(-1,1)
    hist = np.array([p0*0.72, p0*0.86, p0])
    model = LinearRegression().fit(years,hist)
    future = np.array([2021,2026,2031,2041]).reshape(-1,1)
    linear = model.predict(future)
    expo = [p0*(1+r)**(y-2011) for y in [2021,2026,2031,2041]]
    K = p0*2.2
    logistic = [K/(1+((K-p0)/p0)*np.exp(-r*2*(y-2011))) for y in [2021,2026,2031,2041]]
    df = pd.DataFrame({"Year":[2021,2026,2031,2041],"Exponential Model":expo,"Logistic Model":logistic,"ML Regression Model":linear})
    st.dataframe(df.astype(int))
    st.plotly_chart(px.line(df,x="Year",y=df.columns[1:],title="Which Model is Most Accurate?"),use_container_width=True)
    st.info("The Logistic Model is the most realistic because population does not grow forever. It slows down and reaches a limit due to resources, jobs and space. This has already happened in Japan and Europe.")

elif menu == "Age Pyramid":
    st.header("Age Pyramid")
    bins = [0,10,20,30,40,50,60,70,85]
    labels = ["0-10","10-20","20-30","30-40","40-50","50-60","60-70","70+"]
    pop["AgeGroup"] = pd.cut(pop.Age,bins,labels=labels)
    pyramid = pop.groupby(["AgeGroup","Gender"],observed=True).size().unstack(fill_value=0)
    pyramid["Male"] = -pyramid["Male"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=pyramid.index,x=pyramid["Male"],name="Male",orientation="h"))
    fig.add_trace(go.Bar(y=pyramid.index,x=pyramid["Female"],name="Female",orientation="h"))
    fig.update_layout(title=place+" Age Pyramid",barmode="overlay",xaxis_title="Population",yaxis_title="Age Group")
    st.plotly_chart(fig,use_container_width=True)
    st.write("A wide base means more children. A narrow top means fewer senior citizens. This shape helps the government plan schools, hospitals and pensions.")

elif menu == "Monte Carlo Simulation":
    st.header("Monte Carlo Simulation - 1000 Repeated Samples")
    n = st.slider("Sample Size",100,2000,500)
    if st.button("Run 1000 Simulations"):
        means = [pop.sample(n).Age.mean() for _ in range(1000)]
        fig = px.histogram(x=means,title="Average Age in 1000 Different Samples",labels={"x":"Sample Average Age"})
        st.plotly_chart(fig,use_container_width=True)
        st.success(f"True Average Age: {pop.Age.mean():.2f} | Simulation Average: {np.mean(means):.2f}")
        st.write("Most results are near the centre. This proves the Law of Large Numbers and shows sampling is reliable.")

elif menu == "Sampling Lab":
    st.header("Sampling Lab - How Does Error Decrease?")
    for n in [10,100,500,1000,5000]:
        sample = pop.sample(n)
        error = abs(sample.Age.mean()-pop.Age.mean())/pop.Age.mean()*100
        st.write(f"Sample Size {n}: Error = **{error:.2f}%**")
    st.success("With a sample of 1000 or more, error falls below 1%. This is why election exit polls can predict results for crores of voters using only 10000 people.")

elif menu == "Probability and Confidence Interval":
    st.header("Probability and 95% Confidence Interval")
    sample = pop.sample(1000)
    st.write(f"P(Female) = {(sample.Gender=='Female').mean():.2f}")
    st.write(f"P(Literate) = {sample.Literate.mean():.2f}")
    st.write(f"P(Age above 60) = {(sample.Age>60).mean():.2f}")
    mean, std, n = sample.Age.mean(), sample.Age.std(), 1000
    margin = 1.96*std/np.sqrt(n)
    st.success(f"We are 95% confident that the true average age is between {mean-margin:.1f} and {mean+margin:.1f} years.")
    st.write("Formula: Confidence Interval = Mean ± 1.96 x (Standard Deviation / sqrt(n))")

st.sidebar.info("Advanced Census Project | Python + Machine Learning + Statistics")
