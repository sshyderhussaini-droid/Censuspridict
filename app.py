import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Census AI Predictor", layout="wide")
st.title("🇮🇳 Census AI Predictor - Advanced")
st.write("Probability + Statistical Sampling + Machine Learning")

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

menu = st.sidebar.selectbox("Module", [
    "Dashboard", "AI Prediction (3 Models)", "Age Pyramid",
    "Monte Carlo Simulation", "Sampling Lab", "Probability & CI"
])

place = st.sidebar.selectbox("Select Place", list(districts.keys()))
p0 = districts[place]
r = st.sidebar.slider("Growth Rate %", 0.1, 2.5, 1.1)/100
pred_2026 = int(p0*(1+r)**15)

if menu == "Dashboard":
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("2011 Population", f"{p0:,}")
    c2.metric("2026 Predicted", f"{pred_2026:,}", f"+{pred_2026-p0:,}")
    c3.metric("Literacy Rate", "74%")
    c4.metric("Urban Population", "35%")
    years = list(range(2011,2042))
    pops = [int(p0*(1+r)**(y-2011)) for y in years]
    df = pd.DataFrame({"Year":years,"Population":pops})
    st.plotly_chart(px.line(df,x="Year",y="Population",title=place+" Growth 2011-2041"),use_container_width=True)
    st.download_button("Download Report CSV", df.to_csv(index=False), "census_report.csv")

elif menu == "AI Prediction (3 Models)":
    st.header("3 Models Compare Karo")
    years = np.array([1991,2001,2011]).reshape(-1,1)
    hist = np.array([p0*0.72, p0*0.86, p0])
    model = LinearRegression().fit(years,hist)
    future = np.array([2021,2026,2031,2041]).reshape(-1,1)
    linear = model.predict(future)
    expo = [p0*(1+r)**(y-2011) for y in [2021,2026,2031,2041]]
    K = p0*2.2
    logistic = [K/(1+((K-p0)/p0)*np.exp(-r*2*(y-2011))) for y in [2021,2026,2031,2041]]
    df = pd.DataFrame({"Year":[2021,2026,2031,2041],"Exponential":expo,"Logistic":logistic,"ML Regression":linear})
    st.dataframe(df.astype(int))
    st.plotly_chart(px.line(df,x="Year",y=df.columns[1:],title="Kaunsa Model Sahi Hai?"),use_container_width=True)
    st.info("Logistic model sabse sahi hai kyunki population hamesha badhti nahi, ek limit pe rukti hai. Japan me yahi hua.")

elif menu == "Age Pyramid":
    st.header("Age Pyramid - Census Report Wala Graph")
    bins = [0,10,20,30,40,50,60,70,85]
    labels = ["0-10","10-20","20-30","30-40","40-50","50-60","60-70","70+"]
    pop["AgeGroup"] = pd.cut(pop.Age,bins,labels=labels)
    pyramid = pop.groupby(["AgeGroup","Gender"],observed=True).size().unstack(fill_value=0)
    pyramid["Male"] = -pyramid["Male"]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=pyramid.index,x=pyramid["Male"],name="Male",orientation="h"))
    fig.add_trace(go.Bar(y=pyramid.index,x=pyramid["Female"],name="Female",orientation="h"))
    fig.update_layout(title=place+" Age Pyramid",barmode="overlay")
    st.plotly_chart(fig,use_container_width=True)
    st.write("Neeche chauda = bacche zyada, upar patla = budhe kam. India ka pyramid aisa hi hai.")

elif menu == "Monte Carlo Simulation":
    st.header("Monte Carlo - 1000 Baar Sampling")
    n = st.slider("Sample Size",100,2000,500)
    if st.button("Run 1000 Simulations"):
        means = [pop.sample(n).Age.mean() for _ in range(1000)]
        fig = px.histogram(x=means,title="1000 Baar Sample Liya, Average Age Har Baar")
        st.plotly_chart(fig,use_container_width=True)
        st.success(f"Real Average: {pop.Age.mean():.2f} | Simulation Average: {np.mean(means):.2f}")
        st.write("Graph beech me uncha hai matlab zyadatar baar sahi jawab milta hai. Yahi Probability hai.")

elif menu == "Sampling Lab":
    st.header("Sampling Lab - Galti Kitni Hogi?")
    for n in [10,100,500,1000,5000]:
        sample = pop.sample(n)
        error = abs(sample.Age.mean()-pop.Age.mean())/pop.Age.mean()*100
        st.write(f"Sample {n} log: Error = **{error:.2f}%**")
    st.success("Sample 1000 se upar error 1% se kam. Isiliye exit poll 10000 logo se crore ka result bata deta hai.")

elif menu == "Probability & CI":
    st.header("Probability + 95% Confidence Interval")
    sample = pop.sample(1000)
    st.write(f"P(Female) = {(sample.Gender=='Female').mean():.2f}")
    st.write(f"P(Literate) = {sample.Literate.mean():.2f}")
    st.write(f"P(Age > 60) = {(sample.Age>60).mean():.2f}")
    mean, std, n = sample.Age.mean(), sample.Age.std(), 1000
    margin = 1.96*std/np.sqrt(n)
    st.success(f"95% sure hai real average age {mean-margin:.1f} se {mean+margin:.1f} ke beech hai")

st.sidebar.info("Advanced Census Project | Python + ML + Statistics")

