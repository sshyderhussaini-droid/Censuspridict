import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Census Predictor", layout="wide")
st.title("Population Census Prediction")
st.write("Using Probability and Statistical Sampling - Bina sabko gine, population predict karo")

menu = st.sidebar.selectbox("Select Module", [
    "1. Census Predictor", "2. Sampling Simulator", 
    "3. Stratified Sampling", "4. Probability Calculator", "5. Confidence Interval"
])

# Fake population banao - 10000 log
np.random.seed(42)
population = pd.DataFrame({
    "Age": np.random.randint(1, 85, 10000),
    "Gender": np.random.choice(["Male", "Female"], 10000, p=[0.51, 0.49]),
    "Area": np.random.choice(["Urban", "Rural"], 10000, p=[0.35, 0.65]),
    "Literate": np.random.choice([1, 0], 10000, p=[0.74, 0.26]),
    "Income": np.random.randint(5000, 60000, 10000)
})

if menu == "1. Census Predictor":
    st.header("Formula: P(t) = P0 x (1+r)^t")
    city = st.selectbox("Select Place", ["Bidar District", "Karnataka", "India"])
    data = {"Bidar District": 1703300, "Karnataka": 61130704, "India": 1210854977}
    p0 = data[city]
    r = st.slider("Annual Growth Rate %", 0.1, 2.5, 1.1) / 100
    years = [2011, 2021, 2026, 2031, 2041]
    pops = [int(p0 * (1+r)**(y-2011)) for y in years]
    df = pd.DataFrame({"Year": years, "Predicted Population": pops})
    st.dataframe(df)
    fig, ax = plt.subplots()
    ax.plot(years, pops, marker='o')
    ax.set_title(city + " Population Prediction")
    ax.set_ylabel("Population")
    st.pyplot(fig)
    st.success(f"{city} 2011 me {p0:,} tha, 2026 me approx {pops[2]:,} hoga")

elif menu == "2. Sampling Simulator":
    st.header("Law of Large Numbers")
    st.write("Sample bada = Galti kam")
    true_mean = population["Age"].mean()
    st.write(f"Real Average Age (10000 logo ka): **{true_mean:.2f}**")
    n = st.select_slider("Sample Size", [10, 50, 100, 500, 1000, 5000])
    sample = population.sample(n)
    sample_mean = sample["Age"].mean()
    error = abs(sample_mean - true_mean) / true_mean * 100
    st.write(f"Sample Average Age ({n} logo ka): **{sample_mean:.2f}**")
    st.write(f"Error: **{error:.2f}%**")
    if error < 2:
        st.success("Bahut accurate! Isiliye census me sampling kaam karta hai")
    else:
        st.warning("Sample chota hai, isliye galti zyada hai. Sample badhao")

elif menu == "3. Stratified Sampling":
    st.header("Stratified Sampling - Urban/Rural alag alag")
    st.write("Bidar me 65% Rural, 35% Urban hai. Sample bhi waisa hi lena chahiye")
    total_sample = st.slider("Total Sample", 100, 1000, 500)
    urban_n = int(total_sample * 0.35)
    rural_n = total_sample - urban_n
    urban_sample = population[population.Area=="Urban"].sample(urban_n)
    rural_sample = population[population.Area=="Rural"].sample(rural_n)
    st.write(f"Urban Sample: {urban_n} log, Average Income: Rs.{urban_sample.Income.mean():.0f}")
    st.write(f"Rural Sample: {rural_n} log, Average Income: Rs.{rural_sample.Income.mean():.0f}")
    st.info("Agar sirf sheher se sample loge to pura district galat predict hoga. Isiliye Stratified Sampling best hai")

elif menu == "4. Probability Calculator":
    st.header("P(Event) = Favourable / Total")
    sample = population.sample(1000)
    p_female = (sample.Gender=="Female").mean()
    p_old = (sample.Age>60).mean()
    p_literate = sample.Literate.mean()
    st.write(f"P(Female) = {p_female:.2f} matlab 100 me se {int(p_female*100)} female")
    st.write(f"P(Age > 60) = {p_old:.2f}")
    st.write(f"P(Literate) = {p_literate:.2f}")
    st.success("Isi probability se sarkar school, hospital, pension plan karti hai")

elif menu == "5. Confidence Interval":
    st.header("95% Confidence Interval")
    st.write("Formula: Mean ± 1.96 x (StdDev / sqrt(n))")
    n = st.slider("Sample Size", 30, 2000, 500)
    sample = population.sample(n)
    mean = sample.Age.mean()
    std = sample.Age.std()
    margin = 1.96 * (std / np.sqrt(n))
    st.write(f"Sample Mean Age: {mean:.2f}")
    st.write(f"Margin of Error: ± {margin:.2f}")
    st.success(f"Hum 95% sure hai ki real average age {mean-margin:.2f} se {mean+margin:.2f} ke beech hai")
