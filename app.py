
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

st.set_page_config(page_title="AirSense ML", page_icon="🌿", layout="wide")
BASE = Path(__file__).resolve().parent

@st.cache_data
def load_data():
    d = pd.read_csv(BASE / "data" / "processed_air_quality.csv")
    d["DateTime"] = pd.to_datetime(d["DateTime"], errors="coerce")
    return d

@st.cache_resource
def load_model():
    return joblib.load(BASE / "models" / "best_air_quality_classifier.joblib")

with open(BASE / "models" / "project_metadata.json") as f:
    META = json.load(f)

df = load_data()
model = load_model()
features = META["features"]
pollutants = META["pollutants"]

st.markdown("""
<style>
:root{
 --bg:#f8f7ff;--surface:#ffffff;--soft:#f1edff;--primary:#7c5cff;
 --primary2:#9a84ff;--dark:#2c2740;--muted:#7a7290;--border:#e6e0ff;
}
.stApp{background:var(--bg);}
.block-container{
    max-width:1480px;
    padding-top:4rem !important;
    padding-bottom:2rem;
}
[data-testid="stSidebar"]{background:#fcfbff;border-right:1px solid var(--border);}
[data-testid="stSidebar"]>div:first-child{padding-top:1rem;}
.brand{
 background:linear-gradient(135deg,#7656f5,#a28dff);
 border-radius:18px;padding:18px 16px;margin-bottom:18px;
 box-shadow:0 8px 22px rgba(124,92,255,.18);
}
.brand h3{color:white;margin:0;font-size:1.4rem;}
.brand p{color:rgba(255,255,255,.82);font-size:.78rem;margin:3px 0 0;}
[data-testid="stSidebar"] .stButton>button{
 width:100%;min-height:45px;border:0;border-radius:12px;background:transparent;
 color:#5c5375;text-align:left;justify-content:flex-start;font-weight:650;
 padding-left:14px;margin-bottom:4px;box-shadow:none;
}
[data-testid="stSidebar"] .stButton>button:hover{
 background:#ece7ff;color:#6547dc;border:0;
}
[data-testid="stSidebar"] .stButton>button:focus{box-shadow:none;}
.page-title{
    font-size:1.82rem;
    font-weight:900;
    color:var(--dark);
    margin-top:0;
    margin-bottom:6px;
    line-height:1.3;
}
.page-sub{color:var(--muted);font-size:.92rem;margin-bottom:1rem;}
.metric-card{
 background:white;border:1px solid var(--border);border-radius:18px;padding:18px;
 min-height:112px;box-shadow:0 7px 22px rgba(88,70,150,.06);
}
.metric-icon{
 width:34px;height:34px;border-radius:10px;background:var(--soft);
 display:flex;align-items:center;justify-content:center;color:#684bdc;margin-bottom:11px;
}
.metric-label{font-size:.75rem;color:var(--muted);font-weight:750;text-transform:uppercase;letter-spacing:.5px;}
.metric-value{font-size:1.65rem;font-weight:900;color:var(--dark);margin-top:4px;}
.result-card{
 background:linear-gradient(135deg,#fff,#f2eeff);border:1px solid #dbd1ff;
 border-radius:22px;padding:30px;text-align:center;box-shadow:0 10px 30px rgba(124,92,255,.12);
}
.result-small{font-size:.78rem;color:var(--muted);font-weight:800;letter-spacing:.7px;}
.result-main{font-size:2.45rem;font-weight:950;color:#684bdc;margin:8px 0;}
.result-msg{color:#665e78;font-size:1rem;}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div{
 border-radius:12px!important;border-color:#ded7f8!important;background:white!important;
}
.stButton>button[kind="primary"]{
 width:100%;min-height:46px;border-radius:12px;border:0;color:white;font-weight:800;
 background:linear-gradient(135deg,#7656f5,#967dff);
 box-shadow:0 7px 18px rgba(124,92,255,.22);
}
.stButton>button[kind="primary"]:hover{background:#684bdc;color:white;border:0;}
[data-testid="stDataFrame"]{border:1px solid var(--border);border-radius:14px;overflow:hidden;}
hr{border-color:var(--border);}
</style>
""", unsafe_allow_html=True)

PURPLES = ["#7656f5", "#9c86ff", "#beaefe", "#684bdc", "#dcd3ff"]
CONDITION_COLORS = {"Healthy":"#9b86ff","Moderate":"#7c5cff","Harmful":"#5f43d4"}

def metric(icon, label, value):
    return f"""
    <div class="metric-card">
      <div class="metric-icon">{icon}</div>
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
    </div>
    """

def chart_layout(fig, height=360):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#514961",
        margin=dict(l=15,r=15,t=55,b=15)
    )
    fig.update_xaxes(gridcolor="#eee9ff")
    fig.update_yaxes(gridcolor="#eee9ff")
    return fig

def condition_message(label):
    if label == "Healthy":
        return "Pollution levels resemble the cleaner historical conditions in this dataset."
    if label == "Moderate":
        return "Pollution is elevated compared with cleaner historical records."
    return "Pollution levels resemble the highest historical pollution range in this dataset."

# Button navigation: no radio controls
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

with st.sidebar:
    st.markdown("""
    <div class="brand">
      <h3>AirSense ML</h3>
      <p>Air Quality Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("▦   Dashboard", key="nav1"):
        st.session_state.page = "Dashboard"
    if st.button("✦   Predict Air Quality", key="nav2"):
        st.session_state.page = "Predict Air Quality"
    if st.button("⌁   Pollution Analytics", key="nav3"):
        st.session_state.page = "Pollution Analytics"
    if st.button("▥   Model Performance", key="nav4"):
        st.session_state.page = "Model Performance"
    if st.button("☷   Dataset Explorer", key="nav5"):
        st.session_state.page = "Dataset Explorer"

    st.markdown("---")
    st.caption("Machine Learning Project")
    st.caption("UCI Air Quality Dataset")

page = st.session_state.page

if page == "Dashboard":
    st.markdown('<div class="page-title">Air Quality Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Pollution overview and environmental insights</div>', unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    with c1: st.markdown(metric("▦","Total Records",f"{len(df):,}"),unsafe_allow_html=True)
    with c2: st.markdown(metric("◉","Average CO",f"{df['CO(GT)'].mean():.2f}"),unsafe_allow_html=True)
    with c3: st.markdown(metric("◎","Average NO₂",f"{df['NO2(GT)'].mean():.1f}"),unsafe_allow_html=True)
    with c4:
        hp=(df["Air_Quality_Condition"]=="Harmful").mean()*100
        st.markdown(metric("▲","High Pollution",f"{hp:.1f}%"),unsafe_allow_html=True)

    left,right = st.columns([1,1.75])

    with left:
        counts=df["Air_Quality_Condition"].value_counts().reset_index()
        counts.columns=["Condition","Records"]
        fig=px.pie(
            counts,names="Condition",values="Records",hole=.64,
            title="Air Quality Distribution",color="Condition",
            color_discrete_map=CONDITION_COLORS
        )
        fig.update_layout(legend_orientation="h")
        st.plotly_chart(chart_layout(fig),use_container_width=True)

    with right:
        trend_cols=[c for c in ["CO(GT)","C6H6(GT)","NOx(GT)","NO2(GT)"] if c in df.columns]
        trend=(df.dropna(subset=["DateTime"]).set_index("DateTime")[trend_cols].resample("7D").mean().reset_index())
        long=trend.melt("DateTime",var_name="Pollutant",value_name="Average")
        fig=px.line(long,x="DateTime",y="Average",color="Pollutant",
                    title="Weekly Pollutant Trends",color_discrete_sequence=PURPLES)
        fig.update_layout(legend_orientation="h")
        st.plotly_chart(chart_layout(fig),use_container_width=True)

    a,b=st.columns([1.25,1])
    with a:
        h=df.dropna(subset=["DateTime"]).copy()
        h["Hour"]=h["DateTime"].dt.hour
        hourly=h.groupby("Hour")[["NO2(GT)","CO(GT)"]].mean().reset_index()
        fig=px.line(hourly,x="Hour",y=["NO2(GT)","CO(GT)"],markers=True,
                    title="Average Pollution by Hour",color_discrete_sequence=PURPLES[:2])
        fig.update_layout(legend_orientation="h")
        st.plotly_chart(chart_layout(fig,330),use_container_width=True)

    with b:
        env_cols=[c for c in ["T","RH","AH"] if c in df.columns]
        env=df[env_cols].mean().reset_index()
        env.columns=["Feature","Average"]
        fig=px.bar(env,x="Feature",y="Average",color="Feature",
                   title="Environmental Conditions",color_discrete_sequence=PURPLES)
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_layout(fig,330),use_container_width=True)

elif page == "Predict Air Quality":
    st.markdown('<div class="page-title">Predict Air Quality</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Enter pollutant and environmental readings</div>', unsafe_allow_html=True)

    labels={
        "CO(GT)":"Carbon Monoxide (CO)",
        "NMHC(GT)":"NMHC",
        "C6H6(GT)":"Benzene (C6H6)",
        "NOx(GT)":"Nitrogen Oxides (NOx)",
        "NO2(GT)":"Nitrogen Dioxide (NO₂)",
        "T":"Temperature",
        "RH":"Relative Humidity",
        "AH":"Absolute Humidity"
    }
    inputs={}
    col1,col2=st.columns(2)
    for i,c in enumerate(features):
        with (col1 if i%2==0 else col2):
            inputs[c]=st.number_input(
                labels.get(c,c),
                value=float(META["feature_defaults"].get(c,0)),
                step=0.1,key=f"input_{c}"
            )

    if st.button("Predict Air Quality",type="primary"):
        Xnew=pd.DataFrame([inputs],columns=features)
        pred=model.predict(Xnew)[0]
        confidence=max(model.predict_proba(Xnew)[0])*100 if hasattr(model,"predict_proba") else None

        st.markdown("<br>",unsafe_allow_html=True)
        st.markdown(
            f'<div class="result-card"><div class="result-small">PREDICTED AIR QUALITY CONDITION</div>'
            f'<div class="result-main">{pred.upper()}</div>'
            f'<div class="result-msg">{condition_message(pred)}</div></div>',
            unsafe_allow_html=True
        )
        if confidence is not None:
            st.caption(f"Model confidence: {confidence:.1f}%")

        high=[c for c in pollutants if c in inputs and inputs[c] > META["reference"][c]["p80"]]
        if high:
            st.warning("Higher-than-usual pollutant inputs: "+", ".join(high))

        st.info("Project-specific Healthy / Moderate / Harmful classification based on the UCI dataset; not official AQI.")

elif page == "Pollution Analytics":
    st.markdown('<div class="page-title">Pollution Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Explore pollutant distributions and relationships</div>', unsafe_allow_html=True)

    p=st.selectbox("Choose pollutant",pollutants)
    a,b=st.columns(2)
    with a:
        fig=px.histogram(df,x=p,nbins=45,color="Air_Quality_Condition",
                         title=f"{p} Distribution by Condition",color_discrete_map=CONDITION_COLORS)
        st.plotly_chart(chart_layout(fig),use_container_width=True)
    with b:
        fig=px.scatter(df,x="T",y=p,color="Air_Quality_Condition",
                       title=f"{p} vs Temperature",opacity=.55,color_discrete_map=CONDITION_COLORS)
        st.plotly_chart(chart_layout(fig),use_container_width=True)

    corr=df[features].corr()
    fig=px.imshow(corr,text_auto=".2f",aspect="auto",title="Feature Correlation",
                  color_continuous_scale=["#f5f2ff","#b9a8ff","#684bdc"])
    st.plotly_chart(chart_layout(fig,560),use_container_width=True)

elif page == "Model Performance":
    st.markdown('<div class="page-title">Model Performance</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Compare classification algorithms</div>', unsafe_allow_html=True)

    metrics=pd.read_csv(BASE/"model_metrics.csv")
    best=metrics.sort_values("F1_Score",ascending=False).iloc[0]

    c1,c2,c3,c4=st.columns(4)
    with c1: st.markdown(metric("★","Best Model",best["Model"]),unsafe_allow_html=True)
    with c2: st.markdown(metric("✓","Accuracy",f"{best['Accuracy']:.3f}"),unsafe_allow_html=True)
    with c3: st.markdown(metric("◎","Precision",f"{best['Precision']:.3f}"),unsafe_allow_html=True)
    with c4: st.markdown(metric("◆","F1 Score",f"{best['F1_Score']:.3f}"),unsafe_allow_html=True)

    selected_metric=st.selectbox("Compare by metric",["Accuracy","Precision","Recall","F1_Score"])
    fig=px.bar(metrics,x="Model",y=selected_metric,color="Model",
               title=f"Model Comparison — {selected_metric}",color_discrete_sequence=PURPLES)
    fig.update_layout(showlegend=False)
    st.plotly_chart(chart_layout(fig,420),use_container_width=True)
    st.dataframe(metrics,use_container_width=True,hide_index=True)

else:
    st.markdown('<div class="page-title">Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Explore cleaned records used by the model</div>', unsafe_allow_html=True)

    selected=st.multiselect("Air quality condition",["Healthy","Moderate","Harmful"],
                            default=["Healthy","Moderate","Harmful"])
    st.dataframe(df[df["Air_Quality_Condition"].isin(selected)],
                 use_container_width=True,height=620)
    st.caption("Original -200 readings were treated as missing values.")
