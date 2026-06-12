import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from pathlib import Path

st.set_page_config(page_title="AI Campus Final Heavy Report", layout="wide")

df = pd.read_csv("final_dataset.csv")
df["Risk_Status"] = np.where(df["At_Risk"] == 1, "High Risk", "Safe")
df["Placement_Result"] = np.where(df["Placed"] == 1, "Placed", "Not Placed")
df["Priority_Score"] = ((100 - df["Attendance_%"]) * 0.30 + (10 - df["CGPA"]) * 6 + (100 - df["Internal_Marks"]) * 0.18 + (100 - df["Assignment_%"]) * 0.16 + df["At_Risk"] * 22).round(1)

st.title("AI-Powered Campus Intelligence Dashboard")
st.caption("Final Heavy Report | Placement Analytics | AI Risk Monitoring | Performance Deep Dive")

with st.sidebar:
    st.header("Filters")
    semester = st.multiselect("Semester", sorted(df["Semester"].unique()), default=sorted(df["Semester"].unique()))
    month = st.multiselect("Month", sorted(df["Month"].unique()), default=sorted(df["Month"].unique()))
    placement = st.multiselect("Placement Status", sorted(df["Placement_Status"].unique()), default=sorted(df["Placement_Status"].unique()))
    training = st.multiselect("Training Status", sorted(df["Training_Status"].unique()), default=sorted(df["Training_Status"].unique()))
    risk = st.multiselect("Risk Status", sorted(df["Risk_Status"].unique()), default=sorted(df["Risk_Status"].unique()))
    min_cgpa = st.slider("Minimum CGPA", 0.0, 10.0, 0.0, 0.1)
    min_attendance = st.slider("Minimum Attendance", 0, 100, 0, 1)

f = df[
    df["Semester"].isin(semester) &
    df["Month"].isin(month) &
    df["Placement_Status"].isin(placement) &
    df["Training_Status"].isin(training) &
    df["Risk_Status"].isin(risk) &
    (df["CGPA"] >= min_cgpa) &
    (df["Attendance_%"] >= min_attendance)
]

c1,c2,c3,c4,c5,c6 = st.columns(6)
c1.metric("Total Students", len(f))
c2.metric("Placement Rate", f"{(f['Placed'].mean()*100 if len(f) else 0):.1f}%")
c3.metric("Avg CGPA", f"{(f['CGPA'].mean() if len(f) else 0):.2f}")
c4.metric("Avg Attendance", f"{(f['Attendance_%'].mean() if len(f) else 0):.1f}%")
c5.metric("High Risk", int(f["At_Risk"].sum()) if len(f) else 0)
c6.metric("Avg Package", f"{(f['Package_LPA'].mean() if len(f) else 0):.2f} LPA")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Executive Overview", "Placement Analytics", "AI Risk Monitoring", "Performance Deep Dive", "ML Insights"])

with tab1:
    a,b = st.columns(2)
    with a:
        st.plotly_chart(px.line(f.groupby("Month", as_index=False)["Attendance_%"].mean(), x="Month", y="Attendance_%", markers=True, title="Attendance Trend"), use_container_width=True)
    with b:
        st.plotly_chart(px.pie(f, names="Placement_Status", hole=.55, title="Placement Distribution"), use_container_width=True)
    st.plotly_chart(px.bar(f.groupby("Semester", as_index=False)["CGPA"].mean(), x="Semester", y="CGPA", title="Average CGPA by Semester"), use_container_width=True)

with tab2:
    st.plotly_chart(px.scatter(f, x="CGPA", y="Package_LPA", color="Risk_Status", size="Attendance_%", hover_data=["Student_ID","Placement_Status","Semester"], title="CGPA vs Package Map"), use_container_width=True)
    a,b = st.columns(2)
    with a:
        st.plotly_chart(px.bar(f.groupby("Training_Status", as_index=False)["Package_LPA"].mean(), x="Training_Status", y="Package_LPA", title="Package by Training Status"), use_container_width=True)
    with b:
        st.plotly_chart(px.box(f, x="Placement_Result", y="Mock_Interview_Score", color="Placement_Result", title="Mock Interview Impact"), use_container_width=True)

with tab3:
    risk_students = f[f["At_Risk"] == 1].sort_values("Priority_Score", ascending=False)
    st.subheader("At-Risk Student Watchlist")
    st.dataframe(risk_students[["Student_ID","Semester","Attendance_%","CGPA","Internal_Marks","Assignment_%","Priority_Score"]], use_container_width=True)
    st.plotly_chart(px.scatter(f, x="Attendance_%", y="CGPA", color="Risk_Status", size="Priority_Score", hover_data=["Student_ID"], title="Intervention Priority Matrix"), use_container_width=True)

with tab4:
    a,b = st.columns(2)
    with a:
        st.plotly_chart(px.histogram(f, x="Internal_Marks", title="Internal Marks Distribution"), use_container_width=True)
    with b:
        st.plotly_chart(px.histogram(f, x="Assignment_%", title="Assignment Performance Distribution"), use_container_width=True)
    st.dataframe(f.sort_values("Priority_Score", ascending=False), use_container_width=True)

with tab5:
    img = Path("feature_importance.png")
    if img.exists():
        st.image(str(img), caption="Feature Importance for At-Risk Student Prediction")
    st.markdown("""
    ### Viva Explanation
    My role was to design the dashboard and deployment module. I converted machine learning outputs into an interactive decision-support dashboard with placement analytics, student performance tracking, AI risk monitoring and intervention planning.
    """)
