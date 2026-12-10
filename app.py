import sqlite3 as sql
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Student Performance Analytics and Management System", layout="wide")
st.title("Student Performance Analytics and Management System")

df = pd.read_csv("StudentPerformanceFactors.csv")
raw = df.copy()

for col in df.columns:
    if df[col].dtype in ["int64", "float64"]:
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

df["Study_Efficiency"] = df["Exam_Score"] / df["Hours_Studied"]

def cat(x):
    if x >= 80:
        return "Excellent"
    elif x >= 60:
        return "Good"
    else:
        return "Needs Improvement"

df["Performance_Category"] = df["Exam_Score"].apply(cat)

st.sidebar.header("Filters")
gdr = st.sidebar.multiselect("Gender", df["Gender"].unique(), default=df["Gender"].unique())
pin = st.sidebar.multiselect("Parental Involvement", df["Parental_Involvement"].unique(), default=df["Parental_Involvement"].unique())
res = st.sidebar.multiselect("Access to Resources", df["Access_to_Resources"].unique(), default=df["Access_to_Resources"].unique())
mot = st.sidebar.multiselect("Motivational Level", df["Motivation_Level"].unique(), default=df["Motivation_Level"].unique())

flt = df[
    (df["Gender"].isin(gdr)) &
    (df["Parental_Involvement"].isin(pin)) &
    (df["Access_to_Resources"].isin(res)) &
    (df["Motivation_Level"].isin(mot))
]
st.sidebar.caption(f"Showing {len(flt)} of {len(df)} students")

con = sql.connect("student_preformance.db", check_same_thread=False)
cur = con.cursor()
cur.execute("""
CREATE TABLE IF NOT EXISTS student (
    sid INTEGER PRIMARY KEY,
    gender TEXT,
    age INTEGER,
    hours_studied INTEGER,
    attendance INTEGER,
    exam_score INTEGER
)
""")
con.commit()

cur.execute("SELECT COUNT(*) FROM student")
if cur.fetchone()[0] == 0:
    rows = []
    for i, r in df.iterrows():
        rows.append((i + 1, r["Gender"], None, int(r["Hours_Studied"]), int(r["Attendance"]), int(r["Exam_Score"])))
    cur.executemany("INSERT INTO student (sid, gender, age, hours_studied, attendance, exam_score) VALUES (?, ?, ?, ?, ?, ?)", rows)
    con.commit()

t1, t2, t3 = st.tabs(["Numpy & Pandas", "Data Exploration & Visualization", "Database Programming & GUI"])

with t1:
    with st.container(border=True):
        st.subheader("First 10 Student Records")
        st.dataframe(raw.head(10))

    with st.container(border=True):
        st.subheader("Dataset Information")
        st.write("Shape:", raw.shape)
        inf = pd.DataFrame({"Type": raw.dtypes.astype(str), "Non-Null": raw.count()})
        st.dataframe(inf)

    with st.container(border=True):
        st.subheader("Missing Values")
        c1, c2 = st.columns(2)
        with c1:
            st.write("Before Handling")
            st.write(raw.isnull().sum())
        with c2:
            st.write("After Handling")
            st.write(df.isnull().sum())

    with st.container(border=True):
        st.subheader("Numpy Calculations")
        scr = np.array(df["Exam_Score"])
        hrs = np.array(df["Hours_Studied"])
        avg = np.mean(scr)
        med = np.median(scr)
        std = np.std(scr)
        mn = np.min(hrs)
        mx = np.max(hrs)
        cnt = np.sum(scr > 80)

        c1, c2, c3 = st.columns(3)
        c1.metric("Mean Exam Score", round(avg, 2), border=True)
        c2.metric("Median Exam Score", round(med, 2), border=True)
        c3.metric("Std Dev Exam Score", round(std, 2), border=True)

        c4, c5, c6 = st.columns(3)
        c4.metric("Min Hours Studied", int(mn), border=True)
        c5.metric("Max Hours Studied", int(mx), border=True)
        c6.metric("Students Above 80", int(cnt), border=True)

    with st.container(border=True):
        st.subheader("New Columns Preview")
        st.dataframe(df[["Hours_Studied", "Exam_Score", "Study_Efficiency", "Performance_Category"]].head(10))

with t2:
    st.subheader("Overall Student Statistics")
    if len(flt) > 0:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Exam Score", round(flt["Exam_Score"].mean(), 2),border=True)
        c2.metric("Avg Attendance", round(flt["Attendance"].mean(), 2),border=True)
        c3.metric("Avg Study Hours", round(flt["Hours_Studied"].mean(), 2),border=True)
        st.divider()

        st.subheader("Visualizations")
        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(6, 4))
                gen = flt.groupby("Gender")["Exam_Score"].mean()
                ax.bar(gen.index, gen.values, color=["teal", "coral"])
                ax.set_title("Average Exam Score by Gender", fontsize=14, fontweight="bold")
                ax.set_xlabel("Gender", fontsize=12)
                ax.set_ylabel("Average Exam Score", fontsize=12)
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with c2:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(6, 4))
                cats = flt["Performance_Category"].value_counts()
                cats = cats.reindex([k for k in ["Needs Improvement", "Good", "Excellent"] if k in cats.index])
                cmap = {"Good": "lightgreen", "Needs Improvement": "tomato", "Excellent": "gold"}
                cols = [cmap[k] for k in cats.index]
                exp = [0.2 if k == "Excellent" else 0 for k in cats.index]
                lbl = [f"{k}: {v / cats.sum() * 100:.1f}%" for k, v in cats.items()]
                ax.pie(cats.values, colors=cols, explode=exp, startangle=140)
                ax.legend(lbl, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(lbl), fontsize=12)
                ax.set_title("Performance Category Distribution", fontsize=14, fontweight="bold")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        c3, c4 = st.columns(2)
        with c3:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.hist(flt["Exam_Score"], bins=15, color="mediumpurple", edgecolor="black")
                ax.set_title("Distribution of Exam Scores", fontsize=14, fontweight="bold")
                ax.set_xlabel("Exam Score", fontsize=12)
                ax.set_ylabel("Count", fontsize=12)
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with c4:
            with st.container(border=True):
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.scatter(flt["Hours_Studied"], flt["Exam_Score"], color="darkorange", alpha=0.6)
                ax.set_title("Hours Studied vs Exam Score", fontsize=14, fontweight="bold")
                ax.set_xlabel("Hours Studied", fontsize=12)
                ax.set_ylabel("Exam Score", fontsize=12)
                ax.grid(alpha=0.3)
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

        with st.container(border=True):
            st.subheader("Average Exam Score by Parental Involvement")
            tbl = flt.groupby("Parental_Involvement")["Exam_Score"].mean().reset_index()
            st.dataframe(tbl, hide_index=True)

            csv = flt.to_csv(index=False)
        
        st.download_button("Download Filtered CSV", csv, "filtered_students.csv", "text/csv", type="primary")
    else:
        st.warning("No records match the selected filters.")

with t3:
    with st.container(border=True):
        op = st.radio("Choose Operation", ["Create", "Read", "Update", "Delete", "Search"], horizontal=True)
    st.divider()

    if op == "Create":
        st.subheader("Add New Student")
        with st.form("add_f"):
            c1, c2 = st.columns(2)
            g = c1.selectbox("Gender", ["Male", "Female"])
            a = c2.number_input("Age", min_value=5, max_value=100, value=18)
            c3, c4, c5 = st.columns(3)
            h = c3.number_input("Hours Studied", min_value=0, max_value=100, value=10)
            at = c4.number_input("Attendance", min_value=0, max_value=100, value=80)
            s = c5.number_input("Exam Score", min_value=0, max_value=100, value=70)
            ok = st.form_submit_button("Add Student", type="primary")
            if ok:
                cur.execute("SELECT IFNULL(MAX(sid), 0) + 1 FROM student")
                nid = cur.fetchone()[0]
                cur.execute("INSERT INTO student (sid, gender, age, hours_studied, attendance, exam_score) VALUES (?, ?, ?, ?, ?, ?)", (nid, g, int(a), int(h), int(at), int(s)))
                con.commit()
                st.success(f"Student added with ID {nid}")

    elif op == "Read":
        st.subheader("All Student Records")
        with st.container(border=True):
            dbf = pd.read_sql_query("SELECT * FROM student", con)
            st.dataframe(dbf, hide_index=True)

    elif op == "Update":
        st.subheader("Update Student")
        with st.form("upd_f"):
            c1, c2, c3 = st.columns(3)
            uid = c1.number_input("Student ID to Update", min_value=1, step=1)
            ug = c2.selectbox("New Gender", ["Male", "Female"])
            ua = c3.number_input("New Age", min_value=5, max_value=100, value=18)
            c4, c5, c6 = st.columns(3)
            uh = c4.number_input("New Hours Studied", min_value=0, max_value=100, value=10)
            uat = c5.number_input("New Attendance", min_value=0, max_value=100, value=80)
            us = c6.number_input("New Exam Score", min_value=0, max_value=100, value=70)
            ok = st.form_submit_button("Update Student", type="primary")
            if ok:
                cur.execute("UPDATE student SET gender = ?, age = ?, hours_studied = ?, attendance = ?, exam_score = ? WHERE sid = ?", (ug, int(ua), int(uh), int(uat), int(us), int(uid)))
                con.commit()
                if cur.rowcount > 0:
                    st.success("Student updated")
                    upd = pd.read_sql_query("SELECT * FROM student WHERE sid = ?", con, params=(int(uid),))
                    st.dataframe(upd, hide_index=True)
                else:
                    st.warning("Student ID not found")

    elif op == "Delete":
        st.subheader("Delete Student")
        with st.form("del_f"):
            did = st.number_input("Student ID to Delete", min_value=1, step=1)
            ok = st.form_submit_button("Delete Student", type="primary")
            if ok:
                cur.execute("DELETE FROM student WHERE sid = ?", (int(did),))
                con.commit()
                if cur.rowcount > 0:
                    st.success("Student deleted")
                else:
                    st.warning("Student ID not found")

    elif op == "Search":
        st.subheader("Search Student by ID")
        with st.form("src_f"):
            sid = st.number_input("Student ID", min_value=1, step=1)
            ok = st.form_submit_button("Search", type="primary")
            if ok:
                row = pd.read_sql_query("SELECT * FROM student WHERE sid = ?", con, params=(int(sid),))
                if len(row) > 0:
                    st.dataframe(row, hide_index=True)
                else:
                    st.warning("Student not found")
