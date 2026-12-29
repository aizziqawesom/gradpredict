"""GradPredict 3.0: decision support dashboard for graduate employment competitiveness.

Features:
  * prediction from six inputs with a 6-feature Random Forest
  * SHAP explanation of each prediction
  * radar profile and benchmarking against the data set, rule-based improvement plan, PDF report
  * what-if simulation, including the smallest change that moves a record up one class
  * prediction records kept per browser session (nothing is written to a shared file)
  * sample profiles, field notes and a user guide
  * position of each input against the training data set
  * batch prediction from a CSV file
  * downloadable result report
  * user rating of the system, 1 to 5 stars (see penilaian.py for where ratings are kept)

Run:
    streamlit run app.py
Requires outputs/gradpredict_model_v2.joblib produced by train_v2.py.
"""
import json
import io
from datetime import datetime
from html import escape
from itertools import combinations, product
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import penilaian
from soal_selidik import page_sus

BASE = Path(__file__).parent
MODEL_NAME = "gradpredict_model_v2.joblib"
# outputs/ in the full project folder; the deploy repo keeps the model next to app.py
MODEL_PATH = next((p for p in (BASE / "outputs" / MODEL_NAME, BASE / MODEL_NAME) if p.exists()),
                  BASE / "outputs" / MODEL_NAME)
RESULTS_PATH = next((p for p in (BASE / "outputs" / "results_train_v2.json", BASE / "results_train_v2.json") if p.exists()),
                    BASE / "results_train_v2.json")
DATA_PATH = next((p for p in (BASE / "data" / "graduate_employment_dataset.csv", BASE / "graduate_employment_dataset.csv")
                  if p.exists()), BASE / "graduate_employment_dataset.csv")
TZ = ZoneInfo("Asia/Kuala_Lumpur")
MAX_BATCH = 2000

# Suggested self-assessment rubric. The data set does not define what each level means.
RUBRIC = {
    "Programming_Skill": [("1–2", "Tiada atau sangat sedikit pengetahuan pengaturcaraan."),
                          ("3–4", "Memahami asas pengaturcaraan."),
                          ("5–6", "Mampu menghasilkan program ringkas dengan bantuan."),
                          ("7–8", "Mampu membangunkan projek secara berdikari."),
                          ("9–10", "Mahir membangunkan projek kompleks dan menyelesaikan masalah teknikal.")],
    "Communication_Skill": [("1–2", "Sangat sukar menyampaikan idea."),
                            ("3–4", "Kurang yakin berkomunikasi."),
                            ("5–6", "Mampu menyampaikan maklumat asas dengan jelas."),
                            ("7–8", "Yakin melakukan pembentangan dan perbincangan."),
                            ("9–10", "Sangat mahir menyampaikan idea dan berkomunikasi secara profesional.")],
    "Teamwork": [("1–2", "Sangat sukar bekerjasama dalam kumpulan."),
                 ("3–4", "Memerlukan bimbingan ketika bekerja dalam kumpulan."),
                 ("5–6", "Mampu melaksanakan tugasan berkumpulan."),
                 ("7–8", "Aktif bekerjasama dan menyelesaikan masalah bersama."),
                 ("9–10", "Mampu memimpin dan mengurus kerjasama kumpulan dengan berkesan.")],
    "Industry_Exposure": [("0", "Tiada pendedahan industri."),
                          ("1–2", "Pendedahan minimum melalui ceramah kerjaya."),
                          ("3–4", "Pernah menghadiri lawatan industri atau bengkel profesional."),
                          ("5–6", "Pernah menyertai projek atau program bersama industri."),
                          ("7–8", "Mempunyai pengalaman praktikal industri yang ketara."),
                          ("9–10", "Mempunyai pengalaman industri yang luas.")],
}
RUBRIC_CAVEAT = ("Panduan ini ialah cadangan rubrik, bukan skala rasmi yang disahkan oleh penerbit "
                 "set data Kaggle.")


def rubric_note(field):
    return "\n".join(f"- **{score}**: {text}" for score, text in RUBRIC[field])


# feature: (Malay label, kind, step, note)
FIELDS = {
    "GPA": ("GPA (skala 10)", "float", 0.1,
            "Purata nilai gred pada skala 10 mengikut set data (6.00–10.00). Ini BUKAN CGPA skala 4.00, "
            "jadi jangan masukkan nilai seperti 3.50."),
    "Programming_Skill": ("Kemahiran pengaturcaraan (1–10)", "int", 1, rubric_note("Programming_Skill")),
    "Communication_Skill": ("Kemahiran komunikasi (1–10)", "int", 1, rubric_note("Communication_Skill")),
    "Teamwork": ("Kerja berpasukan (1–10)", "int", 1, rubric_note("Teamwork")),
    "Internship_Count": ("Bilangan latihan industri", "int", 1,
                         "Bilangan latihan industri yang telah disiapkan (0–4, mengikut julat set data)."),
    "Industry_Exposure": ("Pendedahan industri (0–10)", "int", 1, rubric_note("Industry_Exposure")),
}
SHORT = {"GPA": "GPA", "Programming_Skill": "Pengaturcaraan", "Communication_Skill": "Komunikasi",
         "Teamwork": "Kerja berpasukan", "Internship_Count": "Latihan industri",
         "Industry_Exposure": "Pendedahan industri"}
ORDER = ["Low", "Medium", "High"]
SAMPLES = {
    "Contoh profil rendah": {"GPA": 6.2, "Programming_Skill": 1, "Communication_Skill": 2, "Teamwork": 1,
                             "Internship_Count": 0, "Industry_Exposure": 1},
    "Contoh profil sederhana": {"GPA": 8.0, "Programming_Skill": 5, "Communication_Skill": 6, "Teamwork": 5,
                                "Internship_Count": 2, "Industry_Exposure": 5},
    "Contoh profil tinggi": {"GPA": 9.5, "Programming_Skill": 9, "Communication_Skill": 9, "Teamwork": 9,
                             "Internship_Count": 4, "Industry_Exposure": 9},
}
CLASS_MS = {"Low": "Rendah (Low)", "Medium": "Sederhana (Medium)", "High": "Tinggi (High)"}
CLASS_COLOUR = {"Low": "#b5523b", "Medium": "#c98a1b", "High": "#2f7a5f"}
UP, DOWN = "#2f7a5f", "#b5523b"


# ---------------------------------------------------------------- model helpers
@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH) if DATA_PATH.exists() else None


@st.cache_data
def load_results():
    return json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else None


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


def to_frame(bundle, values):
    rows = values if isinstance(values, list) else [values]
    return pd.DataFrame([[r[f] for f in bundle["features"]] for r in rows], columns=bundle["features"])


def predict(bundle, values):
    m = bundle["model"]
    X = to_frame(bundle, values)
    pred = m.predict(X)[0]
    proba = dict(zip(m.classes_, m.predict_proba(X)[0]))
    return pred, proba


def explain(bundle, values, cls):
    """SHAP contribution of each feature to the probability of class `cls`."""
    m = bundle["model"]
    ex = load_explainer(m)
    X = to_frame(bundle, values)
    sv = np.asarray(ex.shap_values(X))
    j = list(m.classes_).index(cls)
    if sv.ndim == 3 and sv.shape[0] == len(X):      # (n, features, classes)
        contrib = sv[0, :, j]
    else:                                            # (classes, n, features)
        contrib = sv[j][0]
    base = np.ravel(ex.expected_value)[j]
    return dict(zip(bundle["features"], map(float, contrib))), float(base)


def validate(bundle, values):
    errors = {}
    for f, (lab, kind, *_rest) in FIELDS.items():
        v = values.get(f)
        if v is None:
            errors[f] = "Medan ini wajib diisi."
            continue
        lo, hi = bundle["feature_ranges"][f]
        if v < lo or v > hi:
            errors[f] = f"Nilai mesti antara {lo:g} dan {hi:g}."
    return errors


def smallest_change(bundle, values, max_features=3):
    """Search increases in up to `max_features` features that move the record up one class.

    The cost of a change is the sum of each increase divided by that feature's range, so a
    rise of one point on a 1–10 scale costs the same wherever it is made. Returns the three
    cheapest options at the smallest number of features that works, or [] if none is found.
    """
    pred, _ = predict(bundle, values)
    rank = ORDER.index(pred)
    if rank == len(ORDER) - 1:
        return pred, None, []
    target = ORDER[rank + 1]
    rng = bundle["feature_ranges"]
    steps = {}
    for f, (_, kind, *_r) in FIELDS.items():
        lo, hi = rng[f]
        cur = values[f]
        if kind == "float":
            step = 0.1 if max_features < 3 else 0.25
            opts = np.round(np.arange(cur + step, hi + 1e-9, step), 2)
        else:
            opts = np.arange(int(cur) + 1, int(hi) + 1)
        if len(opts):
            steps[f] = opts
    m = bundle["model"]
    for k in range(1, max_features + 1):
        cands = []
        for feats in combinations(steps, k):
            for combo in product(*(steps[f] for f in feats)):
                r = dict(values)
                for f, v in zip(feats, combo):
                    r[f] = float(v) if FIELDS[f][1] == "float" else int(v)
                cost = sum((r[f] - values[f]) / (rng[f][1] - rng[f][0]) for f in feats)
                cands.append((cost, feats, r))
        if not cands:
            continue
        X = to_frame(bundle, [c[2] for c in cands])
        preds = m.predict(X)
        probs = m.predict_proba(X)[:, list(m.classes_).index(target)]
        ok = [(c, p) for c, pr, p in zip(cands, preds, probs) if ORDER.index(pr) > rank]
        if ok:
            ok.sort(key=lambda t: (round(t[0][0], 6), -t[1]))
            out, seen = [], set()
            for (cost, feats, r), p in ok:
                if feats in seen:
                    continue
                seen.add(feats)
                out.append({"features": feats, "values": r, "cost": cost, "prob": float(p)})
                if len(out) == 3:
                    break
            return pred, target, out
    return pred, target, []


# ---------------------------------------------------------------- charts
def proba_chart(proba):
    pdf = pd.DataFrame({"Kelas": [CLASS_MS[c] for c in ORDER], "Kebarangkalian": [proba.get(c, 0.0) for c in ORDER]})
    return (alt.Chart(pdf).mark_bar()
            .encode(x=alt.X("Kebarangkalian:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    y=alt.Y("Kelas:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color("Kelas:N", legend=None,
                                    scale=alt.Scale(domain=list(pdf["Kelas"]),
                                                    range=[CLASS_COLOUR[c] for c in ORDER])),
                    tooltip=["Kelas", alt.Tooltip("Kebarangkalian:Q", format=".1%")])
            .properties(height=140))


def shap_chart(contrib, values):
    df = pd.DataFrame({"Ciri": [f"{SHORT[f]} = {values[f]:g}" for f in contrib],
                       "Sumbangan": list(contrib.values())})
    df["Arah"] = np.where(df["Sumbangan"] >= 0, "Menaikkan", "Menurunkan")
    return (alt.Chart(df).mark_bar()
            .encode(x=alt.X("Sumbangan:Q", title="Sumbangan kepada kebarangkalian kelas"),
                    y=alt.Y("Ciri:N", sort=alt.EncodingSortField("Sumbangan", op="sum", order="descending"),
                            title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False, labelFontSize=12)),
                    color=alt.Color("Arah:N", scale=alt.Scale(domain=["Menaikkan", "Menurunkan"], range=[UP, DOWN]),
                                    legend=alt.Legend(title=None, orient="bottom")),
                    tooltip=["Ciri", alt.Tooltip("Sumbangan:Q", format="+.3f")])
            .properties(height=alt.Step(34)))


def explain_text(contrib, cls):
    s = sorted(contrib.items(), key=lambda t: t[1], reverse=True)
    low = lambda f: SHORT[f] if f == "GPA" else SHORT[f].lower()
    pos = [low(f) for f, v in s if v > 0.005][:2]
    neg = [low(f) for f, v in s[::-1] if v < -0.005][:2]
    txt = f"Kebarangkalian kelas {CLASS_MS[cls]} paling banyak dinaikkan oleh "
    txt += (" dan ".join(pos) if pos else "tiada ciri yang ketara") + "."
    if neg:
        txt += f" Ciri yang menurunkannya ialah {' dan '.join(neg)}."
    return txt


# ---------------------------------------------------------------- comparison, report, batch
def position_table(data, values):
    """Where each input sits against the records in the data set."""
    high = data[data["Employment_Class"] == "High"]
    rows = []
    for f in FIELDS:
        col = data[f]
        rows.append({"Ciri": SHORT[f], "Nilai anda": f"{values[f]:g}",
                     "Rekod di bawah nilai anda": f"{(col < values[f]).mean():.0%}",
                     "Median semua rekod": f"{col.median():g}",
                     "Median kelas Tinggi": f"{high[f].median():g}"})
    return pd.DataFrame(rows)


def report_pdf(bundle, data, values, pred, proba, contrib):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title="Laporan GradPredict")
    css = getSampleStyleSheet()
    body = css["BodyText"]
    head = lambda t: Paragraph(escape(t), css["Heading2"])
    text = lambda t, st_=body: Paragraph(escape(str(t)), st_)

    def table(rows, widths):
        t = Table([[text(c) for c in r] for r in rows], colWidths=[w * cm for w in widths], repeatRows=1)
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                               ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    stamp = datetime.now(TZ).strftime("%d-%m-%Y %H:%M")
    story = [Paragraph("Laporan ramalan GradPredict", css["Title"]), text(f"Dijana pada {stamp} (waktu Malaysia)"),
             head(f"Kelas diramal: {CLASS_MS[pred]}"),
             table([["Kelas", "Kebarangkalian"]] + [[CLASS_MS[c], f"{proba.get(c, 0.0):.1%}"] for c in ORDER], [8, 4]),
             Spacer(1, 10),
             table([["Ciri", "Nilai", f"Sumbangan SHAP kepada kelas {CLASS_MS[pred]}"]]
                   + [[FIELDS[f][0], f"{values[f]:g}", f"{contrib[f]:+.3f}"] for f in FIELDS], [7, 2, 8]),
             Spacer(1, 6), text(explain_text(contrib, pred))]
    if data is not None:
        png = io.BytesIO()
        ref = group_data(data, f"Kelas {CLASS_MS['High']}")
        radar_figure(bundle, values, ref, "Median kelas Tinggi").savefig(png, format="png")
        png.seek(0)
        story += [head("Profil graduan"), Image(png, width=12 * cm, height=9.6 * cm)]
        plan = improvement_plan(bundle, data, values)
        story.append(head("Pelan penambahbaikan"))
        if plan["items"]:
            road = roadmap_table(plan)
            story.append(table([list(road.columns)] + road.values.tolist(), [4, 3, 2, 8]))
        else:
            story.append(text("Semua enam ciri sudah mencapai median kelas Tinggi. Kekalkan prestasi semasa."))
        story += [Spacer(1, 6), text(PLAN_CAVEAT)]
    story += [Spacer(1, 10), text("Keputusan ialah anggaran model berdasarkan set data kajian dan bukan penilaian rasmi.")]
    doc.build(story)
    return buf.getvalue()


def batch_predict(bundle, df):
    """Predict every valid row. Returns (results, problems)."""
    missing = [f for f in FIELDS if f not in df.columns]
    if missing:
        return None, [f"Lajur tiada: {', '.join(missing)}"]
    good, problems = [], []
    for i, r in enumerate(df.to_dict("records"), 2):   # row 1 of the file is the header
        vals, bad = {}, []
        for f, (_, kind, *_r) in FIELDS.items():
            v = pd.to_numeric(r[f], errors="coerce")
            lo, hi = bundle["feature_ranges"][f]
            if pd.isna(v) or v < lo or v > hi or (kind == "int" and v != int(v)):
                bad.append(f)
            else:
                vals[f] = float(v) if kind == "float" else int(v)
        if bad:
            problems.append(f"Baris {i}: nilai kosong atau tidak sah pada {', '.join(bad)}")
        else:
            ident = r.get("ID")
            good.append({"ID": str(ident) if pd.notna(ident) else f"Baris {i}", **vals})
    if not good:
        return None, problems
    X = to_frame(bundle, good)
    m = bundle["model"]
    out = pd.DataFrame(good)
    out["kelas_ramalan"] = m.predict(X)
    proba = m.predict_proba(X)
    for c in ORDER:
        out[f"kebarangkalian_{c.lower()}"] = np.round(proba[:, list(m.classes_).index(c)], 4)
    return out, problems


# ---------------------------------------------------------------- session records
def add_record(values, pred, proba, source):
    st.session_state.setdefault("records", []).append(
        {"masa": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S"), "jenis": source,
         **{SHORT[f]: values[f] for f in FIELDS}, "kelas_ramalan": pred,
         **{f"kebarangkalian_{c.lower()}": round(proba.get(c, 0.0), 4) for c in ORDER}})


# ---------------------------------------------------------------- profile, benchmarking and improvement plan
GROUPS = {"Semua rekod": None, **{f"Kelas {CLASS_MS[c]}": c for c in ORDER}}

# feature: (time frame, suggested actions). General suggestions written for this system, not taken from the data set.
ACTIONS = {
    "GPA": ("Jangka panjang (beberapa semester)",
            ["Kenal pasti subjek berkredit tinggi yang lemah dan rancang ulang kaji mingguan.",
             "Berbincang dengan penasihat akademik tentang sasaran GPA setiap semester."]),
    "Programming_Skill": ("Jangka sederhana (3 hingga 6 bulan)",
                          ["Bina satu projek kecil secara berdikari dan terbitkan di GitHub.",
                           "Berlatih menyelesaikan masalah pengaturcaraan setiap minggu."]),
    "Communication_Skill": ("Jangka pendek (1 hingga 3 bulan)",
                            ["Ambil peluang membentang dalam kelas atau kelab.",
                             "Sertai bengkel pengucapan awam dan minta maklum balas selepas pembentangan."]),
    "Teamwork": ("Jangka pendek (1 hingga 3 bulan)",
                 ["Pegang satu peranan jelas dalam projek berkumpulan.",
                  "Sertai aktiviti persatuan atau pertandingan berpasukan."]),
    "Internship_Count": ("Jangka sederhana (mengikut sesi latihan industri)",
                         ["Mohon latihan industri atau penempatan jangka pendek tambahan.",
                          "Sediakan resume dan portfolio lebih awal sebelum permohonan dibuka."]),
    "Industry_Exposure": ("Jangka sederhana (3 hingga 6 bulan)",
                          ["Hadiri lawatan industri, bengkel profesional atau ceramah kerjaya.",
                           "Sertai projek atau program bersama industri."]),
}
TERM_ORDER = ["Jangka pendek", "Jangka sederhana", "Jangka panjang"]


def group_data(data, group):
    cls = GROUPS[group]
    return data if cls is None else data[data["Employment_Class"] == cls]


def radar_figure(bundle, values, ref, ref_label):
    """User profile against the median of a group, each axis scaled to the training range."""
    feats = list(FIELDS)
    ang = np.linspace(0, 2 * np.pi, len(feats), endpoint=False)
    loop = lambda a: np.append(a, a[0])

    def scaled(get):
        lo_hi = [bundle["feature_ranges"][f] for f in feats]
        return np.array([(float(get(f)) - lo) / (hi - lo) for f, (lo, hi) in zip(feats, lo_hi)])

    fig = Figure(figsize=(6, 4.8), dpi=150)
    ax = fig.add_subplot(111, polar=True)
    for series, label, colour, style in [(scaled(lambda f: values[f]), "Profil anda", "#1f5fa8", "-"),
                                         (scaled(lambda f: ref[f].median()), ref_label, "#c98a1b", "--")]:
        ax.plot(loop(ang), loop(series), style, color=colour, linewidth=2, label=label)
        ax.fill(loop(ang), loop(series), color=colour, alpha=0.12)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(ang, [SHORT[f] for f in feats], fontsize=8)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["25%", "50%", "75%", "100%"], fontsize=7, color="#666")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", pad=14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def benchmark_table(data, values, group):
    ref = group_data(data, group)
    rows = []
    for f in FIELDS:
        med = ref[f].median()
        rows.append({"Ciri": SHORT[f], "Nilai anda": f"{values[f]:g}", "Median kumpulan": f"{med:g}",
                     "Beza": f"{round(values[f] - med, 2):+g}",
                     "Rekod di bawah nilai anda": f"{(ref[f] < values[f]).mean():.0%}"})
    return pd.DataFrame(rows)


def improvement_plan(bundle, data, values):
    """Rule: a feature below the median of the High class gets a recommendation. Items are ordered by how much
    raising that feature alone to the median changes the model's probability of the next class."""
    pred, proba = predict(bundle, values)
    target = ORDER[min(ORDER.index(pred) + 1, len(ORDER) - 1)]
    high = data[data["Employment_Class"] == "High"]
    goals, items = dict(values), []
    for f, (_, kind, *_r) in FIELDS.items():
        med = float(high[f].median())
        goal = int(np.ceil(med)) if kind == "int" else round(med, 1)
        if values[f] >= goal:
            continue
        goals[f] = goal
        after = predict(bundle, {**values, f: goal})[1].get(target, 0.0)
        term, actions = ACTIONS[f]
        items.append({"field": f, "now": values[f], "goal": goal, "effect": float(after - proba.get(target, 0.0)),
                      "term": term, "actions": actions})
    items.sort(key=lambda i: (-i["effect"], list(FIELDS).index(i["field"])))
    new_pred, new_proba = predict(bundle, goals)
    return {"pred": pred, "target": target, "items": items, "goals": goals, "new_pred": new_pred,
            "before": float(proba.get(target, 0.0)), "after": float(new_proba.get(target, 0.0))}


def roadmap_table(plan):
    order = lambda i: next(n for n, t in enumerate(TERM_ORDER) if i["term"].startswith(t))
    return pd.DataFrame([{"Tempoh": i["term"], "Ciri": SHORT[i["field"]], "Sasaran": f"{i['now']:g} ke {i['goal']:g}",
                          "Tindakan pertama": i["actions"][0]} for i in sorted(plan["items"], key=order)])


PLAN_CAVEAT = ("Cadangan ini dijana mengikut peraturan: ciri yang berada di bawah median rekod kelas Tinggi dalam "
               "set data. Ia panduan untuk perbincangan, bukan jaminan kelas atau pekerjaan.")


def current_profile():
    if "profile" not in st.session_state:
        st.info("Jana ramalan dalam tab Ramalan dahulu.")
        return None
    return st.session_state["profile"]


def page_profile(bundle):
    st.subheader("Profil graduan")
    values, data = current_profile(), load_data()
    if values is None:
        return
    if data is None:
        st.warning("Set data tidak dijumpai, jadi perbandingan tidak dapat dipaparkan.")
        return
    group = st.selectbox("Bandingkan dengan", list(GROUPS), index=len(GROUPS) - 1, key="bench_group")
    ref = group_data(data, group)
    left, right = st.columns([1, 1.2])
    with left:
        st.pyplot(radar_figure(bundle, values, ref, f"Median: {group}"))
        st.caption("Setiap paksi diskala mengikut julat set data: tengah ialah nilai minimum, tepi ialah maksimum.")
    with right:
        st.markdown(f"**Kedudukan berbanding: {group}** ({len(ref):,} rekod)")
        st.dataframe(benchmark_table(data, values, group), hide_index=True, width="stretch")
        st.caption("Perbandingan dengan rekod set data, bukan dengan graduan sebenar di Malaysia.")


def page_plan(bundle):
    st.subheader("Pelan penambahbaikan")
    values, data = current_profile(), load_data()
    if values is None:
        return
    if data is None:
        st.warning("Set data tidak dijumpai, jadi cadangan tidak dapat dijana.")
        return
    plan = improvement_plan(bundle, data, values)
    target = CLASS_MS[plan["target"]]
    if not plan["items"]:
        st.success("Semua enam ciri sudah mencapai median kelas Tinggi. Kekalkan prestasi semasa.")
        st.caption(PLAN_CAVEAT)
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Kelas semasa", CLASS_MS[plan["pred"]])
    c2.metric("Kelas jika semua sasaran dicapai", CLASS_MS[plan["new_pred"]])
    c3.metric(f"Kebarangkalian {target}", f"{plan['after']:.0%}", f"{(plan['after'] - plan['before']) * 100:+.0f} mata")
    st.markdown("**Cadangan mengikut keutamaan**")
    for n, i in enumerate(plan["items"], 1):
        with st.container(border=True):
            st.markdown(f"**{n}. {SHORT[i['field']]}: {i['now']:g} ke {i['goal']:g}**")
            st.markdown("\n".join(f"- {a}" for a in i["actions"]))
            effect = round(i["effect"] * 100)
            change = (f"mengubah kebarangkalian {target} sebanyak {effect:+d} mata peratusan" if effect else
                      f"tidak banyak mengubah kebarangkalian {target}")
            st.caption(f"{i['term']}. Jika ciri ini sahaja dinaikkan, model {change}.")
    st.markdown("**Pelan tindakan**")
    st.dataframe(roadmap_table(plan), hide_index=True, width="stretch")
    st.caption(PLAN_CAVEAT)


# ---------------------------------------------------------------- pages
def input_widget(bundle, f, key):
    lab, kind, step, hlp = FIELDS[f]
    lo, hi = bundle["feature_ranges"][f]
    if kind == "int":
        return st.number_input(lab, min_value=None, max_value=None, value=None, step=1, format="%d",
                               placeholder=f"{int(lo)}–{int(hi)}", help=hlp, key=key)
    return st.number_input(lab, value=None, step=float(step), format="%.2f",
                           placeholder=f"{lo:g}–{hi:g}", help=hlp, key=key)


def page_predict(bundle):
    st.subheader("Borang maklumat graduan")
    st.caption("Isi enam medan di bawah. Tekan tanda ? di sebelah medan untuk membaca nota.")
    st.info("**GPA menggunakan skala 10**, bukan CGPA skala 4.00. Julat yang diterima ialah 6.00 hingga 10.00, "
            "iaitu julat dalam set data latihan.")

    def load_sample(sample):
        for f, v in sample.items():
            st.session_state[f"in_{f}"] = v

    def clear_form():
        for f in FIELDS:
            st.session_state[f"in_{f}"] = None

    def use_gpa(value):
        st.session_state["in_GPA"] = value

    with st.expander("Panduan penilaian kendiri (cara memberi skor)"):
        for f in RUBRIC:
            st.markdown(f"**{FIELDS[f][0]}**\n\n{rubric_note(f)}")
        st.caption(RUBRIC_CAVEAT)
    with st.expander("Tukar CGPA skala 4.00 kepada skala 10"):
        cgpa = st.number_input("CGPA anda (0.00–4.00)", min_value=0.0, max_value=4.0, value=None,
                               step=0.01, format="%.2f", key="cgpa4")
        if cgpa is not None:
            converted = round(cgpa / 4 * 10, 2)
            st.markdown(f"Anggaran GPA skala 10: **{converted:.2f}**")
            if converted < 6:
                st.warning("Nilai ini di bawah julat set data latihan (6.00, bersamaan CGPA 2.40), "
                           "jadi model tidak boleh meramal untuknya.")
            else:
                st.button("Guna nilai ini", on_click=use_gpa, args=(converted,))
        st.caption("Penukaran berkadar (CGPA ÷ 4 × 10) ialah anggaran sahaja, bukan persamaan gred rasmi.")

    cols = st.columns(4)
    for col, (name, sample) in zip(cols, SAMPLES.items()):
        col.button(name, on_click=load_sample, args=(sample,), width="stretch")
    cols[3].button("Kosongkan borang", on_click=clear_form, width="stretch")
    values = {}
    with st.form("borang"):
        cols = st.columns(2)
        for i, f in enumerate(FIELDS):
            with cols[i % 2]:
                values[f] = input_widget(bundle, f, f"in_{f}")
        submitted = st.form_submit_button("Jana ramalan", type="primary", width="stretch")

    if submitted:
        errors = validate(bundle, values)
        if errors:
            st.error("Input tidak sah. Sila semak medan berikut:")
            for f, msg in errors.items():
                st.markdown(f"- **{FIELDS[f][0]}**: {msg}")
            return
        try:
            pred, proba = predict(bundle, values)
            contrib, base = explain(bundle, values, pred)
        except Exception as exc:
            st.error(f"Ramalan tidak dapat dijana. Sila cuba semula. ({exc.__class__.__name__})")
            return
        st.session_state["profile"] = dict(values)
        st.session_state["result"] = (pred, proba, contrib, base)
        st.session_state.pop("whatif_seed", None)
        st.session_state.pop("cf", None)
        st.session_state["seed_ver"] = st.session_state.get("seed_ver", 0) + 1
        add_record(values, pred, proba, "Ramalan")

    if "result" not in st.session_state:
        return
    values = st.session_state["profile"]
    pred, proba, contrib, base = st.session_state["result"]
    st.divider()
    left, right = st.columns([1, 1.3])
    with left:
        st.markdown("**Kelas daya saing pekerjaan yang diramal**")
        st.markdown(f"<div style='font-size:2.3rem;font-weight:700;color:{CLASS_COLOUR[pred]}'>"
                    f"{CLASS_MS[pred]}</div>", unsafe_allow_html=True)
        st.caption(f"Model: {bundle['model_name']} ({len(bundle['features'])} ciri)")
    with right:
        st.markdown("**Kebarangkalian setiap kelas**")
        st.altair_chart(proba_chart(proba), width="stretch")

    st.markdown(f"**Penjelasan ramalan (SHAP) bagi kelas {CLASS_MS[pred]}**")
    st.altair_chart(shap_chart(contrib, values), width="stretch")
    st.write(explain_text(contrib, pred))
    st.caption(f"Nilai asas model bagi kelas ini ialah {base:.3f}. Nilai asas ditambah semua sumbangan "
               f"sama dengan kebarangkalian {proba[pred]:.3f}. Sumbangan menerangkan cara model membuat "
               f"keputusan, bukan hubungan sebab-akibat.")
    data = load_data()
    if data is not None:
        st.markdown("**Kedudukan berbanding set data latihan**")
        st.dataframe(position_table(data, values), hide_index=True, width="stretch")
        st.caption(f"Perbandingan dengan {len(data):,} rekod set data. Ia bukan perbandingan dengan "
                   "graduan sebenar di Malaysia.")
    st.download_button("Muat turun laporan keputusan (PDF)",
                       report_pdf(bundle, data, values, pred, proba, contrib),
                       "laporan_gradpredict.pdf", "application/pdf", width="stretch")
    st.info("Gunakan tab Simulasi What-if untuk melihat kesan perubahan nilai terhadap ramalan, "
            "dan tab Penilaian untuk memberi penilaian 1 hingga 5 terhadap sistem ini.")


def page_whatif(bundle):
    st.subheader("Simulasi what-if")
    if "profile" not in st.session_state:
        st.write("Jana ramalan dalam tab Ramalan dahulu. Simulasi bermula daripada nilai yang dimasukkan.")
        return
    base_vals = st.session_state["profile"]
    base_pred, base_proba = predict(bundle, base_vals)
    seed = st.session_state.get("whatif_seed", base_vals)
    st.caption("Ubah nilai di bawah. Ramalan dikemas kini serta-merta dan dibandingkan dengan input asal.")

    new = {}
    cols = st.columns(3)
    for i, f in enumerate(FIELDS):
        lab, kind, step, _ = FIELDS[f]
        lo, hi = bundle["feature_ranges"][f]
        with cols[i % 3]:
            if kind == "int":
                new[f] = st.slider(lab, int(lo), int(hi), int(seed[f]), 1, key=f"wi_{f}_{st.session_state.get('seed_ver', 0)}")
            else:
                new[f] = st.slider(lab, float(lo), float(hi), float(seed[f]), 0.1, key=f"wi_{f}_{st.session_state.get('seed_ver', 0)}")
    pred, proba = predict(bundle, new)

    c1, c2, c3 = st.columns(3)
    c1.metric("Ramalan asal", CLASS_MS[base_pred])
    c2.metric("Ramalan simulasi", CLASS_MS[pred],
              delta=None if pred == base_pred else ("Naik kelas" if ORDER.index(pred) > ORDER.index(base_pred)
                                                    else "Turun kelas"),
              delta_color="normal" if ORDER.index(pred) >= ORDER.index(base_pred) else "inverse")
    c3.metric(f"Kebarangkalian {CLASS_MS[pred]}", f"{proba[pred]:.1%}",
              delta=f"{(proba[pred] - base_proba.get(pred, 0)) * 100:+.1f} mata peratusan")
    changed = [f"{SHORT[f]} {base_vals[f]:g} → {new[f]:g}" for f in FIELDS if abs(new[f] - base_vals[f]) > 1e-9]
    st.write("Perubahan: " + ("; ".join(changed) if changed else "tiada"))
    b1, b2 = st.columns(2)
    if b1.button("Simpan simulasi ke rekod", disabled=not changed, width="stretch"):
        add_record(new, pred, proba, "Simulasi")
        st.success("Simulasi disimpan dalam rekod sesi.")
    if b2.button("Set semula ke input asal", width="stretch"):
        st.session_state["whatif_seed"] = dict(base_vals)
        st.session_state["seed_ver"] = st.session_state.get("seed_ver", 0) + 1
        st.rerun()

    st.divider()
    st.markdown("**Perubahan terkecil untuk naik satu kelas**")
    st.caption("Carian mencuba kenaikan pada satu, dua dan kemudian tiga ciri, bermula daripada input asal. "
               "Pilihan disusun mengikut jumlah kenaikan relatif kepada julat setiap ciri.")
    if st.button("Cari perubahan terkecil", type="primary"):
        with st.spinner("Mencari..."):
            st.session_state["cf"] = smallest_change(bundle, base_vals)
    if "cf" in st.session_state:
        cur, target, opts = st.session_state["cf"]
        if target is None:
            st.success("Input asal sudah berada dalam kelas tertinggi (High).")
        elif not opts:
            st.warning(f"Tiada gabungan sehingga tiga ciri yang menaikkan ramalan ke {CLASS_MS[target]} dalam julat data.")
        else:
            for k, o in enumerate(opts, 1):
                desc = "; ".join(f"{SHORT[f]} {base_vals[f]:g} → {o['values'][f]:g}" for f in o["features"])
                cc1, cc2 = st.columns([4, 1])
                cc1.markdown(f"**Pilihan {k}:** {desc}  \nKebarangkalian {CLASS_MS[target]}: {o['prob']:.1%}")
                if cc2.button("Cuba", key=f"cf_{k}", width="stretch"):
                    st.session_state["whatif_seed"] = dict(o["values"])
                    st.session_state["seed_ver"] = st.session_state.get("seed_ver", 0) + 1
                    st.rerun()
            st.caption("Cadangan ini menunjukkan perubahan yang mengubah keputusan model, bukan jaminan hasil "
                       "pekerjaan sebenar.")


def page_model(bundle):
    st.subheader("Maklumat model")
    c1, c2, c3, c4 = st.columns([1.5, 1.6, 1, 1])
    c1.metric("Model terpilih", bundle["model_name"])
    c2.metric("F1 makro (pengesahan silang)", f"{bundle['cv_macro_f1']:.3f} ± {bundle['cv_sd']:.3f}")
    c3.metric("F1 makro (set ujian)", f"{bundle['test_macro_f1']:.3f}")
    c4.metric("Ketepatan (set ujian)", f"{bundle['test_accuracy'] * 100:.2f}%")
    st.markdown("**Perbandingan model (6 ciri)**")
    comp = pd.DataFrame([{"Model": n, "F1 makro CV": f"{r['cv_mean']:.3f} ± {r['cv_sd']:.3f}",
                          "F1 makro ujian": f"{r['test_f1']:.3f}", "Ketepatan ujian": f"{r['test_acc'] * 100:.2f}%"}
                         for n, r in bundle["comparison"].items()])
    st.dataframe(comp, hide_index=True, width="stretch")
    st.markdown("**Kepentingan ciri (Random Forest)**")
    imp = pd.Series(bundle["importance"]).sort_values(ascending=False)
    idf = pd.DataFrame({"Ciri": [SHORT[i] for i in imp.index], "Kepentingan": imp.values})
    st.altair_chart(alt.Chart(idf).mark_bar(color=UP)
                    .encode(x=alt.X("Kepentingan:Q"), y=alt.Y("Ciri:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
                            tooltip=["Ciri", alt.Tooltip("Kepentingan:Q", format=".3f")])
                    .properties(height=230), width="stretch")
    res = load_results()
    entry = (res or {}).get("results", res or {}).get(bundle["model_name"], {})
    if "confusion" in entry:
        cm = np.array(entry["confusion"])
        st.markdown("**Matriks kekeliruan pada set ujian**")
        st.dataframe(pd.DataFrame(cm, index=[f"Sebenar: {CLASS_MS[c]}" for c in ORDER],
                                  columns=[f"Ramalan: {CLASS_MS[c]}" for c in ORDER]), width="stretch")
        st.markdown("**Precision dan recall setiap kelas**")
        st.dataframe(pd.DataFrame(
            [{"Kelas": CLASS_MS[c],
              "Precision": f"{cm[i, i] / cm[:, i].sum():.2f}" if cm[:, i].sum() else "-",
              "Recall": f"{cm[i, i] / cm[i].sum():.2f}",
              "Bilangan rekod": int(cm[i].sum())} for i, c in enumerate(ORDER)]),
            hide_index=True, width="stretch")
        st.caption("Precision: daripada rekod yang diramal sebagai kelas itu, bahagian yang betul. "
                   "Recall: daripada rekod sebenar kelas itu, bahagian yang dikesan. Kelas dengan sedikit "
                   "rekod (Rendah) kurang boleh dipercayai.")
    st.caption(f"Model dilatih dengan {bundle['n_train']} rekod dan diuji dengan {bundle['n_test']} rekod "
               "(pembahagian berstrata 80:20). Kepentingan ciri tidak menunjukkan hubungan sebab-akibat.")


def page_records():
    st.subheader("Rekod sesi")
    st.caption("Rekod disimpan dalam sesi pelayar ini sahaja dan hilang apabila halaman ditutup.")
    recs = st.session_state.get("records", [])
    if not recs:
        st.write("Tiada rekod lagi.")
        return
    df = pd.DataFrame(recs)
    st.dataframe(df, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("Muat turun rekod (CSV)", df.to_csv(index=False).encode(), "rekod_gradpredict.csv",
                       "text/csv", width="stretch")
    if c2.button("Padam rekod sesi", width="stretch"):
        st.session_state["records"] = []
        st.rerun()


ROLES = ["Pelajar", "Pensyarah / penyelia", "Majikan", "Lain-lain"]
STAR_TEXT = {1: "Sangat tidak berpuas hati", 2: "Tidak berpuas hati", 3: "Sederhana",
             4: "Berpuas hati", 5: "Sangat berpuas hati"}


@st.cache_resource
def rating_store():
    return penilaian.get_store(st.secrets)


@st.cache_data(ttl=60, show_spinner=False)
def load_ratings(_store, mode):
    return _store.load()


def page_rating():
    st.subheader("Penilaian sistem")
    st.caption("Selepas mencuba GradPredict, berikan penilaian anda dari 1 (sangat tidak berpuas hati) "
               "hingga 5 (sangat berpuas hati). Penilaian adalah tanpa nama.")
    store = rating_store()

    if st.session_state.get("rated"):
        st.success("Terima kasih. Penilaian anda telah direkodkan.")
    else:
        stars = st.feedback("stars", key="rating_stars")
        rating = None if stars is None else stars + 1      # widget returns 0 to 4
        st.write(f"Penilaian dipilih: **{rating}/5** ({STAR_TEXT[rating]})" if rating else
                 "Pilih bilangan bintang di atas.")
        role = st.selectbox("Anda ialah", ROLES, index=None, placeholder="Pilih (pilihan)", key="rating_role")
        comment = st.text_area("Ulasan atau cadangan (pilihan)", max_chars=500, key="rating_comment",
                               placeholder="Contoh: mudah digunakan, tetapi penerangan SHAP boleh dipermudahkan.")
        if st.button("Hantar penilaian", type="primary", disabled=rating is None):
            row = {"masa": penilaian.now_myt(), "rating": rating, "peranan": role or "",
                   "ulasan": (comment or "").strip().replace("\r", " ")}
            try:
                store.add(row)
            except Exception as exc:
                st.error(f"Penilaian tidak dapat disimpan. Sila cuba semula. ({exc.__class__.__name__})")
            else:
                st.session_state["rated"] = True
                load_ratings.clear()
                st.rerun()

    st.divider()
    st.markdown("**Ringkasan penilaian**")
    try:
        df = load_ratings(store, store.mode)
    except Exception as exc:
        st.warning(f"Ringkasan penilaian tidak dapat dimuatkan buat masa ini. ({exc.__class__.__name__})")
        return
    n, avg, counts = penilaian.summary(df)
    if not n:
        st.write("Belum ada penilaian. Jadilah yang pertama.")
        return
    c1, c2 = st.columns(2)
    c1.metric("Purata penilaian", f"{avg:.2f} / 5")
    c2.metric("Bilangan penilaian", n)
    cdf = pd.DataFrame({"Bintang": [f"{k} bintang" for k in range(5, 0, -1)],
                        "Bilangan": [counts[k] for k in range(5, 0, -1)]})
    st.altair_chart(alt.Chart(cdf).mark_bar(color=UP)
                    .encode(x=alt.X("Bilangan:Q", axis=alt.Axis(tickMinStep=1)),
                            y=alt.Y("Bintang:N", sort=None, title=None),
                            tooltip=["Bintang", "Bilangan"])
                    .properties(height=180), width="stretch")
    st.download_button("Muat turun semua penilaian (CSV)", df.to_csv(index=False).encode("utf-8"),
                       "penilaian_gradpredict.csv", "text/csv")
    if not store.durable:
        st.caption("Nota pentadbir: penilaian disimpan dalam fail sementara pelayan. Muat turun CSV secara "
                   "berkala, atau tetapkan storan GitHub (lihat README) supaya penilaian kekal.")


def page_batch(bundle):
    st.subheader("Ramalan berkumpulan")
    st.caption("Muat naik fail CSV untuk meramal ramai graduan sekali gus, contohnya satu kelas atau satu kohort. "
               "Gunakan nombor ID sahaja dan jangan masukkan nama atau nombor kad pengenalan. "
               "Aplikasi tidak menyimpan fail yang dimuat naik.")
    template = pd.DataFrame([{"ID": f"G{i:03d}", **v} for i, v in enumerate(SAMPLES.values(), 1)])
    st.download_button("Muat turun templat CSV", template.to_csv(index=False).encode(), "templat_gradpredict.csv",
                       "text/csv")
    up = st.file_uploader("Fail CSV", type=["csv"], key="batch_file")
    if up is None:
        return
    try:
        df = pd.read_csv(up)
    except Exception:
        st.error("Fail tidak dapat dibaca. Pastikan ia fail CSV mengikut templat.")
        return
    if len(df) > MAX_BATCH:
        st.error(f"Fail mengandungi {len(df)} baris. Had ialah {MAX_BATCH} baris.")
        return
    out, problems = batch_predict(bundle, df)
    if problems:
        st.warning(f"{len(problems)} baris atau lajur bermasalah dan tidak diramal.")
        for msg in problems[:10]:
            st.markdown(f"- {msg}")
    if out is None:
        return
    counts = out["kelas_ramalan"].value_counts().reindex(ORDER, fill_value=0)
    for col, c in zip(st.columns(3), ORDER):
        col.metric(f"{CLASS_MS[c]} ({counts[c] / len(out):.0%})", int(counts[c]))
    cdf = pd.DataFrame({"Kelas": [CLASS_MS[c] for c in ORDER], "Bilangan": counts.values})
    st.altair_chart(alt.Chart(cdf).mark_bar().encode(
        x=alt.X("Bilangan:Q", axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("Kelas:N", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color("Kelas:N", legend=None, scale=alt.Scale(domain=list(cdf["Kelas"]),
                                                                range=[CLASS_COLOUR[c] for c in ORDER])),
        tooltip=["Kelas", "Bilangan"]).properties(height=140), width="stretch")
    st.dataframe(out, hide_index=True, width="stretch")
    safe = out.copy()
    safe["ID"] = safe["ID"].map(lambda v: "'" + v if v.startswith(("=", "+", "-", "@")) else v)
    st.download_button("Muat turun keputusan (CSV)", safe.to_csv(index=False).encode(),
                       "keputusan_berkumpulan.csv", "text/csv", width="stretch")


def page_guide(bundle):
    st.subheader("Panduan pengguna")
    st.markdown("""**Langkah penggunaan**

1. Dalam tab **Ramalan**, isi enam medan atau tekan salah satu contoh profil, kemudian tekan **Jana ramalan**.
2. Baca kelas yang diramal, kebarangkalian dan carta SHAP.
3. Dalam tab **Profil graduan**, bandingkan profil dengan median set data melalui carta radar.
4. Dalam tab **Simulasi What-if**, ubah nilai atau cari perubahan terkecil untuk naik satu kelas.
5. Dalam tab **Pelan penambahbaikan**, baca cadangan mengikut keutamaan dan pelan tindakan.
6. Muat turun laporan PDF atau rekod sesi jika perlu.
7. Untuk ramai graduan, gunakan tab **Ramalan berkumpulan**.""")
    st.markdown("**Maksud setiap medan**")
    rows = [{"Medan": lab, "Julat": f"{bundle['feature_ranges'][f][0]:g}–{bundle['feature_ranges'][f][1]:g}",
             "Nota": note} for f, (lab, _, _, note) in FIELDS.items()]
    st.table(pd.DataFrame(rows).set_index("Medan"))
    st.markdown("""**Maksud kelas**

Kelas dalam set data dibentuk daripada skor daya saing: **Rendah (Low)** bagi skor bawah 40, **Sederhana (Medium)** bagi skor 40 hingga bawah 70, dan **Tinggi (High)** bagi skor 70 ke atas.

**Cara membaca carta SHAP**

Bar hijau menunjukkan ciri yang menaikkan kebarangkalian kelas yang diramal, dan bar merah menunjukkan ciri yang menurunkannya. Semakin panjang bar, semakin besar sumbangannya. Nilai SHAP menerangkan keputusan model, bukan sebab sebenar seseorang mendapat pekerjaan.

**Batasan**

- Model dilatih menggunakan set data Kaggle yang tidak dinyatakan sebagai data graduan Malaysia.
- Kelas Rendah mempunyai sangat sedikit rekod, jadi ramalannya kurang boleh dipercayai.
- Rekod berhampiran sempadan skor 40 atau 70 lebih mudah tersalah kelas.
- Keputusan ialah sokongan untuk perbincangan, bukan penilaian rasmi.""")


def main():
    st.set_page_config(page_title="GradPredict 3.0", layout="wide")
    st.title("GradPredict 3.0")
    st.caption("Sistem sokongan keputusan bagi klasifikasi daya saing pekerjaan graduan menggunakan pembelajaran mesin")
    bundle = load_bundle()
    if bundle is None:
        st.error("Fail model tidak dijumpai. Jalankan `python train_v2.py --data <fail CSV>` dahulu.")
        st.stop()
    tabs = st.tabs(["Ramalan", "Profil graduan", "Simulasi What-if", "Pelan penambahbaikan",
                    "Ramalan berkumpulan", "Maklumat model", "Rekod sesi", "Penilaian", "Soal selidik", "Panduan"])
    with tabs[0]:
        page_predict(bundle)
    with tabs[1]:
        page_profile(bundle)
    with tabs[2]:
        page_whatif(bundle)
    with tabs[3]:
        page_plan(bundle)
    with tabs[4]:
        page_batch(bundle)
    with tabs[5]:
        page_model(bundle)
    with tabs[6]:
        page_records()
    with tabs[7]:
        page_rating()
    with tabs[8]:
        page_sus()
    with tabs[9]:
        page_guide(bundle)
    st.caption("Keputusan ialah anggaran model berdasarkan set data kajian dan bukan penilaian rasmi.")


if __name__ == "__main__":
    main()
