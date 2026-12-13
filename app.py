"""GradPredict 2.0: decision support dashboard for graduate employment competitiveness.

Features:
  * prediction from six inputs with a 6-feature Random Forest
  * SHAP explanation of each prediction
  * what-if simulation, including the smallest change that moves a record up one class
  * prediction records kept per browser session (nothing is written to a shared file)
  * user rating of the system, 1 to 5 stars (see penilaian.py for where ratings are kept)

Run:
    streamlit run app.py
Requires outputs/gradpredict_model_v2.joblib produced by train_v2.py.
"""
from datetime import datetime
from itertools import combinations, product
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

import penilaian

BASE = Path(__file__).parent
MODEL_NAME = "gradpredict_model_v2.joblib"
# outputs/ in the full project folder; the deploy repo keeps the model next to app.py
MODEL_PATH = next((p for p in (BASE / "outputs" / MODEL_NAME, BASE / MODEL_NAME) if p.exists()),
                  BASE / "outputs" / MODEL_NAME)

# feature: (Malay label, kind, step, help)
FIELDS = {
    "GPA": ("GPA (skala 10)", "float", 0.1, "Purata nilai gred pada skala 10 mengikut set data."),
    "Programming_Skill": ("Kemahiran pengaturcaraan (1–10)", "int", 1, None),
    "Communication_Skill": ("Kemahiran komunikasi (1–10)", "int", 1, None),
    "Teamwork": ("Kerja berpasukan (1–10)", "int", 1, None),
    "Internship_Count": ("Bilangan latihan industri", "int", 1, "Bilangan latihan industri yang telah disiapkan."),
    "Industry_Exposure": ("Pendedahan industri (0–10)", "int", 1, None),
}
SHORT = {"GPA": "GPA", "Programming_Skill": "Pengaturcaraan", "Communication_Skill": "Komunikasi",
         "Teamwork": "Kerja berpasukan", "Internship_Count": "Latihan industri",
         "Industry_Exposure": "Pendedahan industri"}
ORDER = ["Low", "Medium", "High"]
CLASS_MS = {"Low": "Rendah (Low)", "Medium": "Sederhana (Medium)", "High": "Tinggi (High)"}
CLASS_COLOUR = {"Low": "#b5523b", "Medium": "#c98a1b", "High": "#2f7a5f"}
UP, DOWN = "#2f7a5f", "#b5523b"


# ---------------------------------------------------------------- model helpers
@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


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


# ---------------------------------------------------------------- session records
def add_record(values, pred, proba, source):
    st.session_state.setdefault("records", []).append(
        {"masa": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "jenis": source,
         **{SHORT[f]: values[f] for f in FIELDS}, "kelas_ramalan": pred,
         **{f"kebarangkalian_{c.lower()}": round(proba.get(c, 0.0), 4) for c in ORDER}})


# ---------------------------------------------------------------- pages
def input_widget(bundle, f, key, value=None):
    lab, kind, step, hlp = FIELDS[f]
    lo, hi = bundle["feature_ranges"][f]
    if kind == "int":
        return st.number_input(lab, min_value=None, max_value=None, value=value, step=1, format="%d",
                               placeholder=f"{int(lo)}–{int(hi)}", help=hlp, key=key)
    return st.number_input(lab, value=value, step=float(step), format="%.2f",
                           placeholder=f"{lo:g}–{hi:g}", help=hlp, key=key)


def page_predict(bundle):
    st.subheader("Borang maklumat graduan")
    st.caption("Isi enam medan di bawah. Julat nilai mengikut set data latihan.")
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
    c1, c2, c3, c4 = st.columns(4)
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


def main():
    st.set_page_config(page_title="GradPredict 2.0", layout="wide")
    st.title("GradPredict 2.0")
    st.caption("Sistem sokongan keputusan bagi klasifikasi daya saing pekerjaan graduan menggunakan pembelajaran mesin")
    bundle = load_bundle()
    if bundle is None:
        st.error("Fail model tidak dijumpai. Jalankan `python train_v2.py --data <fail CSV>` dahulu.")
        st.stop()
    tabs = st.tabs(["Ramalan", "Simulasi What-if", "Maklumat model", "Rekod sesi", "Penilaian"])
    with tabs[0]:
        page_predict(bundle)
    with tabs[1]:
        page_whatif(bundle)
    with tabs[2]:
        page_model(bundle)
    with tabs[3]:
        page_records()
    with tabs[4]:
        page_rating()
    st.caption("Keputusan ialah anggaran model berdasarkan set data kajian dan bukan penilaian rasmi.")


if __name__ == "__main__":
    main()
