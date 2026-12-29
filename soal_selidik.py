"""Soal selidik System Usability Scale (Brooke, 1996) untuk responden GradPredict."""
import uuid

import pandas as pd
import streamlit as st

import penilaian

ITEMS = [
    "Saya rasa saya akan menggunakan sistem ini dengan kerap.",
    "Saya dapati sistem ini terlalu rumit tanpa sebab.",
    "Saya rasa sistem ini mudah digunakan.",
    "Saya rasa saya memerlukan bantuan orang teknikal untuk menggunakan sistem ini.",
    "Saya dapati pelbagai fungsi dalam sistem ini disepadukan dengan baik.",
    "Saya rasa terdapat terlalu banyak ketidakselarasan dalam sistem ini.",
    "Saya rasa kebanyakan orang akan dapat belajar menggunakan sistem ini dengan cepat.",
    "Saya dapati sistem ini sangat janggal untuk digunakan.",
    "Saya berasa sangat yakin semasa menggunakan sistem ini.",
    "Saya perlu mempelajari banyak perkara sebelum dapat menggunakan sistem ini.",
]
SCALE = {1: "Sangat tidak setuju", 2: "Tidak setuju", 3: "Neutral", 4: "Setuju", 5: "Sangat setuju"}
ROLES = ["Pelajar", "Graduan", "Pensyarah / penyelia", "Lain-lain"]
COLUMNS = ["masa", "id", "peranan"] + [f"s{i}" for i in range(1, 11)] + ["skor", "ulasan"]
LOCAL_PATH = penilaian.LOCAL_PATH.with_name("soal_selidik.csv")


def sus_score(answers):
    """Odd items score answer-1, even items 5-answer; the sum is multiplied by 2.5 (0 to 100)."""
    return 2.5 * sum(a - 1 if i % 2 == 0 else 5 - a for i, a in enumerate(answers))


@st.cache_resource
def sus_store():
    return penilaian.get_store(st.secrets, LOCAL_PATH, "soal_selidik.csv", COLUMNS, "skor")


@st.cache_data(ttl=60, show_spinner=False)
def load_answers(_store, mode):
    return _store.load()


def page_sus():
    st.subheader("Soal selidik kebolehgunaan (SUS)")
    st.markdown("Sebelum menjawab, cuba dahulu tiga perkara ini:\n"
                "1. Buat satu ramalan di tab **Ramalan**.\n"
                "2. Ubah satu nilai di tab **Simulasi What-if**.\n"
                "3. Baca cadangan di tab **Pelan penambahbaikan** dan muat turun laporan PDF di tab **Ramalan**.")
    st.caption("Penyertaan adalah sukarela dan tanpa nama. Jawapan digunakan untuk kajian Projek Sarjana Muda "
               "sahaja. Jangan tulis nama atau nombor matrik.")
    store = sus_store()

    if st.session_state.get("sus_done"):
        st.success("Terima kasih. Jawapan anda telah direkodkan.")
    else:
        agree = st.checkbox("Saya bersetuju menyertai soal selidik ini.", key="sus_agree")
        role = st.selectbox("Anda ialah", ROLES, index=None, placeholder="Pilih", key="sus_role")
        answers = [st.radio(f"**{i}. {q}**", list(SCALE), index=None, key=f"sus_{i}",
                            format_func=lambda v: f"{v} - {SCALE[v]}")
                   for i, q in enumerate(ITEMS, 1)]
        comment = st.text_area("Ulasan atau cadangan (pilihan)", max_chars=500, key="sus_comment")
        left = sum(a is None for a in answers)
        ready = agree and role is not None and not left
        if not ready:
            st.info(f"Tandakan persetujuan, pilih peranan dan jawab semua penyataan ({left} belum dijawab).")
        if st.button("Hantar jawapan", type="primary", disabled=not ready):
            row = {"masa": penilaian.now_myt(), "id": uuid.uuid4().hex[:8], "peranan": role,
                   "skor": sus_score(answers), "ulasan": (comment or "").strip().replace("\r", " ")}
            row.update({f"s{i}": a for i, a in enumerate(answers, 1)})
            try:
                store.add(row)
            except Exception as exc:
                st.error(f"Jawapan tidak dapat disimpan. Sila cuba semula. ({exc.__class__.__name__})")
            else:
                st.session_state["sus_done"] = True
                load_answers.clear()
                st.rerun()

    with st.expander("Untuk penyelidik: ringkasan dan muat turun"):
        try:
            df = load_answers(store, store.mode)
        except Exception as exc:
            st.warning(f"Data tidak dapat dimuatkan buat masa ini. ({exc.__class__.__name__})")
            return
        st.caption(f"Storan: {store.mode}")
        if not len(df):
            st.write("Belum ada responden.")
            return
        c1, c2 = st.columns(2)
        c1.metric("Bilangan responden", len(df))
        c2.metric("Purata skor SUS", f"{pd.to_numeric(df['skor']).mean():.1f} / 100")
        st.download_button("Muat turun jawapan (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "soal_selidik_sus.csv", "text/csv")
