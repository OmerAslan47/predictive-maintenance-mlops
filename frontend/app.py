import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

TIP_ETIKETLERI = {
    "L": "L (Düşük kalite)",
    "M": "M (Orta kalite)",
    "H": "H (Yüksek kalite)",
}

st.set_page_config(page_title="Kestirimci Bakım", layout="centered")
st.title("Kestirimci Bakım: Arıza Tahmini")
st.caption("Makinenin sensör değerlerini gir, model arıza riskini tahmin etsin.")

# ---------- Kenar çubuğu: API durumu (Adım 4.1) ----------
with st.sidebar:
    st.header("API Durumu")
    try:
        saglik = requests.get(f"{API_URL}/health", timeout=3).json()
        st.success("API çalışıyor")
        st.write(f"**Model:** {saglik['model']}")
        st.write(f"**Etiket:** @{saglik['alias']}")
        st.write(f"**Versiyon:** v{saglik['versiyon']}")
    except requests.exceptions.RequestException:
        st.error(f"API'ye ulaşılamıyor:\n{API_URL}")

# ---------- Form (Adım 4.2) ----------
with st.form("tahmin_formu"):
    tip = st.selectbox("Ürün kalite tipi", options=list(TIP_ETIKETLERI),
                       format_func=lambda t: TIP_ETIKETLERI[t])
    sol, sag = st.columns(2)
    with sol:
        hava = st.number_input("Hava sıcaklığı [K]", min_value=290.0, max_value=310.0,
                               value=298.1, step=0.1)
        islem = st.number_input("İşlem sıcaklığı [K]", min_value=300.0, max_value=320.0,
                                value=308.6, step=0.1)
        devir = st.number_input("Devir hızı [rpm]", min_value=1000, max_value=3000,
                                value=1551, step=10)
    with sag:
        tork = st.number_input("Tork [Nm]", min_value=0.0, max_value=100.0,
                               value=42.8, step=0.1)
        asinma = st.number_input("Takım aşınması [dk]", min_value=0, max_value=300,
                                 value=0, step=1)
    gonder = st.form_submit_button("Tahmin Et")

# ---------- API'ye istek ve sonuç (Adım 4.3) ----------
if gonder:
    istek = {
        "type": tip,
        "air_temperature": hava,
        "process_temperature": islem,
        "rotational_speed": int(devir),
        "torque": tork,
        "tool_wear": int(asinma),
    }
    try:
        with st.spinner("Model düşünüyor..."):
            cevap = requests.post(f"{API_URL}/predict", json=istek, timeout=10)
    except requests.exceptions.RequestException:
        st.error("API'ye bağlanılamadı. Uvicorn çalışıyor mu?")
        st.stop()

    if cevap.status_code == 200:
        sonuc = cevap.json()
        olasilik = sonuc["ariza_olasiligi"]
        if sonuc["ariza_tahmini"] == 1:
            st.error(sonuc["mesaj"])
        else:
            st.success(sonuc["mesaj"])
        st.metric("Arıza olasılığı", f"%{olasilik * 100:.1f}")
        st.progress(olasilik)
        st.caption(
            f"Tahmini yapan model: predictive-maintenance-rf v{sonuc['model_versiyonu']}"
        )
    elif cevap.status_code == 422:
        st.warning("Girilen değerlerden bazıları geçersiz:")
        for hata in cevap.json()["detail"]:
            st.write(f"- **{hata['loc'][-1]}**: {hata['msg']}")
    else:
        st.error(f"Beklenmeyen hata ({cevap.status_code}): {cevap.text}")

    with st.expander("API'ye gönderilen istek (JSON)"):
        st.json(istek)
