import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Predictor BTC IA", page_icon="📈", layout="centered")

st.title("📈 Predictor Estadístico BTC")
st.caption("Análisis en vivo de Bitcoin, ETFs, S&P 500 y Dólar (DXY)")

horizonte = st.selectbox(
    "Horizonte de proyección:",
    options=[1, 7, 30],
    format_func=lambda x: f"Próximas 24 horas ({x} día)" if x == 1 else f"Próximos {x} días"
)

@st.cache_data(ttl=1800)
def obtener_y_entrenar(dias):
    tickers = ["BTC-USD", "IBIT", "^GSPC", "DX-Y.NYB"]
    datos = yf.download(tickers, period="2y", interval="1d", progress=False)["Close"]
    datos = datos.ffill().dropna()

    df = pd.DataFrame(index=datos.index)
    df["BTC"] = datos["BTC-USD"]
    df["Ret_BTC"] = datos["BTC-USD"].pct_change()
    df["Ret_IBIT"] = datos["IBIT"].pct_change()
    df["Ret_SP500"] = datos["^GSPC"].pct_change()
    df["Ret_DXY"] = datos["DX-Y.NYB"].pct_change()

    # Indicadores técnicos
    df["SMA_7"] = df["BTC"].rolling(7).mean() / df["BTC"] - 1
    df["SMA_30"] = df["BTC"].rolling(30).mean() / df["BTC"] - 1
    df["Volatilidad"] = df["Ret_BTC"].rolling(14).std()

    # Cálculo de RSI (14 días)
    delta = df["BTC"].diff()
    ganancia = (delta.where(delta > 0, 0)).rolling(14).mean()
    perdida = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = ganancia / perdida
    df["RSI"] = 100 - (100 / (1 + rs))

    # Objetivo: 1 si sube en 'dias', 0 si baja
    df["Objetivo"] = (df["BTC"].shift(-dias) > df["BTC"]).astype(int)

    features = ["Ret_BTC", "Ret_IBIT", "Ret_SP500", "Ret_DXY", "SMA_7", "SMA_30", "Volatilidad", "RSI"]
    df_entrenamiento = df.dropna().iloc[:-dias]

    X = df_entrenamiento[features]
    y = df_entrenamiento["Objetivo"]

    modelo = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    modelo.fit(X, y)

    # Datos más recientes para predecir hoy
    hoy = df[features].dropna().iloc[[-1]]
    probabilidades = modelo.predict_proba(hoy)[0]
    precio_actual = df["BTC"].iloc[-1]
    rsi_actual = df["RSI"].iloc[-1]

    return probabilidades[1] * 100, probabilidades[0] * 100, precio_actual, rsi_actual, df["BTC"].tail(60)

if st.button("🔄 Actualizar análisis en vivo", use_container_width=True):
    st.cache_data.clear()

with st.spinner("Analizando bolsa y entrenando modelo..."):
    prob_sube, prob_baja, precio, rsi, historial = obtener_y_entrenar(horizonte)

st.metric(label="Precio Actual Bitcoin (USD)", value=f"${precio:,.2f}")

col1, col2 = st.columns(2)
col1.metric("🟢 Probabilidad de ALZA", f"{prob_sube:.1f}%")
col2.metric("🔴 Probabilidad de BAJA", f"{prob_baja:.1f}%")

st.progress(int(prob_sube))

st.subheader("📊 Contexto Técnico")
estado_rsi = "Sobreventa (posible rebote)" if rsi < 30 else ("Sobrecompra (posible corrección)" if rsi > 70 else "Neutral")
st.write(f"**RSI (14 días):** {rsi:.1f} — *{estado_rsi}*")

st.line_chart(historial)
st.caption("⚠️ Herramienta de análisis estadístico histórico. No garantiza resultados futuros ni constituye asesoría financiera.")
