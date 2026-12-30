import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Predictor Cripto IA", page_icon="📈", layout="centered")

st.title("📈 Predictor Estadístico Cripto")
st.caption("Análisis en vivo con Machine Learning, ETFs, S&P 500 y Dólar (DXY)")

CRIPTOS = {
    "Bitcoin (BTC)": "BTC-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Solana (SOL)": "SOL-USD",
    "Ripple (XRP)": "XRP-USD",
    "BNB (BNB)": "BNB-USD"
}

col_sel1, col_sel2 = st.columns(2)
with col_sel1:
    cripto_nombre = st.selectbox("Criptomoneda:", list(CRIPTOS.keys()))
with col_sel2:
    horizonte = st.selectbox(
        "Proyección:",
        options=[1, 7, 30],
        format_func=lambda x: "24 horas" if x == 1 else f"{x} días"
    )

ticker_cripto = CRIPTOS[cripto_nombre]

@st.cache_data(ttl=1800)
def obtener_y_entrenar(ticker, dias):
    tickers = [ticker, "BTC-USD", "IBIT", "^GSPC", "DX-Y.NYB"]
    tickers_unicos = list(dict.fromkeys(tickers))
    datos = yf.download(tickers_unicos, period="2y", interval="1d", progress=False)["Close"]
    datos = datos.ffill().dropna()

    df = pd.DataFrame(index=datos.index)
    df["Precio"] = datos[ticker]
    df["Ret_Activo"] = datos[ticker].pct_change()
    df["Ret_BTC"] = datos["BTC-USD"].pct_change()
    df["Ret_IBIT"] = datos["IBIT"].pct_change()
    df["Ret_SP500"] = datos["^GSPC"].pct_change()
    df["Ret_DXY"] = datos["DX-Y.NYB"].pct_change()

    # Indicadores técnicos
    df["SMA_7"] = df["Precio"].rolling(7).mean() / df["Precio"] - 1
    df["SMA_30"] = df["Precio"].rolling(30).mean() / df["Precio"] - 1
    df["Volatilidad"] = df["Ret_Activo"].rolling(14).std()

    # Cálculo de RSI (14 días)
    delta = df["Precio"].diff()
    ganancia = (delta.where(delta > 0, 0)).rolling(14).mean()
    perdida = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = ganancia / perdida
    df["RSI"] = 100 - (100 / (1 + rs))

    # Objetivo: 1 si sube en 'dias', 0 si baja
    df["Objetivo"] = (df["Precio"].shift(-dias) > df["Precio"]).astype(int)

    features = ["Ret_Activo", "Ret_BTC", "Ret_IBIT", "Ret_SP500", "Ret_DXY", "SMA_7", "SMA_30", "Volatilidad", "RSI"]
    df_entrenamiento = df.dropna().iloc[:-dias]

    X = df_entrenamiento[features]
    y = df_entrenamiento["Objetivo"]

    modelo = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    modelo.fit(X, y)

    hoy = df[features].dropna().iloc[[-1]]
    probabilidades = modelo.predict_proba(hoy)[0]
    precio_actual = df["Precio"].iloc[-1]
    rsi_actual = df["RSI"].iloc[-1]

    # Soportes y resistencias de los últimos 30 días
    ultimos_30 = df["Precio"].tail(30)
    soporte = ultimos_30.min()
    resistencia = ultimos_30.max()

    return probabilidades[1] * 100, probabilidades[0] * 100, precio_actual, rsi_actual, soporte, resistencia, df["Precio"].tail(60)

if st.button("🔄 Actualizar análisis en vivo", use_container_width=True):
    st.cache_data.clear()

with st.spinner(f"Analizando {cripto_nombre} y mercado bursátil..."):
    prob_sube, prob_baja, precio, rsi, soporte, resistencia, historial = obtener_y_entrenar(ticker_cripto, horizonte)

formato_precio = f"${precio:,.4f}" if precio < 10 else f"${precio:,.2f}"
st.metric(label=f"Precio Actual {cripto_nombre}", value=formato_precio)

col1, col2 = st.columns(2)
col1.metric("🟢 Probabilidad de ALZA", f"{prob_sube:.1f}%")
col2.metric("🔴 Probabilidad de BAJA", f"{prob_baja:.1f}%")

st.progress(int(prob_sube))

st.subheader("📊 Niveles Clave y Contexto Técnico")
col_s, col_r = st.columns(2)
col_s.metric("🛡️ Soporte (30d)", f"${soporte:,.4f}" if soporte < 10 else f"${soporte:,.2f}")
col_r.metric("🚧 Resistencia (30d)", f"${resistencia:,.4f}" if resistencia < 10 else f"${resistencia:,.2f}")

estado_rsi = "Sobreventa (posible rebote)" if rsi < 30 else ("Sobrecompra (posible corrección)" if rsi > 70 else "Neutral")
st.write(f"**RSI (14 días):** {rsi:.1f} — *{estado_rsi}*")

st.line_chart(historial)
st.caption("⚠️ Herramienta de análisis estadístico histórico. No garantiza resultados futuros ni constituye asesoría financiera.")
