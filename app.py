import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sommtempo · Simulador de calidad", page_icon="🍷", layout="centered")


@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")


paq = cargar_paquete()
modelo = paq["modelo"]
FEATURES = paq["features"]
RANGOS = paq["rangos"]
CASOS = paq["casos_prueba"]
UMBRAL = paq["umbral_calidad"]

ETIQUETAS = {
    "fixed_acidity": "Acidez fija (g/L)",
    "volatile_acidity": "Acidez volátil (g/L)",
    "citric_acid": "Ácido cítrico (g/L)",
    "residual_sugar": "Azúcar residual (g/L)",
    "chlorides": "Cloruros (g/L)",
    "free_sulfur_dioxide": "SO₂ libre (mg/L)",
    "total_sulfur_dioxide": "SO₂ total (mg/L)",
    "density": "Densidad (g/cm³)",
    "pH": "pH",
    "sulphates": "Sulfatos (g/L)",
    "alcohol": "Alcohol (% vol.)",
}
MEDICIONES = [c for c in FEATURES if c != "tipo_blanco"]

# Valores iniciales (se guardan una sola vez)
for c in MEDICIONES:
    st.session_state.setdefault(f"v_{c}", float(RANGOS[c]["mediana"]))
st.session_state.setdefault("tipo", "Tinto")
st.session_state.setdefault("caso", "— Escribir mis datos —")


def aplicar_caso():
    nombre = st.session_state["caso"]
    if nombre in CASOS:
        valores = CASOS[nombre]["valores"]
        for c in MEDICIONES:
            st.session_state[f"v_{c}"] = float(valores[c])
        st.session_state["tipo"] = "Blanco" if valores["tipo_blanco"] == 1 else "Tinto"


st.title("🍷 Sommtempo")
st.subheader("Simulador de calidad del vino")
st.write(
    "Ingrese las mediciones de laboratorio de su lote. El modelo estima si el vino "
    f"alcanzaría **calidad alta** (puntaje de cata de {UMBRAL} o más, en una escala de 0 a 10)."
)

st.selectbox(
    "Cargar un caso de prueba",
    ["— Escribir mis datos —"] + list(CASOS.keys()),
    key="caso",
    on_change=aplicar_caso,
)

st.radio("Tipo de vino", ["Tinto", "Blanco"], key="tipo", horizontal=True)

col1, col2 = st.columns(2)
for i, c in enumerate(MEDICIONES):
    with (col1 if i % 2 == 0 else col2):
        r = RANGOS[c]
        paso = max((r["max"] - r["min"]) / 200, 0.0001)
        st.number_input(
            ETIQUETAS[c],
            min_value=float(r["min"]),
            max_value=float(r["max"]),
            step=float(paso),
            format="%.4f",
            key=f"v_{c}",
        )

if st.button("Predecir", type="primary", use_container_width=True):
    datos = {c: st.session_state[f"v_{c}"] for c in MEDICIONES}
    datos["tipo_blanco"] = 1 if st.session_state["tipo"] == "Blanco" else 0
    fila = pd.DataFrame([datos])[FEATURES]

    prediccion = int(modelo.predict(fila)[0])
    prob = float(modelo.predict_proba(fila)[0, 1])

    st.metric("Probabilidad de calidad alta", f"{prob:.1%}")
    if prediccion == 1:
        st.success("El modelo espera **calidad alta**. Puede considerar este lote para embotellado de gama alta.")
    else:
        st.info("El modelo **no espera calidad alta**. Conviene seguir afinando el lote antes de decidir.")

st.caption(
    "Es un apoyo para la decisión: la decisión final la toma el enólogo. "
    "Modelo Random Forest entrenado con el conjunto de datos Wine Quality de la UCI "
    "(Cortez et al., 2009, https://doi.org/10.24432/C56S3T). "
    "Esta aplicación no pide ni guarda datos personales."
)
