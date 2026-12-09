import os

import requests
import streamlit as st

st.set_page_config(page_title="SmartBus AI", page_icon="🚌", layout="wide")

API_URL = os.getenv("SMARTBUS_API_URL", "").strip()
if not API_URL:
    try:
        API_URL = st.secrets.get("SMARTBUS_API_URL", "")
    except Exception:
        API_URL = ""
API_URL = API_URL.strip().rstrip("/")

st.title("🚌 SmartBus AI")
st.subheader("Intelligent Bus Recommendation System")
st.write("Explore sample Bengaluru routes and generate machine-learning-based ETA and crowd estimates.")

if not API_URL:
    st.error("The backend URL is not configured yet.")
    st.info("After deploying the FastAPI backend, set SMARTBUS_API_URL in Streamlit Community Cloud secrets or environment variables.")
    st.code('SMARTBUS_API_URL = "https://your-backend-name.onrender.com"')
    st.stop()

try:
    response = requests.get(f"{API_URL}/routes", timeout=15)
    response.raise_for_status()
    routes = response.json()["routes"]
except requests.RequestException as exc:
    st.error("Could not reach the SmartBus AI backend. Please try again in a moment.")
    st.caption(f"Connection detail: {exc}")
    st.stop()

route_labels = [f'{r["source"]} → {r["destination"]}' for r in routes]
selected_label = st.selectbox("Select your journey", route_labels)
selected_route = routes[route_labels.index(selected_label)]

left, right = st.columns(2)
with left:
    traffic_label = st.select_slider("Traffic conditions", options=["Low", "Moderate", "Heavy"], value="Moderate")
with right:
    travel_hour = st.slider("Departure hour", min_value=0, max_value=23, value=9, format="%d:00")

traffic_value = {"Low": 1, "Moderate": 2, "Heavy": 3}[traffic_label]

if st.button("Find my bus", type="primary", use_container_width=True):
    payload = {
        "source": selected_route["source"],
        "destination": selected_route["destination"],
        "traffic_level": traffic_value,
        "time_of_day": travel_hour,
    }
    try:
        result = requests.post(f"{API_URL}/recommend", json=payload, timeout=30)
        result.raise_for_status()
        data = result.json()

        st.success(f'Recommended bus: {data["bus"]}')
        a, b, c = st.columns(3)
        a.metric("Estimated arrival", f'{data["eta_minutes"]} min')
        b.metric("Estimated crowd", data["crowd_level"])
        c.metric("Journey distance", f'{data["distance_km"]} km')
        st.caption(data["estimate_type"])
    except requests.RequestException as exc:
        st.error("The recommendation could not be generated. Check that the backend is running.")
        st.caption(str(exc))

st.divider()
st.markdown("### About this demo")
st.write(
    "This portfolio demo trains ETA and crowd models from the sample data stored in this repository. "
    "It does not connect to live BMTC GPS, vehicle telemetry, or real-time passenger counts. "
    "Predictions are illustrative estimates, not official transit information."
)
st.caption("Built with Streamlit, FastAPI, pandas and scikit-learn.")
