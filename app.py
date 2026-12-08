import streamlit as st
from skyfield.api import load
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(page_title="ORBIT-GUARD AI | Space Control", layout="wide")
st.title("🛰️ ORBIT-GUARD AI: Space Debris Tracking & Collision Avoidance System")
st.markdown("**ISRO/NASA Standard Astrodynamics & AI Mission Control Dashboard**")

st.sidebar.header("⚙️ Mission Control Parameters")
num_sats = st.sidebar.slider("Active Satellites to Scan", 20, 150, 60)
safe_margin = st.sidebar.slider("Target Safe Distance (km)", 50, 200, 100)
sat_mass = st.sidebar.number_input("Satellite Mass (kg)", value=500.0)

@st.cache_resource
def load_space_data():
    return load.tle_file('active_sats.txt'), load.tle_file('space_debris.txt')

sats, debs = load_space_data()

ts = load.timescale()
t_now = ts.now()
minutes = np.arange(0, 24 * 60, 20)
times = ts.utc(t_now.utc[0], t_now.utc[1], t_now.utc[2], t_now.utc[3], t_now.utc[4] + minutes)

sats_sub, deb_sub = sats[:num_sats], debs[:60]
sat_pos = np.array([s.at(times).position.km for s in sats_sub])
deb_pos = np.array([d.at(times).position.km for d in deb_sub])

records = []
for i, sat in enumerate(sats_sub):
    dist = np.linalg.norm(deb_pos - sat_pos[i], axis=1)
    min_d = np.min(dist, axis=1)
    min_t = np.argmin(dist, axis=1)
    for j, d_km in enumerate(min_d):
        t_idx = min_t[j]
        v_rel = np.linalg.norm(sat.at(times[t_idx]).velocity.km_per_s - deb_sub[j].at(times[t_idx]).velocity.km_per_s)
        status = "HIGH RISK" if d_km < 50 else ("MEDIUM RISK" if d_km < 150 else "SAFE")
        records.append({"Satellite": sat.name, "Debris": deb_sub[j].name, "Min_Distance_km": round(d_km, 2), "Rel_Speed_kms": round(v_rel, 2), "Time_UTC": times[t_idx].utc_strftime('%Y-%m-%d %H:%M'), "Status": status})

df = pd.DataFrame(records).sort_values("Min_Distance_km")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Tracked Satellites", len(sats))
c2.metric("Debris Objects", len(debs))
c3.metric("High Risk Alerts", len(df[df["Status"] == "HIGH RISK"]))
c4.metric("Closest Approach", f"{df.iloc[0]['Min_Distance_km']} km")

top = df.iloc[0]
dv = round(max(0.1, ((safe_margin - top['Min_Distance_km']) * 0.08) + (top['Rel_Speed_kms'] * 0.15)), 3)
fuel_g = round(sat_mass * (1 - np.exp(-dv / (220.0 * 9.80665))) * 1000, 2)

st.error(f"🚨 **CRITICAL CONJUNCTION ALERT:** `{top['Satellite']}` vs `{top['Debris']}` | Distance: **{top['Min_Distance_km']} km** at **{top['Time_UTC']} UTC**")
st.success(f"🛡️ **AI AVOIDANCE ADVISORY:** Execute Radial Burn **+{dv} m/s** | Estimated Propellant Required: **{fuel_g} grams**")

col_left, col_right = st.columns([1.2, 1])
with col_left:
    st.subheader("📋 Top 10 Closest Orbital Approaches")
    st.dataframe(df.head(10), use_container_width=True)

with col_right:
    st.subheader("🌍 3D Orbital Trajectory View")
    t_sat = [s for s in sats_sub if s.name == top['Satellite']][0]
    t_deb = [d for d in deb_sub if d.name == top['Debris']][0]
    s_xyz, d_xyz = t_sat.at(times).position.km, t_deb.at(times).position.km
    u, v = np.mgrid[0:2*np.pi:30j, 0:np.pi:15j]
    fig = go.Figure()
    fig.add_trace(go.Surface(x=6371*np.cos(u)*np.sin(v), y=6371*np.sin(u)*np.sin(v), z=6371*np.cos(v), colorscale='Blues', showscale=False, opacity=0.8))
    fig.add_trace(go.Scatter3d(x=s_xyz[0], y=s_xyz[1], z=s_xyz[2], mode='lines', line=dict(color='lime', width=4), name=top['Satellite']))
    fig.add_trace(go.Scatter3d(x=d_xyz[0], y=d_xyz[1], z=d_xyz[2], mode='lines', line=dict(color='red', width=4), name=top['Debris']))
    fig.update_layout(template="plotly_dark", margin=dict(l=0, r=0, t=0, b=0), height=400)
    st.plotly_chart(fig, use_container_width=True)
