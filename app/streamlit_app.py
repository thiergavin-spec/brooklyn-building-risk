import streamlit as st
import pandas as pd
import numpy as np
import pydeck as pdk
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Brooklyn Building Risk", layout="wide")

# Data lives in ../data relative to this file, so it works locally and on Streamlit Cloud
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Test-year results from notebook 03 (target years 2023-2025, top-10% flag)
MODEL_LIFT = 5.0
MODEL_RECALL = 50
RULE_RECALL = 46
ENTRANT_RECALL = 15

HISTORY_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
HISTORY_COLUMNS = ["viol_2019", "viol_2020", "viol_2021", "viol_2022",
                   "viol_2023", "viol_2024", "viol_2025", "viol_2026_annualized"]


# ---------- Loading data ----------

def load_latest():
    return pd.read_csv(DATA_DIR / "predictions_latest.csv")


def load_check():
    check = pd.read_csv(DATA_DIR / "predictions_2026_check.csv")
    return check.dropna(subset=["latitude", "longitude"])


# st.cache_data keeps the CSV in memory so the app does not re-read it on every click
load_latest = st.cache_data(load_latest)
load_check = st.cache_data(load_check)


# ---------- Small helpers ----------

# Light yellow (low risk) to dark red (high risk). Raising the share to a power keeps
# most buildings pale so the riskiest ones stand out.
def risk_colors(percentile):
    share = (np.asarray(percentile) / 100) ** 5
    low = np.array([255, 237, 160])
    high = np.array([189, 0, 38])
    rgb = low + (high - low) * share[:, None]
    return rgb.astype(int).tolist()


# Violations per unit for every building and year, so we can compare a building to Brooklyn
def per_unit_table(df):
    per_unit = df[HISTORY_COLUMNS].div(df["units"], axis=0)
    per_unit.columns = HISTORY_YEARS
    return per_unit


def make_map(map_df, selected_row):
    layers = [pdk.Layer(
        "ScatterplotLayer",
        id="buildings",
        data=map_df,
        get_position="[longitude, latitude]",
        get_fill_color="color",
        get_radius="radius",
        radius_min_pixels=2,
        radius_max_pixels=12,
        pickable=True,
        auto_highlight=True,
    )]

    if selected_row is None:
        view = pdk.ViewState(latitude=40.65, longitude=-73.95, zoom=10.3)
    else:
        view = pdk.ViewState(latitude=float(selected_row["latitude"]),
                             longitude=float(selected_row["longitude"]), zoom=14.5)
        ring = pd.DataFrame({"latitude": [selected_row["latitude"]],
                             "longitude": [selected_row["longitude"]]})
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            id="selected",
            data=ring,
            get_position="[longitude, latitude]",
            get_radius=30,
            stroked=True,
            filled=False,
            get_line_color=[0, 0, 0],
            line_width_min_pixels=3,
            radius_min_pixels=10,
        ))

    tooltip = {"text": "{address}\nRisk percentile: {risk_percentile}"}
    return pdk.Deck(layers=layers, initial_view_state=view, tooltip=tooltip, map_style=None)


# ---------- Page header ----------

st.title("Brooklyn building distress early-warning map")

st.markdown(
    f"**If inspectors checked the 10% of buildings our model ranks riskiest, they would catch about "
    f"{MODEL_RECALL}% of the buildings that end up in next year's top 10% for serious violations per unit "
    f"({MODEL_LIFT}x better than picking at random).**"
)

st.warning(
    "These scores are **model estimates built from public data** (HPD violations, HPD complaints and PLUTO). "
    "They are **not inspection results**, and they say nothing about any owner's conduct or any apartment's condition."
)

with st.expander("How good is this model, and what are its limits?"):
    st.markdown(
        f"""
- **What the model uses:** this year's and last year's violations, HPD tenant complaints (total, per unit, heat/hot water, change),
  size, age, assessed value and building class. Complaints raised the catch rate only slightly (from about 49% to 50%).
- **Test result (target years 2023-2025):** flagging the model's top 10% catches about {MODEL_RECALL}% of next year's
  top-10% buildings. A simple rule, "flag this year's worst buildings", already catches about {RULE_RECALL}%.
- **First-time entrants are hard.** About half of next year's top-10% buildings are *not* in this year's top 10%.
  The model catches only about {ENTRANT_RECALL}% of those (random would catch about 10%).
- **Population is a proxy:** Brooklyn lots with 6+ residential units built 1800-1973, excluding NYCHA, condos and co-ops.
  It is not the official list of rent-stabilized buildings.
- **Latest data:** violations through mid-December 2026 and complaints through 2026-12-15. 2026 counts are annualized
  (about x 1.05), so the live score predicts 2027.
- **Assessed value** is a single 2026 snapshot applied to all years.
"""
    )

# ---------- Sidebar controls ----------

latest = load_latest()
per_unit = per_unit_table(latest)

st.sidebar.header("Find buildings")
query = st.sidebar.text_input("Search by address or BBL", placeholder="e.g. 1677 PRESIDENT or 3012345678")
min_percentile = st.sidebar.slider("Show buildings at or above risk percentile", 0, 100, 0)

st.sidebar.header("2026 check")
show_check = st.sidebar.checkbox("Show what we predicted for 2026 vs what happened")

# Search: a pick from the list overrides a map click
search_bbl = None
if query.strip():
    text = query.strip()
    is_bbl = latest["bbl"].astype(str) == text
    in_address = latest["address"].str.contains(text, case=False, regex=False, na=False)
    matches = latest[is_bbl | in_address].head(50)
    if matches.empty:
        st.sidebar.warning("No building matches that search.")
    else:
        labels = (matches["address"] + " (BBL " + matches["bbl"].astype(str) + ")").tolist()
        picked = st.sidebar.selectbox("Matches", labels)
        search_bbl = int(matches.iloc[labels.index(picked)]["bbl"])

# ---------- Build the map data ----------

if show_check:
    check = load_check()
    check = check[check["risk_percentile"] >= min_percentile].copy()

    flagged = check["risk_percentile"] > 90
    happened = check["actual_distress_2026"] == 1
    category = np.where(flagged & happened, "hit",
               np.where(flagged & ~happened, "false alarm",
               np.where(~flagged & happened, "missed", "other")))
    colors = {"hit": [0, 150, 70, 220], "false alarm": [90, 90, 90, 200],
              "missed": [255, 140, 0, 220], "other": [190, 190, 190, 60]}
    map_df = check.assign(color=[colors[c] for c in category],
                          radius=np.where(category == "other", 15, 40))
    map_df = map_df.assign(order=(category != "other").astype(int)).sort_values("order")
    map_df["risk_percentile"] = map_df["risk_percentile"].round(1)
else:
    shown = latest[latest["risk_percentile"] >= min_percentile].copy()
    shown = shown.sort_values("risk_score")
    share = shown["risk_percentile"].values / 100
    map_df = shown.assign(color=risk_colors(shown["risk_percentile"].values),
                          radius=15 + 60 * share ** 3)

# ---------- 2026 check summary ----------

if show_check:
    st.subheader("2026 check: predicted vs actual")
    check_all = load_check()
    n_flagged = int((check_all["risk_percentile"] > 90).sum())
    n_happened = int((check_all["actual_distress_2026"] == 1).sum())
    n_hits = int(((check_all["risk_percentile"] > 90) & (check_all["actual_distress_2026"] == 1)).sum())

    col1, col2, col3 = st.columns(3)
    col1.metric("Buildings flagged (top 10% of our 2026 predictions)", f"{n_flagged:,}")
    col2.metric("Of those, actually in the top 10% in 2026", f"{n_hits / n_flagged:.0%}")
    col3.metric("Share of all 2026 top-10% buildings we caught", f"{n_hits / n_happened:.0%}")
    st.caption(
        "Predictions use 2025 features and a model trained only on earlier years. "
        "2026 data runs through mid-December (not a full year), so treat this as a sanity check. "
        "Random flagging would score about 10% on both of the last two numbers."
    )
    st.markdown("🟢 predicted and happened &nbsp; ⚫ predicted, did not happen &nbsp; "
                "🟠 happened, not predicted &nbsp; ⚪ everything else")
else:
    st.markdown("Each dot is a building: **darker and larger = higher predicted risk** of being in the top 10% "
                "for serious violations per unit next year (2027). Click a dot or use the search box.")

# ---------- Map ----------

selected_row = None
if search_bbl is not None:
    found = latest[latest["bbl"] == search_bbl]
    if not found.empty and pd.notna(found.iloc[0]["latitude"]):
        selected_row = found.iloc[0]

deck = make_map(map_df, selected_row)
event = st.pydeck_chart(deck, on_select="rerun", selection_mode="single-object", key="map", height=520)

# Map click (used only if nothing was picked in the search box)
clicked_bbl = None
objects = event.selection.objects if event and event.selection else {}
if objects.get("buildings"):
    clicked_bbl = int(objects["buildings"][0]["bbl"])

selected_bbl = search_bbl if search_bbl is not None else clicked_bbl

# ---------- Building detail ----------

st.subheader("Building detail")

if selected_bbl is None:
    st.info("Select a building on the map or search for one in the sidebar.")
else:
    found = latest[latest["bbl"] == selected_bbl]
    if found.empty:
        st.warning("No detail is available for that building.")
    else:
        building = found.iloc[0]
        position = found.index[0]

        st.markdown(f"### {building['address']}  (BBL {int(building['bbl'])})")

        if pd.notna(building["floors"]):
            floors_text = f"{int(building['floors'])} floors"
        else:
            floors_text = "floors unknown"

        left, right = st.columns([1, 2])

        with left:
            st.metric("Risk percentile (for 2027)", f"{building['risk_percentile']:.0f}")
            st.write(f"Model risk score: **{building['risk_score']:.1%}** chance of being in next year's top 10% "
                     f"(the average building is about 10%).")
            st.write(f"Built **{int(building['yearbuilt'])}** (age {int(building['building_age'])}) | "
                     f"**{int(building['units'])}** units | "
                     f"{floors_text} | "
                     f"class {building['bldgclass']}")

            factors = [building[c] for c in ["factor_1", "factor_2", "factor_3"] if pd.notna(building[c]) and building[c] != ""]
            st.markdown("**Top factors raising this score**")
            if factors:
                for factor in factors:
                    st.markdown(f"- {factor}")
                st.caption("Factors the model leans on most for this building compared with a typical one. "
                           "They are associations, not causes.")
            else:
                st.write("No single factor stands out; this building scores near or below typical.")

            if show_check:
                check_row = load_check()
                check_row = check_row[check_row["bbl"] == selected_bbl]
                if not check_row.empty:
                    row = check_row.iloc[0]
                    outcome = "was" if row["actual_distress_2026"] == 1 else "was not"
                    st.markdown("**2026 check**")
                    st.write(f"We predicted percentile **{row['risk_percentile']:.0f}** for 2026. "
                             f"The building **{outcome}** in the top 10% of 2026 violations per unit.")

        with right:
            building_series = per_unit.loc[position]
            median_any = per_unit.where(per_unit > 0).median()
            top10_cutoff = per_unit.quantile(0.90)

            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(HISTORY_YEARS, building_series.values, color="steelblue", label="This building")
            ax.plot(HISTORY_YEARS, median_any.values, color="darkorange", marker="o",
                    label="Brooklyn median (buildings with at least one violation)")
            ax.plot(HISTORY_YEARS, top10_cutoff.values, color="gray", linestyle="--",
                    label="Top-10% cutoff in our buildings")
            ax.set_title("Class B+C violations per unit, 2019-2026")
            ax.set_xlabel("Year (2026 annualized from data through Dec 13)")
            ax.set_ylabel("Violations per unit")
            # Legend below the chart so it does not cover the bars
            ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption("Median of all buildings is zero in most years, so the orange line compares with buildings "
                       "that had at least one violation.")

        raw_counts = pd.DataFrame({"Year": HISTORY_YEARS,
                                   "B+C violations": latest.loc[position, HISTORY_COLUMNS].values})
        with st.expander("Violation counts by year"):
            st.dataframe(raw_counts, hide_index=True)

st.caption("Sources: NYC HPD Housing Maintenance Code Violations, HPD Complaints and Problems, and NYC DCP PLUTO (NYC Open Data). "
           "Student project (NYU Stern Data Bootcamp). Scores are estimates, not inspection results.")
