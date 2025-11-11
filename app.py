import os
import io
import time
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import streamlit as st
import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import shape
from shapely.ops import unary_union
import folium
from streamlit_folium import st_folium
from folium import Element

from utils.map_utils import (
    LAND_COLORS,
    normalize_land_type,
    add_layer_to_map,
    add_legend,
    to_metric_crs,
)

APP_TITLE = "LLM-Based Geotagging and Mapping System for Bhansra Region"
DATA_DIR = Path(__file__).parent / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = Path(__file__).parent / "outputs"

for d in [DATA_DIR, UPLOAD_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ---- Streamlit layout ----
st.set_page_config(page_title=APP_TITLE, layout="wide")
st.title(APP_TITLE)

# Ensure a render counter exists to provide unique keys for folium components
if "render_id" not in st.session_state:
    st.session_state["render_id"] = 0

# Sidebar controls
with st.sidebar:
    st.header("Controls")
    nl_command = st.text_input("Command", value="", placeholder="Type a command…")
    run_cmd = st.button("Run Command")

    st.markdown("---")
    show_map = st.checkbox("Show map", value=False)
    st.caption("Uncheck to run analytical commands without rendering the map.")
    st.markdown("---")
    export_btn = st.button("Export Map to outputs/map_bhansra.html")

# File uploader allows multiple files
uploaded_files = st.file_uploader(
    "Upload shapefile components (.shp, .dbf, .shx, .prj)",
    type=["shp", "dbf", "shx", "prj"],
    accept_multiple_files=True,
    help=None,
)


def _group_uploaded_files(files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> Dict[str, Dict[str, bytes]]:
    groups: Dict[str, Dict[str, bytes]] = {}
    for f in files:
        name = Path(f.name)
        stem = name.stem  # without extension
        ext = name.suffix.lower().lstrip('.')  # extension without dot
        # Keep a sane stem for grouping, Streamlit provides only filename; we use full stem
        groups.setdefault(stem, {})[ext] = f.read()
    return groups


def _persist_shapefile_set(stem: str, parts: Dict[str, bytes]) -> Path:
    ts = int(time.time())
    target_dir = UPLOAD_DIR / f"{stem}_{ts}"
    target_dir.mkdir(parents=True, exist_ok=True)
    for ext, data in parts.items():
        (target_dir / f"{stem}.{ext}").write_bytes(data)
    return target_dir / f"{stem}.shp"


def _infer_land_type_from_stem(stem: str) -> str:
    # Normalize based on expected Bhansra naming
    # Examples: Bareland_Bhansra, Cropland_Bhansra, Roads_Bhansra, Settlement_Bhansra, Waterbody_Bhansra, Landmark_Bhansra
    return normalize_land_type(stem)


def _calc_total_area(gdf: gpd.GeoDataFrame) -> Tuple[float, float]:
    gdf_m, _ = to_metric_crs(gdf)
    area_m2 = float(gdf_m.geometry.area.sum())
    area_km2 = area_m2 / 1e6
    return area_m2, area_km2


def _calc_total_length(gdf: gpd.GeoDataFrame) -> Tuple[float, float]:
    gdf_m, _ = to_metric_crs(gdf)
    length_m = float(gdf_m.geometry.length.sum())
    length_km = length_m / 1000.0
    return length_m, length_km


@st.cache_data(show_spinner=False)
def load_layers_from_upload(files: List[st.runtime.uploaded_file_manager.UploadedFile]) -> Dict[str, gpd.GeoDataFrame]:
    if not files:
        return {}
    groups = _group_uploaded_files(files)
    layer_gdfs: Dict[str, gpd.GeoDataFrame] = {}
    for stem, parts in groups.items():
        # Require minimum parts
        if 'shp' not in parts or 'dbf' not in parts:
            # Skip incomplete sets
            continue
        shp_path = _persist_shapefile_set(stem, parts)
        try:
            gdf = gpd.read_file(shp_path)
            if gdf.empty:
                continue
            # Ensure CRS
            if gdf.crs is None:
                # Try to set from .prj if present
                prj_path = shp_path.with_suffix('.prj')
                if prj_path.exists():
                    try:
                        gdf = gdf.set_crs(gpd.read_file(shp_path).crs)
                    except Exception:
                        pass
            if gdf.crs is None:
                # default to WGS84 as last resort
                gdf = gdf.set_crs(4326, allow_override=True)
            land_type = _infer_land_type_from_stem(stem)
            gdf = gdf.copy()
            gdf["land_type"] = land_type
            layer_gdfs[land_type] = gdf
        except Exception as e:
            st.warning(f"Failed to read {stem}: {e}")
    return layer_gdfs


layers: Dict[str, gpd.GeoDataFrame] = load_layers_from_upload(uploaded_files)

# Merge into single GeoDataFrame (common CRS)
if layers:
    # Choose a target CRS: use the first layer's CRS, then project all to it
    first_crs = next(iter(layers.values())).crs
    merged_list = []
    for lt, gdf in layers.items():
        if gdf.crs != first_crs:
            gdf = gdf.to_crs(first_crs)
        merged_list.append(gdf)
    merged = pd.concat(merged_list, ignore_index=True)
    merged_gdf = gpd.GeoDataFrame(merged, geometry="geometry", crs=first_crs)
else:
    merged_gdf = gpd.GeoDataFrame(columns=["land_type", "geometry"], geometry="geometry", crs=4326)

CUSTOM_CSS_LIVE = """
<style>
  .layers-menu-btn { position:absolute; top:10px; right:10px; z-index:1000; background:#fff; border:1px solid #ccc; border-radius:6px; padding:6px 10px; cursor:pointer; font-size:16px; line-height:1; box-shadow:0 1px 3px rgba(0,0,0,.2); }
  .leaflet-container .leaflet-control-layers { display:none; transform: translateX(8px); transition: transform .2s ease, opacity .2s ease; opacity: 0; }
  body.layers-open .leaflet-container .leaflet-control-layers { display:block; transform: translateX(0); opacity: 1; }
  .layer-action { font-size:11px; color:#1177cc; margin-left:6px; cursor:pointer; user-select:none; }
  .layer-actions { margin-left:8px; opacity:.85; }
</style>
"""

CUSTOM_JS_LIVE = """
<script>
(function(){
  function addMenuButton() {
    const mapRoot = document.querySelector('.leaflet-container') || document.body;
    if (document.querySelector('.layers-menu-btn')) return; // avoid duplicates
    const btn = document.createElement('button');
    btn.className = 'layers-menu-btn';
    btn.title = 'Layers menu';
    btn.textContent = '⋮';
    btn.addEventListener('click', () => {
      document.body.classList.toggle('layers-open');
    });
    mapRoot.appendChild(btn);
  }

  function getLayersControl() {
    for (const k in window) {
      try {
        const v = window[k];
        if (v && v._layers && v._container && typeof v.addTo === 'function') {
          return v;
        }
      } catch (e) {}
    }
    return null;
  }

  function enhanceLayerList() {
    const ctrl = getLayersControl();
    if (!ctrl) return;
    const container = ctrl._container;
    const labels = container.querySelectorAll('.leaflet-control-layers-overlays label, .leaflet-control-layers-base label');
    labels.forEach((label) => {
      if (label.dataset.enhanced) return;
      label.dataset.enhanced = '1';

      const actions = document.createElement('span');
      actions.className = 'layer-actions';

      const rename = document.createElement('span');
      rename.className = 'layer-action';
      rename.textContent = 'rename';

      const del = document.createElement('span');
      del.className = 'layer-action';
      del.textContent = 'delete';

      actions.appendChild(rename);
      actions.appendChild(del);
      label.appendChild(actions);

      function cleanLabelText() {
        return label.textContent.replace(/rename|delete/gi, '').trim();
      }

      function findEntryByName(name) {
        return Object.values(ctrl._layers).find((e) => e && e.name === name);
      }

      rename.addEventListener('click', (e) => {
        e.stopPropagation();
        const currentName = cleanLabelText();
        const entry = findEntryByName(currentName);
        if (!entry) return;
        const newName = prompt('New layer name:', entry.name);
        if (!newName || newName === entry.name) return;
        entry.name = newName;
        if (entry.layer && entry.layer.options) entry.layer.options.name = newName;
        const textNode = Array.from(label.childNodes).find(n => n.nodeType === 3);
        if (textNode) textNode.nodeValue = ' ' + newName + ' ';
      });

      del.addEventListener('click', (e) => {
        e.stopPropagation();
        const currentName = cleanLabelText();
        const entry = findEntryByName(currentName);
        if (!entry) return;
        try { ctrl.removeLayer(entry.layer); } catch(e) {}
        if (ctrl._map && entry.layer) ctrl._map.removeLayer(entry.layer);
        label.remove();
      });
    });
  }

  const obs = new MutationObserver(() => enhanceLayerList());
  obs.observe(document.body, { childList: true, subtree: true });

  addMenuButton();
  enhanceLayerList();
})();
</script>
"""

results_container = st.container()

# Optional map rendering (disabled by default)
if not merged_gdf.empty:
    bounds = merged_gdf.to_crs(4326).total_bounds
    center = [(bounds[1] + bounds[3]) / 2.0, (bounds[0] + bounds[2]) / 2.0]
    zoom = 12
else:
    center = [22.57, 88.36]
    zoom = 12

if show_map:
    m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
    for lt, gdf in layers.items():
        color = LAND_COLORS.get(lt, "#666666")
        add_layer_to_map(m, gdf.to_crs(4326), layer_name=lt, color=color)
    folium.LayerControl(collapsed=False).add_to(m)
    add_legend(m)
    m.get_root().html.add_child(Element(CUSTOM_CSS_LIVE))
    m.get_root().html.add_child(Element(CUSTOM_JS_LIVE))
    st_folium(m, width="100%", height=600, key=f"map_view_{st.session_state['render_id']}")


# ---- Natural language commands ----
def _execute_command(cmd: str, layers: Dict[str, gpd.GeoDataFrame], merged_gdf: gpd.GeoDataFrame) -> Tuple[str, Dict[str, float]]:
    """Parse a small set of domain commands and compute stats.

    Returns a message and statistics dict (e.g., area_km2 by land_type).
    """
    if not cmd.strip():
        return ("", {})

    text = cmd.lower()
    msg = []
    stats: Dict[str, float] = {}

    # Helper projections to metric CRS
    if not merged_gdf.empty:
        metric_gdf, metric_crs = to_metric_crs(merged_gdf)
    else:
        metric_gdf, metric_crs = merged_gdf, merged_gdf.crs

    # Generic area/length calculations by land type keywords
    wants_area = "area" in text or "total area" in text
    wants_length = "length" in text or "total length" in text

    # Map keywords to canonical land types and geometry expectations
    keyword_map = {
        "crop": "Cropland",
        "cropland": "Cropland",
        "settlement": "Settlement",
        "settlements": "Settlement",
        "water": "Waterbody",
        "waterbody": "Waterbody",
        "bare": "Bareland",
        "bareland": "Bareland",
        "road": "Roads",
        "roads": "Roads",
    }

    matched_types = {canonical for k, canonical in keyword_map.items() if k in text}

    # If specific type(s) requested
    for lt in matched_types:
        if lt not in merged_gdf.get("land_type", pd.Series([], dtype=str)).unique():
            # Try layers dict as fallback
            if lt not in layers:
                msg.append(f"No {lt} layer present.")
                continue
        subset = merged_gdf.loc[merged_gdf["land_type"] == lt] if not merged_gdf.empty else layers.get(lt)
        if subset is None or subset.empty:
            msg.append(f"No {lt} geometries available.")
            continue

        if wants_area and lt in {"Cropland", "Settlement", "Waterbody", "Bareland"}:
            a_m2, a_km2 = _calc_total_area(subset)
            stats_key = f"{lt.lower()}_area_km2"
            stats[stats_key] = a_km2
            msg.append(f"Total {lt.lower()} area: {a_km2:.2f} km² ({a_m2:,.0f} m²)")
            st.session_state["highlight"] = lt

        if wants_length and lt in {"Roads"}:
            l_m, l_km = _calc_total_length(subset)
            stats_key = f"{lt.lower()}_length_km"
            stats[stats_key] = l_km
            msg.append(f"Total roads length: {l_km:.2f} km ({l_m:,.0f} m)")
            st.session_state["highlight"] = lt

    # Display only certain layers
    only_layers = []
    for key, canonical in {
        "road": "Roads",
        "roads": "Roads",
        "landmark": "Landmark",
        "landmarks": "Landmark",
        "crop": "Cropland",
        "cropland": "Cropland",
        "bare": "Bareland",
        "bareland": "Bareland",
        "water": "Waterbody",
        "waterbody": "Waterbody",
        "settlement": "Settlement",
        "settlements": "Settlement",
    }.items():
        if key in text and canonical not in only_layers:
            only_layers.append(canonical)

    if ("display only" in text) or ("show only" in text) or ("only" in text and only_layers):
        st.session_state["visible_layers"] = set(only_layers)
        msg.append(f"Displaying only: {', '.join(only_layers)}")

    # Highlight all cropland
    if ("highlight" in text and "crop" in text) or ("highlight" in text and "cropland" in text):
        st.session_state["highlight"] = "Cropland"
        msg.append("Highlighting cropland")

    # Show water bodies near settlements: buffer settlements and intersect waterbody
    if ("near" in text and "water" in text and "settlement" in text):
        if "Waterbody" in layers and "Settlement" in layers:
            # 500 meters proximity by default
            dist_m = 500.0
            settle_m, _ = to_metric_crs(layers["Settlement"])    
            water_m, _ = to_metric_crs(layers["Waterbody"])      
            buf = settle_m.buffer(dist_m)
            buf_union = unary_union(buf.geometry)
            water_near = water_m.loc[water_m.geometry.intersects(buf_union)]
            st.session_state["subset_layer"] = ("Waterbody near settlements", water_near.to_crs(4326))
            msg.append("Filtered water bodies within ~500 m of settlements")
        else:
            msg.append("Need both Waterbody and Settlement layers for this command.")

    return (" ".join(msg), stats)


def _process_and_render(cmd: str) -> None:
    message, stats = _execute_command(cmd, layers, merged_gdf)
    with results_container:
        if message:
            st.success(message)
        if stats:
            for k, v in stats.items():
                st.markdown(f"- **{k.replace('_', ' ').title()}**: {v:.4f}")

    if show_map:
        m2 = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
        visible_layers = st.session_state.get("visible_layers")
        highlight = st.session_state.get("highlight")
        for lt, gdf in layers.items():
            if visible_layers and lt not in visible_layers:
                continue
            color = LAND_COLORS.get(lt, "#666666")
            weight = 2 if highlight == lt else 1
            opacity = 1.0 if (not visible_layers or lt in visible_layers) else 0.2
            add_layer_to_map(m2, gdf.to_crs(4326), layer_name=lt, color=color, weight=weight, opacity=opacity)
        if st.session_state.get("subset_layer") is not None:
            name, sub_gdf = st.session_state["subset_layer"]
            add_layer_to_map(m2, sub_gdf, layer_name=name, color="#00FFFF", weight=3, opacity=1.0)
        folium.LayerControl(collapsed=False).add_to(m2)
        add_legend(m2)
        st.session_state["render_id"] += 1
        m2.get_root().html.add_child(Element(CUSTOM_CSS_LIVE))
        m2.get_root().html.add_child(Element(CUSTOM_JS_LIVE))
        st_folium(m2, width="100%", height=600, key=f"map_view_{st.session_state['render_id']}")


if run_cmd:
    _process_and_render(nl_command)


# ---- Export map ----
if export_btn:
    export_path = OUTPUT_DIR / "map_bhansra.html"
    try:
        # Build map on demand for export (works even if map is hidden)
        m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)
        for lt, gdf in layers.items():
            color = LAND_COLORS.get(lt, "#666666")
            add_layer_to_map(m, gdf.to_crs(4326), layer_name=lt, color=color)
        folium.LayerControl(collapsed=False).add_to(m)
        add_legend(m)
        # Inject three-dot layers menu (CSS + JS) before saving
        CUSTOM_CSS = """
        <style>
          .layers-menu-btn { position:absolute; top:10px; right:10px; z-index:1000; background:#fff; border:1px solid #ccc; border-radius:6px; padding:6px 10px; cursor:pointer; font-size:16px; line-height:1; box-shadow:0 1px 3px rgba(0,0,0,.2); }
          .leaflet-container .leaflet-control-layers { display:none; transform: translateX(8px); transition: transform .2s ease, opacity .2s ease; opacity: 0; }
          body.layers-open .leaflet-container .leaflet-control-layers { display:block; transform: translateX(0); opacity: 1; }
          .layer-action { font-size:11px; color:#1177cc; margin-left:6px; cursor:pointer; user-select:none; }
          .layer-actions { margin-left:8px; opacity:.85; }
        </style>
        """

        CUSTOM_JS = """
        <script>
        (function(){
          function addMenuButton() {
            const mapRoot = document.querySelector('.leaflet-container') || document.body;
            const btn = document.createElement('button');
            btn.className = 'layers-menu-btn';
            btn.title = 'Layers menu';
            btn.textContent = '⋮';
            btn.addEventListener('click', () => {
              document.body.classList.toggle('layers-open');
            });
            mapRoot.appendChild(btn);
          }

          function getLayersControl() {
            for (const k in window) {
              try {
                const v = window[k];
                if (v && v._layers && v._container && typeof v.addTo === 'function') {
                  return v;
                }
              } catch (e) {}
            }
            return null;
          }

          function enhanceLayerList() {
            const ctrl = getLayersControl();
            if (!ctrl) return;
            const container = ctrl._container;
            const labels = container.querySelectorAll('.leaflet-control-layers-overlays label, .leaflet-control-layers-base label');
            labels.forEach((label) => {
              if (label.dataset.enhanced) return;
              label.dataset.enhanced = '1';

              const actions = document.createElement('span');
              actions.className = 'layer-actions';

              const rename = document.createElement('span');
              rename.className = 'layer-action';
              rename.textContent = 'rename';

              const del = document.createElement('span');
              del.className = 'layer-action';
              del.textContent = 'delete';

              actions.appendChild(rename);
              actions.appendChild(del);
              label.appendChild(actions);

              function cleanLabelText() {
                return label.textContent.replace(/rename|delete/gi, '').trim();
              }

              function findEntryByName(name) {
                return Object.values(ctrl._layers).find((e) => e && e.name === name);
              }

              rename.addEventListener('click', (e) => {
                e.stopPropagation();
                const currentName = cleanLabelText();
                const entry = findEntryByName(currentName);
                if (!entry) return;
                const newName = prompt('New layer name:', entry.name);
                if (!newName || newName === entry.name) return;
                entry.name = newName;
                if (entry.layer && entry.layer.options) entry.layer.options.name = newName;
                const textNode = Array.from(label.childNodes).find(n => n.nodeType === 3);
                if (textNode) textNode.nodeValue = ' ' + newName + ' ';
              });

              del.addEventListener('click', (e) => {
                e.stopPropagation();
                const currentName = cleanLabelText();
                const entry = findEntryByName(currentName);
                if (!entry) return;
                try { ctrl.removeLayer(entry.layer); } catch(e) {}
                if (ctrl._map && entry.layer) ctrl._map.removeLayer(entry.layer);
                label.remove();
              });
            });
          }

          const obs = new MutationObserver(() => enhanceLayerList());
          obs.observe(document.body, { childList: true, subtree: true });

          addMenuButton();
          enhanceLayerList();
        })();
        </script>
        """

        m.get_root().html.add_child(Element(CUSTOM_CSS))
        m.get_root().html.add_child(Element(CUSTOM_JS))
        m.save(str(export_path))
        st.success(f"Map exported to {export_path}")
    except Exception as e:
        st.error(f"Failed to export map: {e}")
