# LLM-Based Geotagging and Mapping System for Bhansra Region

A local Streamlit application to upload, visualize, and query multiple Bhansra shapefile layers with natural-language commands.

## Features

- Upload multiple shapefiles (.shp, .dbf, .shx, .prj) at once; each set forms a layer.
- Auto-detect and normalize layer types to: Bareland, Cropland, Roads, Settlement, Waterbody, Landmark.
- Auto-infer CRS and project data to a common CRS for analysis.
- Interactive map (folium) with distinct colors and layer toggles.
- Natural language commands (offline parser) for simple actions, with hooks for LLM integration.
- Export the generated map to `outputs/map_bhansra.html`.

## Folder Structure

```
/bhansra_geotagging_llm/
    ├── app.py
    ├── data/
    │     └── uploads/               # Saved copies of uploaded shapefiles
    ├── utils/
    │     └── map_utils.py
    ├── requirements.txt
    ├── README.md
    └── outputs/
          └── map_bhansra.html       # Exported map
```

## Environment Setup (Ubuntu)

1. Install system libraries for Geo stack (GDAL/PROJ):
   ```bash
   sudo apt-get update && sudo apt-get install -y python3-venv gdal-bin libgdal-dev libspatialindex-dev libgeos-dev libproj-dev
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install Python dependencies:
   ```bash
   pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   ```

## Run the App

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## Example Upload Workflow

1. Click "Upload shapefile components".
2. Select all components for each layer, e.g., `Bareland_Bhansra.shp`, `.dbf`, `.shx`, `.prj`.
3. Repeat for: Cropland, Roads, Settlement, Waterbody, Landmark.
4. The app will display each layer with predefined colors and a legend.

## Natural Language Commands

Type a command in the sidebar and click "Run Command". Examples:

- "Highlight all cropland areas"
- "Show water bodies near settlements"
- "Display only roads and landmarks"
- "Calculate total area of cropland"

The current implementation uses a small offline interpreter to recognize keywords and perform the corresponding GeoPandas operations. For full LLM integration, see below.

## Optional: LLM Integration

You can integrate an LLM to parse richer commands. Two options:

- OpenAI API (requires `OPENAI_API_KEY` env var and code changes to call the API)
- Local model via `transformers` (e.g., a small instruction model loaded on CPU)

For either, adapt `_execute_command` in `app.py` to call your model, returning a structured action (e.g., `{action: 'filter', layer: 'Waterbody', near: 'Settlement', distance_m: 500}`). Then map the action to GeoPandas operations and re-render the map.

## Notes

- All layers are rendered in EPSG:4326; metric calculations are performed in a UTM/metric CRS inferred from data.
- Some shapefiles may need cleaning; invalid geometries are best fixed upstream.
- If Fiona/GeoPandas installation fails, ensure the system libs above are present and try `pip install --no-build-isolation fiona` as a fallback.
