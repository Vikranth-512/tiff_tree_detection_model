# Tree Detection Backend System

A stateless backend AI engine for detecting tree canopies using YOLOv8 within parcel boundaries.

## Features

- **YOLOv8 Inference**: State-of-the-art tree detection
- **Geospatial Processing**: Handles CRS transformations and boundary operations
- **High Resolution Support**: Processes ~2.9cm resolution orthomosaics
- **UTM to WGS84 Conversion**: Accurate coordinate transformations
- **Atomic Output**: Reliable JSON output generation
- **Memory Efficient**: Windowed raster processing

## Architecture

```
FastAPI → Geo Pipeline → YOLOv8 → Coordinate Transform → JSON Output
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download YOLOv8 model (optional - will auto-download if not present):
```bash
# The system will automatically download yolov8n.pt on first run
```

## Usage

### Start the API Server

```bash
python main.py
```

The server will start on `http://localhost:8000`

### API Endpoint

**POST** `/analyze/trees`

Request body:
```json
{
  "parcel_id": "parcel_001",
  "orthomosaic_path": "C:/path/to/orthomosaic.tif",
  "boundary_geojson_path": "C:/path/to/boundary.geojson"
}
```

Response:
```json
{
  "status": "success",
  "parcel_id": "parcel_001",
  "crs": {
    "input": "EPSG:32643",
    "output": "EPSG:4326"
  },
  "tree_summary": {
    "total_trees": 386,
    "density_per_acre": 15.2,
    "avg_canopy_area_sq_m": 13.8
  },
  "trees": [
    {
      "tree_id": "uuid",
      "location": {
        "lat": 0.0,
        "lng": 0.0
      },
      "utm_location": {
        "easting": 752250.12,
        "northing": 1153800.45
      },
      "canopy_area_sq_m": 12.4,
      "confidence": 0.91
    }
  ],
  "confidence": {
    "avg_confidence": 0.87,
    "min_confidence": 0.52,
    "max_confidence": 0.98
  }
}
```

## Output

Results are saved atomically to `output/latest.json` with the following structure:

```json
{
  "parcel_id": "parcel_001",
  "timestamp": "2024-01-01T12:00:00Z",
  "summary": {
    "total_trees": 386,
    "density_per_acre": 15.2,
    "avg_canopy_area_sq_m": 13.8,
    "min_canopy_area_sq_m": 2.1,
    "max_canopy_area_sq_m": 45.6,
    "total_canopy_area_sq_m": 5326.8
  },
  "trees": [...],
  "confidence": {...}
}
```

## Key Features

### CRS Alignment
- Input: EPSG:32643 (UTM Zone 43N)
- Output: EPSG:4326 (WGS84 lat/lng)
- Automatic coordinate transformation

### Boundary Processing
- Converts LineStringZ → Polygon
- Handles closed loops and open lines
- Geometry validation and fixing

### Performance Optimizations
- Windowed raster reads (no full image loading)
- Tile filtering (only boundary-intersecting tiles)
- Memory-efficient processing
- 512×512 tiles with 10% overlap

## Data Requirements

### Orthomosaic (TIFF)
- CRS: EPSG:32643
- Bands: RGB (3 channels)
- Resolution: ~2.9cm recommended

### Boundary (GeoJSON)
- Geometry: LineString or Polygon
- CRS: EPSG:32643
- Will be converted to Polygon automatically

## Health Check

**GET** `/health`

Returns: `{"status": "healthy"}`

## Error Handling

The system handles:
- Invalid geometry types
- CRS mismatches
- File reading errors
- Model inference failures
- Coordinate transformation errors

## Development

### Project Structure
```
tree_detection_model/
├── main.py                 # FastAPI application
├── requirements.txt        # Dependencies
├── src/
│   ├── geo_pipeline.py     # Geospatial processing
│   ├── yolo_inference.py   # YOLOv8 inference
│   ├── coordinate_transformer.py  # CRS transformations
│   └── json_formatter.py   # Output formatting
└── output/                 # Results directory
    └── latest.json         # Latest analysis results
```

### Testing

The system includes a dummy inference mode for testing without actual model files.
