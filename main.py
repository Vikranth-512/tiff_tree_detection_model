from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import json
import os
from pathlib import Path
import uuid
import logging

from src.geo_pipeline import GeoPipeline
from src.yolo_inference import YOLOInference
from src.coordinate_transformer import CoordinateTransformer
from src.json_formatter import JSONFormatter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Tree Detection API", version="1.0.0")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TreeAnalysisRequest(BaseModel):
    parcel_id: str
    orthomosaic_path: str
    boundary_geojson_path: str

class TreeAnalysisResponse(BaseModel):
    status: str
    parcel_id: str
    crs: dict
    tree_summary: dict
    trees: List[dict]
    confidence: dict

# Initialize components
geo_pipeline = GeoPipeline()
yolo_inference = YOLOInference()
coord_transformer = CoordinateTransformer()
json_formatter = JSONFormatter()

@app.post("/analyze/trees", response_model=TreeAnalysisResponse)
async def analyze_trees(request: TreeAnalysisRequest):
    """
    Analyze tree canopies within parcel boundaries using YOLOv8.
    """
    try:
        logger.info(f"Starting analysis for parcel: {request.parcel_id}")
        
        # Step 1: Load and process raster data
        logger.info("Loading raster data...")
        raster_data = geo_pipeline.load_raster(request.orthomosaic_path)
        
        # Step 2: Load and fix boundary geometry
        logger.info("Loading and fixing boundary geometry...")
        boundary_polygon = geo_pipeline.load_and_fix_boundary(request.boundary_geojson_path)
        
        # Step 3: Create boundary mask
        logger.info("Creating boundary mask...")
        boundary_mask = geo_pipeline.create_boundary_mask(raster_data, boundary_polygon)
        
        # Step 4: Extract tiles intersecting boundary
        logger.info("Extracting tiles...")
        tiles = geo_pipeline.extract_tiles(raster_data, boundary_mask)
        
        # Step 5: Run YOLOv8 inference
        logger.info("Running YOLO inference...")
        detections = yolo_inference.run_inference(tiles, raster_data['transform'], request.orthomosaic_path)
        
        # Step 6: Transform coordinates from UTM to WGS84
        logger.info("Transforming coordinates...")
        transformed_detections = coord_transformer.transform_detections(detections)
        
        # Step 7: Calculate canopy areas and filter by boundary
        logger.info("Calculating canopy areas...")
        processed_detections = geo_pipeline.post_process_detections(
            transformed_detections, boundary_polygon, raster_data['pixel_size']
        )
        
        # Step 8: Format JSON output
        logger.info("Formatting output...")
        output_data = json_formatter.format_output(
            request.parcel_id, processed_detections, raster_data['crs']
        )
        
        # Step 9: Atomic write to output/latest.json
        logger.info("Saving results...")
        json_formatter.atomic_write(output_data)
        
        return TreeAnalysisResponse(
            status="success",
            parcel_id=request.parcel_id,
            crs={
                "input": "EPSG:32643",
                "output": "EPSG:4326"
            },
            tree_summary=output_data["summary"],
            trees=output_data["trees"],
            confidence=output_data.get("confidence", {})
        )
        
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
