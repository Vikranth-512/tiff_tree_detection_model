import rasterio
import numpy as np
from shapely.geometry import LineString, Polygon, Point, box
from shapely.ops import polygonize, unary_union
import geopandas as gpd
from rasterio.transform import Affine
from rasterio.features import rasterize
from typing import Dict, List, Tuple, Any
import logging
import uuid

logger = logging.getLogger(__name__)

class GeoPipeline:
    """
    Handles geospatial processing for tree detection pipeline.
    """
    
    def __init__(self):
        self.tile_size = 512
        self.overlap = 0.1  # 10% overlap
        
    def load_raster(self, raster_path: str) -> Dict[str, Any]:
        """
        Load raster data with metadata, using windowed reads.
        """
        try:
            with rasterio.open(raster_path) as src:
                # Read metadata
                raster_data = {
                    'crs': src.crs,
                    'transform': src.transform,
                    'width': src.width,
                    'height': src.height,
                    'bounds': src.bounds,
                    'count': src.count,
                    'dtype': src.dtypes[0],
                    'nodata': src.nodata
                }
                
                # Calculate pixel size
                pixel_size_x, pixel_size_y = src.res
                raster_data['pixel_size'] = abs(pixel_size_x)  # Use absolute value
                
                logger.info(f"Raster loaded: {raster_data['width']}x{raster_data['height']}, "
                          f"CRS: {raster_data['crs']}, Pixel size: {raster_data['pixel_size']:.6f}m")
                
                return raster_data
                
        except Exception as e:
            logger.error(f"Failed to load raster: {str(e)}")
            raise
    
    def load_and_fix_boundary(self, geojson_path: str) -> Polygon:
        """
        Load GeoJSON boundary and convert LineStringZ to Polygon.
        """
        try:
            gdf = gpd.read_file(geojson_path)
            
            if len(gdf) == 0:
                raise ValueError("No features found in boundary GeoJSON")
            
            # Get the first feature's geometry
            geom = gdf.geometry.iloc[0]
            
            logger.info(f"Original geometry type: {geom.geom_type}")
            
            # Convert LineStringZ to Polygon
            if geom.geom_type == 'LineString':
                # Check if it's a closed loop
                coords = list(geom.coords)
                if coords[0] == coords[-1]:
                    # It's a closed loop, convert to polygon directly
                    polygon = Polygon(coords)
                else:
                    # Not closed, use buffer to create polygon
                    polygon = geom.buffer(0.5)  # 0.5 meter buffer
                    
            elif geom.geom_type == 'LineStringZ':
                # Drop Z dimension and convert
                coords_2d = [(x, y) for x, y, z in geom.coords]
                if coords_2d[0] == coords_2d[-1]:
                    polygon = Polygon(coords_2d)
                else:
                    line_2d = LineString(coords_2d)
                    polygon = line_2d.buffer(0.5)
                    
            elif geom.geom_type == 'Polygon':
                polygon = geom
                
            else:
                raise ValueError(f"Unsupported geometry type: {geom.geom_type}")
            
            # Validate the resulting polygon
            if not polygon.is_valid:
                logger.warning("Invalid polygon detected, attempting to fix...")
                polygon = polygon.buffer(0)  # Fix self-intersections
                
            if not polygon.is_valid:
                raise ValueError("Could not create valid polygon from boundary")
            
            logger.info(f"Successfully created polygon: {polygon.geom_type}, "
                       f"Area: {polygon.area:.2f} sq meters")
            
            return polygon
            
        except Exception as e:
            logger.error(f"Failed to load/fix boundary: {str(e)}")
            raise
    
    def create_boundary_mask(self, raster_data: Dict[str, Any], boundary_polygon: Polygon) -> np.ndarray:
        """
        Create binary mask for boundary polygon.
        """
        try:
            # Create mask with same dimensions as raster
            mask_shape = (raster_data['height'], raster_data['width'])
            mask = np.zeros(mask_shape, dtype=np.uint8)
            
            # Debug: Check coordinate systems
            logger.info(f"Raster bounds: {raster_data['bounds']}")
            logger.info(f"Raster CRS: {raster_data['crs']}")
            logger.info(f"Boundary bounds: {boundary_polygon.bounds}")
            
            # Check if boundary is in the same coordinate system
            raster_bounds = raster_data['bounds']
            boundary_bounds = boundary_polygon.bounds
            
            # Check coordinate overlap
            x_overlap = not (boundary_bounds[2] < raster_bounds[0] or boundary_bounds[0] > raster_bounds[2])
            y_overlap = not (boundary_bounds[3] < raster_bounds[1] or boundary_bounds[1] > raster_bounds[3])
            
            logger.info(f"Coordinate overlap: X={x_overlap}, Y={y_overlap}")
            
            if not x_overlap or not y_overlap:
                logger.warning("Boundary coordinates do not overlap with raster bounds!")
                # Create a mask covering entire raster as fallback
                logger.info("Creating full raster mask as fallback")
                mask[:, :] = 1
                return mask
            
            # Rasterize polygon
            shapes = [(boundary_polygon, 1)]
            mask = rasterize(
                shapes,
                out_shape=mask_shape,
                transform=raster_data['transform'],
                fill=0,
                dtype=np.uint8
            )
            
            logger.info(f"Created boundary mask: {mask.shape}, "
                       f"Boundary pixels: {np.sum(mask)}")
            
            # If mask is empty, use full raster as fallback
            if np.sum(mask) == 0:
                logger.warning("Empty mask detected, using full raster")
                mask[:, :] = 1
            
            return mask
            
        except Exception as e:
            logger.error(f"Failed to create boundary mask: {str(e)}")
            raise
    
    def extract_tiles(self, raster_data: Dict[str, Any], boundary_mask: np.ndarray) -> List[Dict[str, Any]]:
        """
        Extract tiles that intersect with boundary mask.
        """
        try:
            tiles = []
            
            # Calculate effective tile size with overlap
            effective_size = int(self.tile_size * (1 - self.overlap))
            
            height, width = boundary_mask.shape
            
            for y in range(0, height, effective_size):
                for x in range(0, width, effective_size):
                    # Define tile window
                    window_height = min(self.tile_size, height - y)
                    window_width = min(self.tile_size, width - x)
                    
                    # Check if tile intersects boundary
                    tile_mask = boundary_mask[y:y+window_height, x:x+window_width]
                    
                    if np.sum(tile_mask) > 0:  # Tile has boundary pixels
                        tiles.append({
                            'window': {
                                'row_off': y,
                                'col_off': x,
                                'height': window_height,
                                'width': window_width
                            }
                        })
            
            logger.info(f"Extracted {len(tiles)} tiles intersecting boundary")
            return tiles
            
        except Exception as e:
            logger.error(f"Failed to extract tiles: {str(e)}")
            raise
    
    def post_process_detections(self, detections: List[Dict[str, Any]], 
                              boundary_polygon: Polygon, pixel_size: float) -> List[Dict[str, Any]]:
        """
        Post-process detections: filter by boundary, calculate areas, apply NMS.
        """
        try:
            processed_detections = []
            
            logger.info(f"Post-processing {len(detections)} detections")
            
            # 1. Filter by boundary and calculate area
            valid_detections = []
            for detection in detections:
                # Check if detection is within boundary (using center point)
                center_point = Point(detection['utm_location']['easting'], 
                                   detection['utm_location']['northing'])
                
                # Check if it actually falls inside the requested boundary
                within_boundary = boundary_polygon.contains(center_point)
                
                if within_boundary:
                    # Calculate canopy area
                    bbox_pixels = detection['bbox_pixels']
                    pixel_area = bbox_pixels['width'] * bbox_pixels['height']
                    canopy_area_sq_m = pixel_area * (pixel_size ** 2)
                    
                    # Filter out tiny artefacts/bushes
                    if canopy_area_sq_m < 2.0:
                        continue
                        
                    detection['canopy_area_sq_m'] = canopy_area_sq_m
                    valid_detections.append(detection)
                else:
                    logger.debug(f"Detection outside boundary: {center_point}")
                    
            # 2. Simple distance-based NMS (reduce overlap duplicates)
            # Sort valid detections descending by confidence
            valid_detections.sort(key=lambda x: x.get('confidence', 0.5), reverse=True)
            
            nms_radius = 2.5  # Ignore trees closer than 2.5 meters to higher confidence trees
            for det in valid_detections:
                x = det['utm_location']['easting']
                y = det['utm_location']['northing']
                
                is_duplicate = False
                for existing in processed_detections:
                    ex = existing['utm_location']['easting']
                    ey = existing['utm_location']['northing']
                    dist = ((x - ex)**2 + (y - ey)**2)**0.5
                    if dist < nms_radius:
                        is_duplicate = True
                        break
                        
                if not is_duplicate:
                    det['tree_id'] = str(uuid.uuid4())
                    processed_detections.append(det)
            
            logger.info(f"Processed {len(processed_detections)} valid tree detections "
                       f"out of {len(detections)} total")
            
            return processed_detections
            
        except Exception as e:
            logger.error(f"Failed to post-process detections: {str(e)}")
            raise
