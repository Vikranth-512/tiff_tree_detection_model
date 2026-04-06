from pyproj import Transformer, CRS
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

class CoordinateTransformer:
    """
    Handles coordinate transformations between UTM and WGS84.
    """
    
    def __init__(self):
        """
        Initialize coordinate transformers.
        """
        try:
            # UTM Zone 43N to WGS84 transformer
            self.utm_to_wgs84 = Transformer.from_crs(
                "EPSG:32643",  # UTM Zone 43N
                "EPSG:4326",   # WGS84 (lat/lng)
                always_xy=True
            )
            
            # WGS84 to UTM Zone 43N transformer (for reference)
            self.wgs84_to_utm = Transformer.from_crs(
                "EPSG:4326",   # WGS84 (lat/lng)
                "EPSG:32643",  # UTM Zone 43N
                always_xy=True
            )
            
            logger.info("Coordinate transformers initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize coordinate transformers: {str(e)}")
            raise
    
    def transform_point(self, easting: float, northing: float) -> Dict[str, float]:
        """
        Transform a single point from UTM to WGS84.
        
        Args:
            easting: UTM easting coordinate
            northing: UTM northing coordinate
            
        Returns:
            Dictionary with lat/lng coordinates
        """
        try:
            lng, lat = self.utm_to_wgs84.transform(easting, northing)
            
            return {
                'lat': lat,
                'lng': lng
            }
            
        except Exception as e:
            logger.error(f"Failed to transform point ({easting}, {northing}): {str(e)}")
            raise
    
    def transform_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Transform all detection coordinates from UTM to WGS84.
        
        Args:
            detections: List of detection dictionaries with UTM coordinates
            
        Returns:
            List of detections with added WGS84 coordinates
        """
        try:
            transformed_detections = []
            
            for detection in detections:
                # Get UTM coordinates
                easting = detection['utm_location']['easting']
                northing = detection['utm_location']['northing']
                
                # Transform to WGS84
                wgs84_coords = self.transform_point(easting, northing)
                
                # Add WGS84 coordinates to detection
                detection['location'] = wgs84_coords
                
                transformed_detections.append(detection)
            
            logger.info(f"Transformed {len(transformed_detections)} detections to WGS84")
            
            return transformed_detections
            
        except Exception as e:
            logger.error(f"Failed to transform detections: {str(e)}")
            raise
    
    def validate_coordinate_range(self, lat: float, lng: float) -> bool:
        """
        Validate that coordinates are within reasonable ranges.
        
        Args:
            lat: Latitude
            lng: Longitude
            
        Returns:
            True if coordinates are valid
        """
        try:
            # Basic validation
            if not (-90 <= lat <= 90):
                logger.warning(f"Invalid latitude: {lat}")
                return False
                
            if not (-180 <= lng <= 180):
                logger.warning(f"Invalid longitude: {lng}")
                return False
                
            # Additional check for expected region (approximately Pakistan area)
            if not (24 <= lat <= 37):  # Approximate latitude range for Pakistan
                logger.warning(f"Latitude outside expected range: {lat}")
                
            if not (60 <= lng <= 78):  # Approximate longitude range for Pakistan
                logger.warning(f"Longitude outside expected range: {lng}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error validating coordinates: {str(e)}")
            return False
