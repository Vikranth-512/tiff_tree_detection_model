import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Any
import logging
import uuid

logger = logging.getLogger(__name__)

class JSONFormatter:
    """
    Handles JSON output formatting and atomic file writing.
    """
    
    def __init__(self, output_dir: str = "output"):
        """
        Initialize JSON formatter.
        
        Args:
            output_dir: Directory for output files
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.output_file = self.output_dir / "latest.json"
        
        logger.info(f"JSON formatter initialized with output directory: {self.output_dir}")
    
    def format_tree_object(self, detection: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format a single tree detection object.
        
        Args:
            detection: Detection dictionary
            
        Returns:
            Formatted tree object
        """
        return {
            "tree_id": detection.get('tree_id', str(uuid.uuid4())),
            "location": {
                "lat": round(detection['location']['lat'], 6),
                "lng": round(detection['location']['lng'], 6)
            },
            "utm_location": {
                "easting": round(detection['utm_location']['easting'], 2),
                "northing": round(detection['utm_location']['northing'], 2)
            },
            "canopy_area_sq_m": round(detection['canopy_area_sq_m'], 2),
            "confidence": round(detection['confidence'], 3)
        }
    
    def calculate_summary_stats(self, trees: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate summary statistics for tree detections.
        
        Args:
            trees: List of formatted tree objects
            
        Returns:
            Summary statistics dictionary
        """
        if not trees:
            return {
                "total_trees": 0,
                "density_per_acre": 0.0,
                "avg_canopy_area_sq_m": 0.0,
                "min_canopy_area_sq_m": 0.0,
                "max_canopy_area_sq_m": 0.0,
                "total_canopy_area_sq_m": 0.0
            }
        
        total_trees = len(trees)
        canopy_areas = [tree['canopy_area_sq_m'] for tree in trees]
        total_canopy_area = sum(canopy_areas)
        
        # Convert total area to acres (1 acre = 4046.86 sq meters)
        # This is approximate - we'd need the actual parcel area for accurate density
        # For now, assuming 1 hectare = 2.471 acres as a rough estimate
        estimated_area_acres = 4046.86 / 4046.86 * 2.471  # This should be replaced with actual parcel area
        
        summary = {
            "total_trees": total_trees,
            "density_per_acre": round(total_trees / estimated_area_acres, 2) if estimated_area_acres > 0 else 0.0,
            "avg_canopy_area_sq_m": round(total_canopy_area / total_trees, 2),
            "min_canopy_area_sq_m": round(min(canopy_areas), 2),
            "max_canopy_area_sq_m": round(max(canopy_areas), 2),
            "total_canopy_area_sq_m": round(total_canopy_area, 2)
        }
        
        return summary
    
    def calculate_confidence_stats(self, trees: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate confidence statistics.
        
        Args:
            trees: List of formatted tree objects
            
        Returns:
            Confidence statistics dictionary
        """
        if not trees:
            return {
                "avg_confidence": 0.0,
                "min_confidence": 0.0,
                "max_confidence": 0.0
            }
        
        confidences = [tree['confidence'] for tree in trees]
        
        return {
            "avg_confidence": round(sum(confidences) / len(confidences), 3),
            "min_confidence": round(min(confidences), 3),
            "max_confidence": round(max(confidences), 3)
        }
    
    def format_output(self, parcel_id: str, detections: List[Dict[str, Any]], 
                     crs_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format the complete output JSON.
        
        Args:
            parcel_id: Parcel identifier
            detections: List of processed detections
            crs_info: CRS information
            
        Returns:
            Formatted output dictionary
        """
        try:
            # Format tree objects
            trees = [self.format_tree_object(detection) for detection in detections]
            
            # Calculate summary statistics
            summary = self.calculate_summary_stats(trees)
            confidence = self.calculate_confidence_stats(trees)
            
            # Add CRS info to summary
            summary['crs'] = {
                "input": str(crs_info),
                "output": "EPSG:4326"
            }
            
            output = {
                "parcel_id": parcel_id,
                "timestamp": self._get_timestamp(),
                "summary": summary,
                "trees": trees,
                "confidence": confidence
            }
            
            logger.info(f"Formatted output for {len(trees)} trees")
            return output
            
        except Exception as e:
            logger.error(f"Failed to format output: {str(e)}")
            raise
    
    def atomic_write(self, output_data: Dict[str, Any]) -> None:
        """
        Atomically write output data to latest.json.
        
        Args:
            output_data: Dictionary to write as JSON
        """
        try:
            # Create temporary file
            with tempfile.NamedTemporaryFile(
                mode='w', 
                suffix='.json', 
                dir=self.output_dir,
                delete=False
            ) as temp_file:
                temp_path = temp_file.name
                json.dump(output_data, temp_file, indent=2)
            
            # Atomic rename
            temp_file_path = Path(temp_path)
            temp_file_path.replace(self.output_file)
            
            logger.info(f"Successfully wrote output to {self.output_file}")
            
        except Exception as e:
            logger.error(f"Failed to write output file: {str(e)}")
            # Clean up temp file if it exists
            try:
                if 'temp_path' in locals() and os.path.exists(temp_path):
                    os.unlink(temp_path)
            except:
                pass
            raise
    
    def _get_timestamp(self) -> str:
        """
        Get current timestamp in ISO format.
        
        Returns:
            ISO formatted timestamp string
        """
        from datetime import datetime
        return datetime.utcnow().isoformat() + 'Z'
    
    def read_latest(self) -> Dict[str, Any]:
        """
        Read the latest output file.
        
        Returns:
            Dictionary containing latest output data
        """
        try:
            if not self.output_file.exists():
                return {}
            
            with open(self.output_file, 'r') as f:
                return json.load(f)
                
        except Exception as e:
            logger.error(f"Failed to read latest output: {str(e)}")
            return {}
