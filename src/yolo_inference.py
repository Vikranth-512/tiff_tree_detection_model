import rasterio
import numpy as np
import cv2
from ultralytics import YOLO
from typing import Dict, List, Any, Tuple
import logging
import os

logger = logging.getLogger(__name__)

class TreeDetectionCV:
    """
    Computer vision-based tree detection.
    """
    
    def detect_trees(self, image):
        """Detect trees using color and shape analysis."""
        try:
            # Convert to HSV for better color segmentation
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            # Define range for green colors (trees)
            lower_green = np.array([35, 40, 40])
            upper_green = np.array([85, 255, 255])
            
            # Create mask for green areas
            mask = cv2.inRange(hsv, lower_green, upper_green)
            
            # Apply morphological operations to clean up
            kernel = np.ones((5,5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            detections = []
            for contour in contours:
                area = cv2.contourArea(contour)
                
                # Filter by size (tree canopies)
                if 500 < area < 50000:  # Reasonable tree size range
                    # Get bounding box
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Calculate confidence based on area and shape
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                        confidence = min(0.9, (area / 10000) * circularity)
                    else:
                        confidence = 0.5
                    
                    if confidence > 0.5:  # Minimum confidence
                        detections.append({
                            'bbox_pixels': {
                                'x1': float(x),
                                'y1': float(y),
                                'x2': float(x + w),
                                'y2': float(y + h),
                                'width': float(w),
                                'height': float(h)
                            },
                            'confidence': float(confidence),
                            'class_id': 0,  # Tree class
                            'method': 'cv'
                        })
            
            return detections
            
        except Exception as e:
            logger.error(f"CV tree detection failed: {str(e)}")
            return []

class YOLOInference:
    """
    Handles tree detection using multiple methods.
    """
    
    def __init__(self, model_path: str = "yolov8n.pt"):
        try:
            # Try to load YOLO model
            try:
                self.yolo_model = YOLO(model_path)
                logger.info(f"Loaded YOLO model: {model_path}")
            except FileNotFoundError:
                logger.warning(f"Model {model_path} not found, falling back to yolov8n.pt")
                self.yolo_model = YOLO("yolov8n.pt")
                model_path = "yolov8n.pt"
                logger.info(f"Loaded fallback YOLO model: {model_path}")
            
            # Initialize custom tree detector
            self.tree_detector = TreeDetectionCV()
            
            # Confidence thresholds
            self.yolo_confidence = 0.25  # Standard for YOLO
            self.cv_confidence = 0.5     # Higher confidence for CV contours
            
        except Exception as e:
            logger.error(f"Failed to initialize inference: {str(e)}")
            raise
    
    def load_tile_data(self, raster_path: str, window: Dict[str, int]) -> np.ndarray:
        """
        Load RGB data for a specific tile window.
        """
        try:
            with rasterio.open(raster_path) as src:
                # Create window object
                tile_window = rasterio.windows.Window(
                    window['col_off'], window['row_off'],
                    window['width'], window['height']
                )
                
                # Debug: Log tile info
                logger.info(f"Loading tile at offset ({window['col_off']}, {window['row_off']}), size {window['width']}x{window['height']}")
                
                # Read RGB bands (assuming bands 1,2,3 are R,G,B)
                r = src.read(1, window=tile_window)
                g = src.read(2, window=tile_window)
                b = src.read(3, window=tile_window)
                
                # Debug: Log band statistics
                logger.info(f"Band stats - R: [{r.min():.1f}, {r.max():.1f}], G: [{g.min():.1f}, {g.max():.1f}], B: [{b.min():.1f}, {b.max():.1f}]")
                
                # Stack into RGB image
                rgb_image = np.dstack((r, g, b))
                
                # Normalize to 0-255 range if needed
                if rgb_image.dtype != np.uint8:
                    rgb_image = ((rgb_image - rgb_image.min()) / 
                               (rgb_image.max() - rgb_image.min()) * 255).astype(np.uint8)
                
                logger.info(f"Final image shape: {rgb_image.shape}, dtype: {rgb_image.dtype}")
                
                return rgb_image
                
        except Exception as e:
            logger.error(f"Failed to load tile data: {str(e)}")
            raise
    
    def pixel_to_coordinates(self, pixel_x: int, pixel_y: int, 
                           transform) -> Tuple[float, float]:
        """
        Convert pixel coordinates to UTM coordinates.
        """
        # Handle both Affine and other transform objects
        try:
            easting, northing = transform * (pixel_x, pixel_y)
        except:
            # If transform fails, return pixel coordinates (will be handled elsewhere)
            easting, northing = pixel_x, pixel_y
        return easting, northing
    
    def run_inference(self, tiles: List[Dict[str, Any]], 
                     global_transform, raster_path: str = None) -> List[Dict[str, Any]]:
        """Run tree detection using multiple methods."""
        try:
            all_detections = []
            
            if raster_path is None:
                logger.warning("No raster path provided, using dummy inference")
                return self._dummy_inference(tiles, global_transform)
            
            for i, tile in enumerate(tiles):
                logger.info(f"Processing tile {i+1}/{len(tiles)}")
                
                # Load tile RGB data
                tile_image = self.load_tile_data(raster_path, tile['window'])
                
                # Method 1: Try YOLO (for general objects)
                yolo_detections = []
                try:
                    results = self.yolo_model(tile_image, conf=self.yolo_confidence, verbose=False)
                    if results and len(results) > 0 and results[0].boxes is not None:
                        for box in results[0].boxes:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            confidence = float(box.conf[0].cpu().numpy())
                            
                            yolo_detections.append({
                                'bbox_pixels': {
                                    'x1': float(x1), 'y1': float(y1),
                                    'x2': float(x2), 'y2': float(y2),
                                    'width': float(x2 - x1), 'height': float(y2 - y1)
                                },
                                'confidence': confidence,
                                'class_id': int(box.cls[0].cpu().numpy()),
                                'method': 'yolo'
                            })
                except Exception as e:
                    logger.warning(f"YOLO inference failed for tile {i+1}: {str(e)}")
                
                # Method 2: Computer vision tree detection
                cv_detections = self.tree_detector.detect_trees(tile_image)
                
                # Combine detections
                tile_detections = yolo_detections + cv_detections
                logger.info(f"Tile {i+1}: {len(tile_detections)} total detections "
                          f"(YOLO: {len(yolo_detections)}, CV: {len(cv_detections)})")
                
                # Convert to global coordinates
                for detection in tile_detections:
                    bbox = detection['bbox_pixels']
                    center_x = (bbox['x1'] + bbox['x2']) / 2
                    center_y = (bbox['y1'] + bbox['y2']) / 2
                    
                    global_pixel_x = tile['window']['col_off'] + center_x
                    global_pixel_y = tile['window']['row_off'] + center_y
                    
                    # Use global transform for coordinate conversion
                    easting, northing = self.pixel_to_coordinates(
                        global_pixel_x, global_pixel_y, global_transform
                    )
                    
                    detection.update({
                        'global_pixel_coords': {
                            'x': float(global_pixel_x),
                            'y': float(global_pixel_y)
                        },
                        'utm_location': {
                            'easting': float(easting),
                            'northing': float(northing)
                        },
                        'tile_index': i
                    })
                    
                    all_detections.append(detection)
            
            logger.info(f"Total detections: {len(all_detections)}")
            return all_detections
            
        except Exception as e:
            logger.error(f"Failed to run inference: {str(e)}")
            raise
    
    def _dummy_inference(self, tiles: List[Dict[str, Any]], 
                        global_transform) -> List[Dict[str, Any]]:
        """Dummy inference for testing."""
        logger.warning("Using dummy inference")
        
        dummy_detections = []
        for i, tile in enumerate(tiles):
            num_detections = np.random.randint(2, 5)
            
            for j in range(num_detections):
                x = np.random.uniform(50, tile['window']['width'] - 50)
                y = np.random.uniform(50, tile['window']['height'] - 50)
                width = np.random.uniform(30, 100)
                height = np.random.uniform(30, 100)
                
                global_pixel_x = tile['window']['col_off'] + x
                global_pixel_y = tile['window']['row_off'] + y
                
                easting, northing = self.pixel_to_coordinates(
                    global_pixel_x, global_pixel_y, global_transform
                )
                
                detection = {
                    'bbox_pixels': {
                        'x1': float(x - width/2), 'y1': float(y - height/2),
                        'x2': float(x + width/2), 'y2': float(y + height/2),
                        'width': float(width), 'height': float(height)
                    },
                    'global_pixel_coords': {
                        'x': float(global_pixel_x), 'y': float(global_pixel_y)
                    },
                    'utm_location': {
                        'easting': float(easting), 'northing': float(northing)
                    },
                    'confidence': np.random.uniform(0.6, 0.95),
                    'class_id': 0,
                    'method': 'dummy',
                    'tile_index': i
                }
                
                dummy_detections.append(detection)
        
        return dummy_detections
