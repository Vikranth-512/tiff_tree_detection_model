import requests
import json
import sys

def run_analysis(parcel_id, orthomosaic_path, boundary_geojson_path, server_url="http://localhost:8000"):
    """
    Send analysis request to the tree detection API.
    
    Args:
        parcel_id: Unique identifier for the parcel
        orthomosaic_path: Path to the orthomosaic TIFF file
        boundary_geojson_path: Path to the boundary GeoJSON file
        server_url: Base URL of the API server
    """
    
    url = f"{server_url}/analyze/trees"
    
    data = {
        "parcel_id": parcel_id,
        "orthomosaic_path": orthomosaic_path,
        "boundary_geojson_path": boundary_geojson_path
    }
    
    print(f"Sending request to: {url}")
    print(f"Parcel ID: {parcel_id}")
    print(f"Orthomosaic: {orthomosaic_path}")
    print(f"Boundary: {boundary_geojson_path}")
    print("-" * 50)
    
    try:
        response = requests.post(url, json=data, timeout=300)  # 5 minute timeout
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Analysis successful!")
            print(f"Total trees detected: {result.get('tree_summary', {}).get('total_trees', 0)}")
            print(f"Average canopy area: {result.get('tree_summary', {}).get('avg_canopy_area_sq_m', 0)} sq m")
            print(f"Results saved to: output/latest.json")
            
            # Save response to latest.json file, overwriting any previous parcel's results
            with open(f"output/latest.json", "w") as f:
                json.dump(result, f, indent=2)
            print(f"Detailed results saved to: output/latest.json")
            
        else:
            print("❌ Analysis failed!")
            print(f"Error: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("❌ Connection error! Make sure the server is running:")
        print("   python main.py")
    except requests.exceptions.Timeout:
        print("❌ Request timed out! The analysis might be taking too long.")
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python run_analysis.py <parcel_id> <orthomosaic_path> <boundary_geojson_path>")
        print("\nExample:")
        print('python run_analysis.py "parcel_001" "C:/VIT Hackathon/Orthomosaic.tif" "C:/VIT Hackathon/Boundary.geojson"')
        sys.exit(1)
    
    parcel_id = sys.argv[1]
    orthomosaic_path = sys.argv[2]
    boundary_geojson_path = sys.argv[3]
    
    run_analysis(parcel_id, orthomosaic_path, boundary_geojson_path)
