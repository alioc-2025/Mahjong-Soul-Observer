import cv2
import numpy as np
from ultralytics import YOLO
import json
import os
import mahjong_regions
import config

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
_DEFAULT_YOLO_MODEL = os.path.join(_PROJECT_ROOT, "model", "mahjong_v5_extended", "weights", "best.pt")

class MahjongDetector:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = _DEFAULT_YOLO_MODEL
        # Load saved region configurations from JSON
        mahjong_regions.load_overrides()
        
        print(f"Loading model from {model_path}...")
        self.model = YOLO(model_path)
        self.class_names = config.CLASS_NAMES

    def detect_image(self, image_path, output_json="game_state.json", debug_output_dir="debug_crops"):
        """
        Main entry point to detect full board state from a screenshot.
        """
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read image {image_path}")
            return None

        game_state = {}
        
        if debug_output_dir and not os.path.exists(debug_output_dir):
            os.makedirs(debug_output_dir)

        # Process each region defined in mahjong_regions.py
        for region_name, quad_pts in mahjong_regions.REGIONS.items():
            # 1. Perspective warp (quad → rectangle) with aspect ratio correction
            target_ar = mahjong_regions.REGION_ASPECT_RATIOS.get(region_name, 0.0)
            crop = mahjong_regions.warp_quad(img, quad_pts, target_ratio=target_ar if target_ar > 0 else None)
            
            if crop is None or crop.size == 0:
                print(f"Warning: Region {region_name} yielded empty crop. Check coordinates.")
                continue

            # 2. Rotate if needed
            rot_code = mahjong_regions.REGION_ROTATION.get(region_name)
            if rot_code is not None:
                crop = cv2.rotate(crop, rot_code)

            # 3. Detect
            results = self.model(crop, verbose=False) # Run inference
            
            # 4. Process Detections
            detections = []
            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                label = self.class_names[cls_id]
                conf = box.conf[0].item()
                
                # Get center coordinates
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                cx = (bx1 + bx2) / 2
                cy = (by1 + by2) / 2
                
                detections.append({
                    "card": label,
                    "conf": conf,
                    "cx": cx,
                    "cy": cy,
                    "box": [bx1, by1, bx2, by2]
                })

            # Check if this is the composite region that needs splitting
            if region_name == "p1_composite":
                hand_dets, furu_dets = self.split_p1_composite(detections)
                
                # Sort and store split results
                game_state["p1_hand"] = [d["card"] for d in hand_dets]
                game_state["p1_furu"] = [d["card"] for d in furu_dets]
                
                # We do NOT add "p1_composite" to game_state to keep output clean,
                # or we can keep it for debugging. Let's just use the split ones.
            else:
                # 5. Sort Detections
                sort_strategy = mahjong_regions.SORT_STRATEGY.get(region_name, "x")
                sorted_cards = self.sort_detections(detections, sort_strategy)
                
                # Store in state
                game_state[region_name] = [d["card"] for d in sorted_cards]

            # 6. Debug Output (Save the crop with boxes)
            if debug_output_dir:
                res_plotted = results[0].plot()
                if region_name == "p1_composite":
                    # Optionally draw the split line? For now just save the full plot
                    cv2.imwrite(f"{debug_output_dir}/{region_name}.jpg", res_plotted)
                    # Also save split pseudo-images? No need.
                else:
                    cv2.imwrite(f"{debug_output_dir}/{region_name}.jpg", res_plotted)

        # Save result
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(game_state, f, indent=4, ensure_ascii=False)
        
        print(f"Detection complete. Results saved to {output_json}")
        return game_state

    def split_p1_composite(self, detections):
        """
        Splits P1 composite detections into Hand (left) and Furu (right).
        Logic: Find the largest gap between adjacent tiles.
        Assumes detections are sorted by X.
        """
        if not detections:
            return [], []

        # Sort by x center
        detections.sort(key=lambda x: x["cx"])

        max_gap = 0
        split_idx = len(detections) # Default: all hand (if no gap found)
        
        # Threshold: Gap must be noticeably larger than normal tile spacing
        # Tiles are roughly uniform width. 
        # But we don't know the exact pixel width here easily without analyzing boxes.
        # Let's use box edges.
        
        for i in range(len(detections) - 1):
            # Gap = (Left edge of next) - (Right edge of current)
            # box format: [x1, y1, x2, y2]
            current_right = detections[i]["box"][2]
            next_left = detections[i+1]["box"][0]
            
            gap = next_left - current_right
            
            # Simple heuristic: The largest gap is the split.
            # Usually hand tiles are very close (<5px gap or even overlapping).
            # Furu tiles are also close within a set, but sets have gaps?
            # Hand <-> Furu has the largest gap usually.
            if gap > max_gap:
                max_gap = gap
                split_idx = i + 1
        
        # If the max gap is very small (e.g. < 10px), maybe there is NO furu.
        # But usually there's at least some spacing if furu exists.
        # If max_gap is small, we assume it's all hand.
        # Arbitrary threshold: 20px (in the warped 640/width image space)
        if max_gap < 20: 
             return detections, []
             
        # Split
        hand_part = detections[:split_idx]
        furu_part = detections[split_idx:]
        return hand_part, furu_part

    def sort_detections(self, detections, strategy):
        """
        Sorts list of detected objects based on strategy.
        Strategies:
         - 'x': Left to Right
         - 'y': Top to Bottom (not common for upright tiles unless vertical stack)
         - 'grid_*': Row by Row (Top->Bottom), then Col by Col (Left->Right)
        """
        if not detections:
            return []

        if strategy == "x":
            return sorted(detections, key=lambda x: x["cx"])
        
        elif strategy == "y":
            return sorted(detections, key=lambda x: x["cy"])

        elif "grid" in strategy:
            # Grid sorting: Group by rows (Y), then sort by X
            # We assume a row height threshold to group items
            
            # 1. Sort by Y first
            by_y = sorted(detections, key=lambda d: d["cy"])
            
            rows = []
            current_row = []
            if by_y:
                current_y = by_y[0]["cy"]
                ROW_THRESHOLD = 40 # px, adjustable based on tile size
                
                for det in by_y:
                    if abs(det["cy"] - current_y) < ROW_THRESHOLD:
                        current_row.append(det)
                    else:
                        # Finish old row
                        rows.append(sorted(current_row, key=lambda d: d["cx"]))
                        # Start new row
                        current_row = [det]
                        current_y = det["cy"]
                
                # Append last row
                if current_row:
                    rows.append(sorted(current_row, key=lambda d: d["cx"]))

            # Flatten rows
            flat_list = []
            for r in rows:
                flat_list.extend(r)
            return flat_list

        return detections

if __name__ == "__main__":
    # Example Usage
    import sys
    
    detector = MahjongDetector()
    
    # Check if image provided
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        detector.detect_image(img_path)
    else:
        print("Usage: python detect_board.py <path_to_screenshot>")
        # Fallback test if user didn't provide arg
        # detector.detect_image("raw_pic/test_game.jpg") 
