# config.py

# Model Input Resolution
MODEL_INPUT_SIZE = 640

# Canvas defaults for Generation (Square to match model input)
CANVAS_WIDTH = 640
CANVAS_HEIGHT = 640

# Base Tile Ref (will be scaled dynamically)
TILE_REF_W = 78
TILE_REF_H = 114

# Layout Coordinates - Not used in pure generation mode anymore but kept for safety
HAND_START_X = 250
HAND_START_Y = 200

# Class list order for YOLO
# 0-8: wan1-9
# 9-17: tong1-9
# 18-26: tiao1-9
# 27-33: dong, nan, xi, bei, zhong, fa, bai
# 34: empty/back
CLASS_NAMES = [
    "wan_1", "wan_2", "wan_3", "wan_4", "wan_5", "wan_6", "wan_7", "wan_8", "wan_9",
    "tong_1", "tong_2", "tong_3", "tong_4", "tong_5", "tong_6", "tong_7", "tong_8", "tong_9",
    "tiao_1", "tiao_2", "tiao_3", "tiao_4", "tiao_5", "tiao_6", "tiao_7", "tiao_8", "tiao_9",
    "zi_dong", "zi_nan", "zi_xi", "zi_bei", "zi_zhong", "zi_fa", "zi_bai",
    "empty_card" 
]
