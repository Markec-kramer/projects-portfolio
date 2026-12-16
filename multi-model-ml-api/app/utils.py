import base64
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO

def dict_to_df(features: dict) -> pd.DataFrame:
    return pd.DataFrame([features])


def decode_slika(base64_string: str):
    if base64_string.startswith("data:"):
        base64_string = base64_string.split(",", 1)[1]

    img_data = base64.b64decode(base64_string)
    slika = Image.open(BytesIO(img_data))

    # Če ima alpha kanal (RGBA), ga splošči na belo ozadje
    if slika.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", slika.size, (255, 255, 255, 255))
        slika = Image.alpha_composite(bg, slika.convert("RGBA")).convert("RGB")
    else:
        slika = slika.convert("RGB")

    #  v grayscale
    slika = slika.convert("L")
    slika = slika.resize((100, 100))

    arr = np.array(slika, dtype=np.float32) / 255.0
    return arr.reshape(1, 100, 100, 1)

def make_time_series(values):
    if len(values) != 186:
        raise ValueError(f"Input mora vsebovati točno 186 vrednosti, dobil: {len(values)}")
    arr = np.array(values, dtype=np.float32).reshape(1, 1, 186)  # <-- KLJUČNO
    return arr