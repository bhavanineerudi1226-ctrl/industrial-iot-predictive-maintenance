import numpy as np
import pandas as pd
def make_readings(n=500,seed=7):
    rng=np.random.default_rng(seed); temp=rng.normal(65,8,n); vibration=rng.normal(2.2,.7,n)
    label=((temp>82)|(vibration>3.8)|((temp>76)&(vibration>3.0))).astype(int)
    return pd.DataFrame({"temperature_c":temp.round(2),"vibration_mm_s":vibration.round(3),"needs_inspection":label})
