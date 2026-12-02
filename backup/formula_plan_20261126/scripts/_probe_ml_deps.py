#!/usr/bin/env python3
import subprocess
import sys

subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "-y", "pyarrow"])
import sklearn

print("sklearn", sklearn.__version__)
try:
    import shap

    print("shap", shap.__version__)
except Exception as e:  # noqa: BLE001
    print("shap_fail", e)
try:
    import statsmodels

    print("statsmodels", statsmodels.__version__)
except Exception as e:  # noqa: BLE001
    print("statsmodels_fail", e)
