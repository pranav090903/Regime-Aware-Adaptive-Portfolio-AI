import streamlit as st
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

st.set_page_config(
    page_title="Adaptive Portfolio AI",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
# 🚀 Adaptive Portfolio AI
### Autonomous Adaptive Portfolio & Risk Management Engine

---

**Quant + Deep Learning + Reinforcement Learning + Generative AI**

Navigate to the **Dashboard** to run the full engine.

| Phase | Component | Status |
|-------|-----------|--------|
| Phase 1 | Quantitative Foundation | ✅ Complete |
| Phase 2 | Deep Learning (TFT) | ✅ Complete |
| Phase 3 | Reinforcement Learning | ✅ Complete |
| Phase 4 | Generative AI Explainability | ✅ Complete |
| Phase 5 | Dashboard & API | ✅ Complete |

---

#### Quick Start:
```bash
# Run Dashboard
streamlit run app/dashboard.py

# Run API Server
python app/api.py

# Run Full Pipeline
python main.py
```
""")
