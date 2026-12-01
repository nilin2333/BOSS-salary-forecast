"""B：在任何 pyplot 导入前固定无界面后端，供 CI 与无显示器的服务器出图。"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
