# 规格卡索引

先写卡再写码；每张卡的验收表就是对应测试的依据。入口命令见下；具体验收点在各自卡片里。

| 规格卡 | 对应阶段 | 验收命令 |
|---|---|---|
| [prepare.md](prepare.md) | 数据准备与数据集契约 | `uv run boss prepare` |
| [train.md](train.md) | 训练、基线与评估 | `uv run boss train` |
| [explain.md](explain.md) | SHAP 全局与单条解释 | `uv run boss explain --index 0` |
| [bundle.md](bundle.md) | 模型包读写与核对 | `uv run pytest tests/unit/test_bundle_roundtrip.py -q` |
| [predict.md](predict.md) | 推理入口与输入校验 | `uv run boss predict --input samples.csv` |
| [serve.md](serve.md) | 推理服务 | `uv run pytest tests/acceptance/test_service.py -q` |
| [registry.md](registry.md) | 注册、门禁与回退 | `uv run pytest tests/acceptance/test_registry_gate.py -q` |
| [web.md](web.md) | 单条预测页面 | `uv run pytest tests/acceptance/test_web.py -q` |
