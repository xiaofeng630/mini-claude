# RepoPilot 开发约定

## 三级测试策略

按改动风险选择最小且足够的验证范围，逐级扩大；不要每次修改后默认执行
`pytest tests/`、无目标的 `pytest` 或完整回归。用户明确限定测试范围时优先遵守。

1. **日常代码修改**：先运行直接相关的单元测试，优先指定文件或 `文件::测试名`。
   纯文档、注释或开发规范修改通常只需检查差异、链接和命令，不默认运行业务测试。
2. **完成独立功能或 Bug 修复**：运行相关模块及实际受影响的上下游测试。
   根据调用链选择范围，不把“相关测试”自动扩大为整个 `tests/`。
3. **阶段性验收、准备发布或用户明确要求**：运行完整测试套件。
   公共基础设施改动（如模型协议、工具分派、会话日志、上下文管理、公共 fixture
   或测试收集机制）仅在确实需要跨模块验证时例外运行全量，并先说明必要性。
   修改公共文件本身不等于必须全量；用户禁止全量时不得执行。

测试通过后，如果没有新改动、失败或尚未解决的风险，不重复执行相同测试或继续扩大范围。
失败时先定位原因和影响面，不用反复全量运行代替诊断。不要删除、跳过、削弱测试断言，
也不要增加全局排除规则来缩短运行时间。

## 执行方式

使用已安装项目依赖和 pytest 的 Python 环境；不要因为当前 shell 的 Python 缺少
pytest 就立即安装依赖，先检查已有项目环境。从仓库根目录运行，设置
`PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true`，避免 LiteLLM 导入时获取远程价格表。

本仓库混有 pytest/unittest 测试与导入时执行的脚本。部分脚本把 `sys.argv[1]`
当作项目目录，因此选择 pytest 目标时使用下面的包装方式；只替换 `pytest.main`
中的目标列表，不把测试参数传给旧脚本：

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python - <<'PY'
import sys
import pytest
sys.argv = ['pytest']
raise SystemExit(pytest.main([
    '-q', 'tests/test_memory_decision_recovery.py', '--durations=5',
]))
PY
```

对于没有 `test_` 函数、在文件顶层执行断言的旧脚本，优先单独执行：

```bash
PYTHONPATH=src LITELLM_LOCAL_MODEL_COST_MAP=true python tests/test_model_retry.py
```

这些脚本的断言会在 pytest 收集时执行；`--collect-only` 和 `-k` 不能保证避免其
导入副作用。先选文件，再按测试名筛选。不要将“未收集到测试”当作 pytest 通过。
Sandbox 集成测试需要 macOS `sandbox-exec`；环境阻塞应如实报告，不更改测试绕过。
真实模型评估脚本（如 `tests/eval_skill_selection.py`）仅在任务需要时显式运行。

## 关联测试选择

以下是选择起点，按实际改动增减，不是每次都执行的固定清单：

| 改动范围 | 直接测试 | 功能完成时检查的关联边界 |
| --- | --- | --- |
| 调查报告、证据校验、恢复 | `test_memory_investigator.py`、`test_memory_decision_recovery.py` 中对应测试 | `test_memory_report_conversion.py`、`test_memory_agent_pipeline.py`、`test_memory_investigation_cli.py` |
| 轨迹边界、索引、检索、来源 | `test_trajectory_indexer.py`、`test_trajectory_tools.py` | `test_memory_investigator.py`、`test_memory_report_conversion.py` |
| 共享记忆契约、配置与预算 | `test_memory_extractor.py`、`test_memory_token_budgets.py` 中对应测试 | `test_memory_pipeline.py`、`test_memory_agent_pipeline.py`、`test_raw_memory_store.py` |
| 记忆整合、存储、索引、加载 | 对应的 `test_memory_consolidator.py`、`test_long_term_memory_store.py`、`test_memory_index.py` 或 `test_memory_loading.py` | `test_memory_pipeline.py`、`test_memory_agent_pipeline.py` 及受影响的相邻层 |
| Agent、模型、工具、上下文、日志、MCP、CLI | 对应模块的测试文件 | 沿调用链选择调用方、恢复和持久化测试；必要时再全量 |

所有测试文件位于 `tests/`。详细结构、耗时线索和全量命令见
[测试流程说明](docs/testing-workflow.md)。

## 任务完成时的报告

简要报告：本次实际运行的测试文件/测试名、通过或失败结果，以及没有运行的关联测试
或完整套件和原因。区分 pytest 用例数、独立脚本成功及静态检查；不要声称未执行的
测试已经通过。记录明显慢测试的文件、实测耗时或静态等待上限及原因，未经任务要求
不进行大规模测试重构。
