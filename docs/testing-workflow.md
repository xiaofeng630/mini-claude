# 开发测试流程与检查记录

## 按风险选择测试

仓库根目录 [AGENTS.md](../AGENTS.md) 定义三级策略：日常只测直接修改范围；
功能或修复完成后验证模块和上下游；阶段验收、发布或明确要求时才全量。
公共基础设施确需跨模块全量验证时先说明原因。测试失败或环境不可用应明确报告，
不通过删除、跳过或弱化现有测试来提速。

命令参见 [README 的 Tests 部分](../README.md#tests)。为避免旧测试脚本误读
pytest 参数，先把 `sys.argv` 重置为 `['pytest']`，再将目标与选项传给 `pytest.main()`。
使用项目依赖所在的 Python 环境，统一设置 `PYTHONPATH=src` 与
`LITELLM_LOCAL_MODEL_COST_MAP=true`。默认 shell 的 Python 不一定安装了 pytest。

不要先全仓库 `--collect-only` 再筛选：旧脚本在导入时就会执行断言、启动子进程，
甚至等待。直接指定相关文件或 node ID；`-k` 仅在这个小范围内进一步筛选。
`--durations=5` 用于定位 pytest 用例开销；旧脚本还需要测量整个进程/文件的耗时，
否则收集期间的成本不会体现在用例耗时排行里。

## 2026-10-29 静态检查

- `tests/` 下有 66 个 Python 文件，其中 62 个为 `test_*.py`，包含 684 个
  `test_` 函数/方法定义；这是 AST 统计，不包含参数化展开数和 unittest subtest 数。
- 14 个文件名为 `test_memory_*.py`；轨迹、Raw Store、长期存储等另有独立文件。
  目录目前是扁平结构，混合单元测试、集成测试、旧式脚本和手动分析/评估入口。
- 24 个 `test_*.py` 没有 `test_` 函数定义，使用顶层断言/脚本分支。
  它们在 pytest 收集时也可能执行；只运行这些文件可能出现断言已执行但 pytest
  退出码为 5（未收集到用例）的情况。单独执行旧脚本更容易准确报告结果。
- 最大文件包括 `test_skills.py`（811 行）、`test_memory_extractor.py`（802 行）、
  `test_memory_investigator.py`（786 行）；文件长度不能直接证明运行缓慢。
- 未发现 AST 完全相同的 `test_` 函数体。模块、CLI、Pipeline 在同一行为上存在
  分层覆盖，但验证边界不同；没有足够依据认定是可删除的重复测试。
- 部分文件从其他测试模块导入 fixture/辅助函数，例如 decision recovery 导入
  investigator、agent pipeline 导入 legacy pipeline。选择目标时保留默认导入方式；
  将来整理共享辅助代码可独立评估，本次未移动文件或修改收集规则。
- `tests/test.py` 读取硬编码的本地日志路径，是手动检查脚本，文件名不匹配默认的
  `test_*.py`/`*_test.py`；`analyze_agent_run.py`、`eval_skill_selection.py` 与
  `fixtures/mcp_server.py` 也不属于默认测试文件匹配范围。没有扩大或缩小匹配规则。

## 自动执行配置检查

未发现 `pytest.ini`、`tox.ini`、`setup.cfg`、`conftest.py` 或
`[tool.pytest.ini_options]`；没有仓库内 CI、编辑器任务、pre-commit 配置或活动 Git hook
自动触发全量测试。当前进程没有设置 `PYTEST_ADDOPTS`。
未发现需要移除的默认全量、全局重试、自动 fixture 或耗时插件配置。
本次保留 pytest 默认收集行为，没有新增 `addopts`、marker 排除或插件禁用设置。
检查范围是本仓库及当前进程，不代表外部编辑器或用户全局配置均已检查。

README 之前首先展示无目标全量命令，并列出大量 direct-run 命令，容易被当作
每次开发的检查清单。本次改为先展示定向测试，并明确全量和独立脚本的适用条件。

## 耗时线索与有限实测

本次未执行完整套件，也未全量收集，所以以下不是全仓库慢测试排名。

| 文件/入口 | 耗时 | 原因及解释 |
| --- | --- | --- |
| `tests/test_model_retry.py` | 本次独立执行 5.274 秒（含导入） | 模拟模型错误，但没有替换实际退避等待；一次恢复等待 1 秒，耗尽重试等待 1+2 秒，合计固定等待 4 秒。在 pytest 下这部分发生于收集阶段。脚本通过。 |
| `tests/test_project_instructions.py` | pytest 报告 1.14 秒，26 项通过 | 最慢单用例约 0.01 秒；本次仅用它核对项目指令相关行为，未发现明显慢用例。 |
| `tests/test_environment.py` | 未实测；包含 0.3 秒正常等待与 0.2 秒超时截止 | 子进程中的 `sleep(2)` 旨在被超时中断，不能直接计为实际等待 2 秒；还包含多次真实 sandbox 命令启动。 |
| `tests/test_task_interrupt.py` | 未实测；每个 worker 启动等待上限 10 秒、退出等待上限 10 秒、进程检查上限 3 秒 | 两种 worker 模式验证 SIGINT 和权限异常恢复。子进程 `sleep(20)` 应提前中断，不等于每次耗时 20 秒。 |
| LiteLLM 导入 | 未单独计时；未设置本地价格表开关时观察到远程获取失败提示 | 网络/重试可增加启动成本；测试命令使用已有本地价格表开关，不改变模拟模型、断言或测试覆盖。 |

暂不重构这些测试。若后续专门优化退避测试，可评估控制时钟并验证等待调用；
中断/超时集成测试仍应保留真实进程验证，不因耗时直接跳过。

本次验证：项目指令专项 26 项通过，模型重试独立脚本通过；没有运行其他业务模块、
Memory Agent 关联回归、真实模型评估或完整套件。实测机器负载及冷启动会影响耗时，
不能将一次样本作为稳定性能基线。

## Legacy 执行流程退役后的定向检查

以上静态数量与耗时是历史检查记录。当前正式 Pipeline 统一为 agent，
`tests/memory_test_support.py` 提供共享 Pipeline 模型、临时 Home、运行及报告工具；
新版测试不再导入旧 Pipeline/Extractor 测试 fixture。
`test_memory_extractor.py` 改为直接验证仍被使用的公共契约；旧模型请求/修复测试退役，
保留证据、JSON、敏感信息、配置、费用和模型接口覆盖。
第二阶段已删除旧离线过滤/分段模块、检查工具及其专用测试。共享契约 fixture 直接
构造 Rollout 事件和截断 ID，不依赖旧模块；Agent/Consolidator 的预算测试继续保留。

先选择共享契约和预算的直接测试文件；
再选择报告转换/验证、调查/恢复/CLI、轨迹、Rollout、Raw、整合、长期存储、索引、
跨会话加载以及整合/存储工具的关联测试。继续使用文首包装命令，
不要为了此次退役执行无目标 pytest、全仓库收集或完整套件。
