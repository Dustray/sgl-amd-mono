# galaxyprof 工具库设计

## 1. 首版范围

在仓库根目录建立独立的 `galaxyprof/`，支持单独复制、构建和安装。以 DeepSeek V4.1 的 gfx936 服务为首个接入对象，覆盖 eager、HIP Graph、普通 decode 和 MTP target verify。首版按 block 采集，保留 CPU、HIP、网格阶段和物理 CU 联合视图，以及现有 CSV 和摘要。后续可扩展到 wave（warp）级采集和 Qwen 模型。

工具库的采集、计时、缓冲区管理、文件读写、对时和分析均用 C++ 实现。DeepSeek 的 Python 服务继续负责请求调度和模型执行，通过薄接入层传递模型上下文、forward 边界和客户端请求窗口。独立 C++ 程序可以直接使用工具库。

现有 DeepSeek 采集命令和历史 `rank-*.pt` 分析路径保留。新流程使用独立的 C++ 原始格式。以下接口以安装的头文件及 DeepSeek 适配代码为准。

## 2. 工具库与模型的边界

| 组件 | 职责 | 依赖 |
| --- | --- | --- |
| HIP 头文件 | 读取硬件编号与时间戳，按 block 写入阶段边界 | HIP |
| C++ 采集库 | 设备探测、时钟采样、缓冲区、Graph 快照、CPU 区间、原始文件 | HIP、C++ 标准库 |
| C++ 离线库和 CLI | 读原始记录与 hipprof 数据库、校验、对时、汇总和导出 | SQLite、Protobuf、Perfetto schema、zlib |
| DeepSeek 适配层 | K1/K1 Peer/K2 阶段表、活动标志、任务分工、同步语义、HIP 启动匹配 | 工具库接口 |
| 服务接入层 | 获取 batch、rank、stream、模型状态和请求窗口，调用 C++ | 现有 SGLang、PyTorch |

建议目录如下。DeepSeek 适配层放在模型目录，独立工具库通过公开接口接收模型描述。

```text
galaxyprof/
  CMakeLists.txt
  include/galaxyprof/       HIP 采集头文件和 C++ 接口
  src/                     采集、原始格式和离线分析
  tools/                   galaxyprof 命令
  examples/                单卡 HIP 示例
  tests/                   独立验证
  SKILL.md                 Agent 接入指南
  DESIGN.md
sgl_amd_mono/deepseek_v41/gfx936/
  profile_adapter/         DeepSeek 的 C++ 适配层和服务调用桥接
sgl_amd_mono/common/
  galaxyprof.py            公共 Python 调用入口和 DLPack 视图
```

工具库提供通用 C++ 接口。模型适配层按阶段解释原始标记，并提供识别目标 kernel 和切分请求窗口的规则。DeepSeek 的导出命令链接该适配层，复用通用离线库。独立 CLI 可直接导出通用阶段视图。

### 2.1 接口约定

| 接口 | 输入与结果 |
| --- | --- |
| `Model::register_kernels` | 模型重写此方法，用 `KernelRegistry::add<Stage>` 注册算子名称、显示标题、轨道类别和阶段枚举 |
| `Session` 构造函数 | 接收会话元数据，探测设备并校准时钟 |
| `Session::begin_forward / end_forward` | 接收模型、模式和行数，由 C++ 记录主机时间 |
| `bridge::Capture::select_rows` | 模型适配层根据各 rank 的行数决定是否采集。返回空值跳过当前步，返回零表示参与采集的零行 peer |
| `bridge::Capture::begin / snapshot` | 公共层管理跳过步数、已采集步数和当前步状态，检查完整性后提交快照 |
| `bridge::Frame` | 接收模型提供的 `Launch` 序列，分配连续显存，按调用顺序创建 DLPack 视图 |
| `Launch::words` 和 `Buffer` | 根据启动描述计算容量并分配设备缓冲区 |
| `Session::snapshot` | 在对应 stream 上提交单次启动或连续多次启动的快照。Graph 在 capture 前绑定视图，选中 replay 结束后提交快照 |
| `Session::finish` | 等待本会话的复制完成，采样结束时钟并发布原始文件 |
| `Adapter::schedule` | 根据启动上下文、全体 block 的标志和阶段索引，返回任务名、活动状态和同步类型 |
| `Adapter::match_hip` | 根据实际启动序列和 HIP 操作定位目标区间、对时锚点和选中步骤的窗口 |

通用示例可仅提供阶段名称和边界，使用默认阶段解释。模型专有的任务分工与 HIP 窗口匹配通过适配层补充。

## 3. 设备采集

### 3.1 固定行布局

复用 [现有 HIP 计时函数](../sgl_amd_mono/deepseek_v41/gfx936/device.h)。每次 launch 单独分配一段记录。首版支持固定阶段表，阶段可以按 block 跳过。

```text
每个 block 的行宽 = 1 + 2 × 阶段数
row[0]             低 32 位为硬件编号，高 32 位供模型记录活动与布局标志
row[1 + 2 × i]     阶段 i 的开始 ticks
row[2 + 2 × i]     阶段 i 的结束 ticks
```

下一阶段的开始时间可以表示同步释放。两者之间的间隔由模型根据同步语义解释。最后一个阶段的结束时间由 kernel 退出标记写入。未执行阶段沿用 DeepSeek 的零时长约定。原始记录保留完整的 64 位字，解码时按无符号位模式处理。

设备接口提供 `begin`、`mark_end`、`mark_start` 和 `end`。模型在已有同步点前后调用。保留原有 CTA、网格及跨卡同步顺序。仅在编译期启用采集的 kernel 变体里写记录。关闭采集时不读时钟、不分配采集缓冲区。

### 3.2 动态设备属性

- 每个设备独立读取架构、计算单元数、wave 大小和 `hipDeviceAttributeWallClockRate`。时钟频率按设备保存。
- 按实际 grid 三维尺寸计算 block 数和线性编号。只有三维线程坐标均为零的线程写入该行。分配前检查尺寸乘积、行宽和总字节数是否溢出。
- gfx936 从 `HW_ID` 解出 `SE / SH / CU`。物理轨道由设备身份和解码后的 CU 标识确定。跨 launch 重新读取位置。
- 未验证架构通过独立解码接口扩展。首版遇到没有对应解码器的设备时明确报错。
- 允许多个 block 同驻一个 CU。重叠区间分轨，按物理 CU 去重统计。只有模型声明一块一 CU 时才校验覆盖数量和集合稳定性。

### 3.3 缓冲区与 Graph

每个 rank 有独立采集会话。每次启动按实际 grid 和阶段数预留空间。每个 stream 的在途写入区域独立。采集库在提交前验证容量、设备和记录布局，超出预算时报告所需字节数。

eager 模式下，同一步各 launch 写入互不重叠的区域。步结束后在对应 stream 上提交异步快照。Graph 模式下，在 capture 前分配稳定地址，记录每个节点对应的切片。选中的 replay 完成后，在同一 stream 上复制快照，确保下一次 replay 覆盖前已完成读取。DeepSeek 将同一步所有启动的时间戳放在一块连续显存中，每步提交一次异步复制。不同 stream 使用独立缓冲区，跨 stream 复用时由调用方通过事件建立依赖。

Graph 持有其设备缓冲区，采集会话持有已提交的快照。DeepSeek 可能在预热阶段建立 Graph，早于会话启动。此时由 Graph 自身持有计时视图，后续会话只接收选中步的快照。停止时等待本会话的复制完成，检查 HIP 错误并写文件。Graph 仍可能重放时继续保留节点地址。采集失败时释放已完成的资源，保留明确的失败状态。

## 4. DeepSeek 首次接入

### 4.1 服务侧传递的数据

现有 [服务采集逻辑](../sgl_amd_mono/deepseek_v41/gfx936/serving_profile.py) 与 [客户端请求](../bench_flash_next.py) 提供了以下上下文。

| 接入点 | Python 传递 | C++ 负责 |
| --- | --- | --- |
| 服务启动、停止和状态查询 | 会话 ID、输出目录、参与 rank、目标 DP rank、跳过步数、采集步数、MTP 和 Graph 模式 | 建立会话、校准时钟、记录完成状态、写原始文件 |
| Target 和 Draft forward | 调用开始、结束、模型类型、forward mode、实际行数 | 读取主机单调时钟，保存 CPU 区间 |
| 目标 decode 或 verify | rank、未填充的全局 token 行数、模式、实际层号和 kernel 类型 | 筛选采集步、记录启动序列和覆盖情况 |
| kernel 启动及 Graph 重放 | 设备、当前 stream、实际启动参数、重放边界 | 分配切片、绑定计时地址、保存选中步的快照 |
| 客户端请求 | 请求开始和结束时间、DP rank | 确定联合视图的时间原点和采集窗口 |

保留现有服务的 `arm.json`、`stop` 和状态查询协议。C++ 按会话 ID 区分连续采集。Python 只在已经存在的调用边界传递数据。客户端继续通过现有请求路径发送负载并控制 hipprof。

### 4.2 K1、K1 Peer 和 K2

复用 [K1](../sgl_amd_mono/deepseek_v41/gfx936/k1.hip) 和 [K2](../sgl_amd_mono/deepseek_v41/gfx936/k2.hip) 的计时点及模板分支。保留现有 `timeline` 参数和形状检查。C++ 桥接层把采集库管理的内存包装成现有算子可用的 tensor 视图，由共享所有权保证生命周期。Python 侧无需创建计时 tensor、执行快照或保存 `.pt`。

当前模型的三个阶段表分别为 K1 16 阶段、K1 Peer 6 阶段、K2 23 阶段。[DeepSeekModel](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/model.cpp) 统一注册各算子和阶段。采集用注册表计算缓冲区布局，导出用同一份注册表检查原始记录。阶段枚举的序号对应设备写入的时间戳对，末尾的 `Count` 表示总数。注册表按序号排列名称，拒绝重复算子、重复阶段、缺项和越界编号。

[调度规则](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/schedule.cpp) 按 K1、K1 Peer 和 K2 分别解释活动掩码、布局、实际任务、peer polling、局部或网格同步及混合阶段。布局变化只调整本次启动的显示名称和任务归属。保留现有 `.gprof` 的阶段顺序和版本。

以实际启动序列判断覆盖情况。请求所属 rank 可执行 K1 和 K2。零行 peer 可以只执行 K2，也可以执行 K1 Peer 和 K2。按模型当前配置检查期望层数和每层调用顺序。模型的 80 block、40 层、TP8 等条件仅在适配层验证。

### 4.3 构建与加载

现有 [HIP 编译缓存](../sgl_amd_mono/common/hip_ext.py) 对传入源文件的内容计算缓存键。将新增设备头文件及其依赖纳入对应算子的源文件集合，确保头文件修改触发重编译。涉及公共 `device.h` 时检查所有引用它的编译入口。

公共 [桥接接口](include/galaxyprof/bridge.h) 随采集库安装，提供 DLPack 视图、会话状态、快照、文件写入和 C ABI 错误传递。[DeepSeek 适配层](../sgl_amd_mono/deepseek_v41/gfx936/profile_adapter/bridge.cpp) 只导出 `gp_start` 和 `gp_frame`，分别创建模型采集会话和启动计划。Python 通过适配库及其依赖加载完整接口。

其他 monokernel 模型可复用公共 Python 接口。沿用同一 runner、算子封装和 Graph 管理路径时，只需补充 HIP 标记和阶段描述。自建 runner 的模型需要在自己的 forward、step 和 Graph 入口调用公共接口。

## 5. 原始记录和输出

### 5.1 原始记录

每个 rank 生成一个 `runtime/rank-<rank>.gprof`。客户端将请求窗口交给 C++ 保存为会话级 `runtime/requests.gprof`，包含会话 ID、请求所属 rank 和主机单调时钟起止纳秒。采用带版本号的小端二进制格式，按显式字段和长度编码。每个 rank 文件包含以下信息。

- 文件头记录格式版本、会话 ID、rank、设备身份、架构、时钟频率及模型适配版本。
- 时钟锚点保留采集前后的主机起止纳秒和设备 ticks。
- CPU 区间记录阶段、模式、行数和起止纳秒。
- 启动描述按实际调用顺序记录 step、layer、kernel、stream、grid、block、阶段表及行数。首版格式固定为每个 block 一行。
- 时间戳数据按启动顺序保存固定行原始值，保留活动与布局标志。
- 完成信息记录实际采集步、启动数、记录数和错误状态。

写入临时文件，完整校验后原子替换。读取时检查格式版本、长度、计数、会话一致性、时间戳单调性和预期 rank 集合。缺失或截断的记录不能生成成功摘要。离线工具按 rank 和 launch 分批处理，避免将所有事件同时展开到内存。

### 5.2 时钟与 HIP 对齐

每个 rank 在采集前后用小型 HIP kernel 采样 `wall_clock64()`，以主机单调时钟包围采样和回读。沿用现有预热和多次采样后取最短窗口的流程。通过两组锚点中点拟合 ticks 到主机纳秒的映射，报告时钟频率偏差和锚点半宽。跨卡比较限定在已校准的同一主机时钟域内。

用 SQLite 只读打开 hipprof 的 `serving.db`。读取各进程的 `HIPOPS_*`、`HIPCOPY_*` 和 `STR_TABLE`。按进程和字符串编号解析 kernel 名称，按设备、队列和时间排列操作。使用实际 rank 与设备映射关联记录。

DeepSeek 适配层按 K1/K1 Peer 和 K2 序列匹配启动，沿用现有 K1 时间中点偏移校准、异常长区间检查和 Graph 窗口截取规则。Graph 视图包含目标层外的 Draft 和 Head。缺少有效对齐锚点时明确报告，避免输出未经校准的联合时间线。

### 5.3 轨道和统计

| 轨道 | 来源 |
| --- | --- |
| CPU target / draft | 服务侧 forward 起止 |
| Target Verify / Decode | 每步实际目标层的首尾标记 |
| Decode Step | 优先采用 HIP 窗口。缺少窗口时用 CPU 边界和目标层标记估算 |
| K1 / K1 Peer / K2、网格阶段 | 启动记录和各 block 的阶段时间 |
| 每个物理 CU 的计算与 peer 操作 | 实际硬件编号、活动标志和模型任务分类 |
| HIP kernel、拷贝、步骤间隙和采集覆盖范围 | `serving.db` 的操作区间及选中窗口 |

保留现有默认视图中的等待留白。等待、peer polling、未分配和混合时间在 CSV 中分别记录。网格工作时长采用工作区间并集。多个 block 共享 CU 时，物理 CU 数按硬件标识去重，重叠时间按区间并集统计。平均每 block 时间与每 CU 时间分别计算。

DeepSeek 输出文件沿用既有名称。

- `deepseek_v41_serving_per_cu.pftrace`，使用 Perfetto TrackDescriptor 和 TrackEvent，按轨道流式写入。
- `cu-stages.csv.gz` 和 `grid-stages.csv`，保留现有列名、单位和统计含义。
- `trace-summary.json`，保留启动计数、轨道数、采集覆盖和时钟对齐信息，增加原始格式与适配版本。

## 6. 构建、安装和使用

CMake 统一管理 C++ 依赖。构建机需具备 CMake、C++ 编译器和目标平台的 HIP 工具链。离线分析可在无 GPU 的机器上单独构建。SQLite、Protobuf、Perfetto 的 trace schema 和 zlib 由构建系统获取并编译。固定版本和源码校验值，支持预置源码目录供离线构建。工具库构建和运行无需 Python。

通过 `protoc` 生成 Perfetto C++ 消息类型，按包写入 trace。采集库独立于导出端依赖。安装导出 CMake targets、头文件、库、CLI 和 Agent 指南。独立示例只链接公开接口。DeepSeek 适配层单独使用已安装的工具库构建服务桥接库和 `galaxyprof-deepseek`，通过同一安装前缀定位依赖。

在项目根目录执行以下命令。这里使用本机 DTK 工具链。离线构建时给工具库配置命令传入 `-DGALAXYPROF_SOURCES=/path/to/archives`。HIP 构建需要该目录中的 `dlpack.h`。无 GPU 的离线分析机器可用 `-DGALAXYPROF_HIP=OFF` 构建工具库。

```bash
export GALAXYPROF_PREFIX="$PWD/build/galaxyprof-install"
cmake -S galaxyprof -B build/galaxyprof -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_HIP_ARCHITECTURES=gfx936 -DCMAKE_HIP_COMPILER=/opt/dtk/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/dtk -DCMAKE_INSTALL_PREFIX="$GALAXYPROF_PREFIX"
cmake --build build/galaxyprof --parallel
cmake --install build/galaxyprof
"$GALAXYPROF_PREFIX/bin/galaxyprof" check --device 0
cmake -S sgl_amd_mono/deepseek_v41/gfx936/profile_adapter -B build/galaxyprof-ds \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$GALAXYPROF_PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$GALAXYPROF_PREFIX"
cmake --build build/galaxyprof-ds --parallel
cmake --install build/galaxyprof-ds
```

DeepSeek 的 `serving` 命令统一使用 galaxyprof。安装路径默认为仓库下的 `build/galaxyprof-install`，可用 `GALAXYPROF_PREFIX` 指定。Routed TP8 在首次 prefill 后释放 EP 权重，采集命令默认在新进程中使用 `--warmup 0`。

```bash
SGLANG_AMD_DSV41_ROUTED_EXPERT_TP8=1 SGLANG_SIMULATE_ACC_LEN=4 \
  python3 tools/profile_deepseek_v41_serving.py serving \
  --input-tokens 128 --output-tokens 16 --context-length 4096 --mem-fraction-static 0.90 \
  --graph --cu-steps 2 --cu-skip 0 --warmup 0
"$GALAXYPROF_PREFIX/bin/galaxyprof-deepseek" merge --run-dir /path/to/run
```

采集结束后自动调用 C++ 导出器，读取 `runtime/*.gprof` 和 `serving.db`。第二条命令可以单独重新导出。使用 `--no-hipprof` 时，摘要标注 HIP 轨道未采集。

历史 `runtime/rank-*.pt` 文件使用 `python3 -m tools.merge_deepseek_v41_serving_profile --run-dir /path/to/old-run` 合并。历史 HIP 输入为 `serving.pftrace` 时，给该命令传入 `--trace-processor`。

## 7. Agent 接入指南

提供单份 `SKILL.md`，可作为外部 Skill 或普通 Markdown 使用。按实际接口说明以下操作。

1. 检查模型的 kernel 源码、实际编译入口、缓存键、设备架构、stream 和 Graph 生命周期。
2. 运行独立的单卡自检，确认物理 CU 解码和时间戳有效。
3. 声明阶段表和实际启动上下文，在已有边界插入标记。核实关闭采集时的运行路径。
4. 按实际 grid、阶段数和采集步数估算容量，检查 Graph 快照和多 stream 隔离。
5. 采集少量 decode step，核对完整性、物理 CU 归属、对时误差和输出文件。报告未验证项。

指南引用独立 HIP 示例和 DeepSeek 适配代码。其他模型接入时按需实现阶段解释和启动匹配规则。

## 8. 实施顺序与验收

1. **独立库和自检。** 从现有设备代码提取固定行采集和硬件编号解码。验证三维 grid、多个 block 同 CU、超出容量、异常时间戳和未支持架构。独立目录复制后应能构建、安装并运行示例。
2. **离线分析。** 先实现原始格式、对时、HIP 数据库读取和流式导出。用同一批采集数据核对新旧结果。验证阶段任务、开始时间、时长、等待分类、重叠轨道、HIP 操作和摘要。比较逻辑事件，允许轨道 UUID 和文件编码不同。
3. **DeepSeek 接入。** 接入 K1、K1 Peer、K2 和服务边界。验证 eager 与 Graph、MTP 开关、请求所属 rank 和零行 peer。确认不同 replay 的快照独立，跳过的步骤不进入目标采集。
4. **端到端验收。** 使用相同输入和配置比较采集开关下的输出 token ID，核对启动覆盖和错误状态。用 Perfetto 导入结果，检查完整轨道、无异常重叠和无缺失记录。记录实际采集开销及对时误差。

已有两组 gfx936 样本可用于回归。历史 `.pt` 文件仅由原有工具读取。对照验证可在测试中将同一批原始字段送入 C++ 写入器，正式安装包无需历史格式转换器。

| 样本 | 采集条件 | 已有结果 |
| --- | --- | --- |
| [Graph](../profiles/deepseek_v41_routed_tp8_k2_dispatch_20261228_final_graph_128/trace-summary.json) | TP8、128→16、MTP、两步 | 640 个物理 CU、640 次 K1 含 Peer、640 次 K2、48 次 Target 和 5 次 Draft CPU 调用 |
| [Eager](../profiles/deepseek_v41_routed_tp8_k2_dispatch_20261228_final_eager_128/trace-summary.json) | TP8、128→16、MTP、两步 | 640 个物理 CU、80 次 K1、640 次 K2，零行 peer 只执行 K2 |

历史计数仅用于对应样本。新采集按实际启动计划和采集范围检查。

## 参考

- [HIP 设备计时和 wall_clock64](https://rocm.docs.amd.com/projects/HIP/en/docs-5.7.0/reference/kernel_language.html)
- [Perfetto 时间线导出](https://perfetto.dev/docs/getting-started/converting)
- [Protobuf C++ 代码生成](https://protobuf.dev/reference/cpp/cpp-generated/)
- [CMake FetchContent](https://cmake.org/cmake/help/latest/module/FetchContent.html)
- [Agent Skills 文件规范](https://agentskills.io/specification)
