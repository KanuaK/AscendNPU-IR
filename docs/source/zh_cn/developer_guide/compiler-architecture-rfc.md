# AscendNPU-IR 的编译需求与重构设计

讨论稿 · 2026-11-28。需求和用例取自 GitCode master `9cadf481`。实现分支已同步到 `7f3319dbf`，纳入动态缓冲区对齐、A5 带步长的向量写入和 VF 调试屏障修复。第 4.4 节列出已接入的转换和验证结果。[调研版本][revision] · [同步版本][upstream-sync] · [GitHub 重构分支][fork]

## 1. 重构的背景与动机

AscendNPU-IR 接收处于不同编译阶段的算子程序，把它们编译成 Ascend NPU 可执行的 kernel。框架可能只给出一张张量计算图，需要编译器划分 kernel 和 tile。Triton 通常已经给出每个 program 负责的数据和访存边界。手写 HIVM（Ascend 设备方言）还可能直接指定片上地址、搬运与同步。编译器需要保留调用者已经作出的决定，补全其余部分，最后交付设备对象以及启动所需的信息。[接入接口][inputs] · [Triton 输入][ta-add] · [设备加载与启动示例][vec-run]

目前，一些本可独立验证的转换跨越了库边界。例如，HIVM 的 V2 流程在缓冲化前调整向量函数（VF）的参数和调用点，具体实现放在负责张量计算与融合的 HFusion 变换库。改一处设备函数签名，需要同时理解两套方言及其链接关系。重构希望让每项转换有明确的输入、输出和负责的代码，小到可以用一个函数或一段 IR 验证它。先确定编译器要交付什么，再决定沿用哪些方言和 pass。[HIVM 调用点][v2-vf] · [VF 签名实现][vfargs] · [链接依赖][hf-link]

## 2. NPU IR 需要完成哪些转换

F01–F16 是各入口所需的编译功能，P01–P12 是可以选择的性能优化。前者要给出可以正确启动和执行的实现，后者要说清能省下哪次计算、搬运或等待。同一能力会有两面。例如，两块需要同时保存不同内容的临时 buffer 必须占用互不覆盖的存储区间，这是分配的正确性要求。在满足这个要求的方案中降低片上峰值，才是优化。以下示例中的 GM 指设备全局内存，UB 指片上统一缓冲区，Cube 和 Vector 分别负责矩阵和向量计算，文中的 CV 指两者的协作。

### 2.1 从输入得到能在目标上执行的 kernel

| 功能点 | 需要完成的转换与例子 |
| --- | --- |
| **F01 接入输入、识别已有约束** | 从入口类型、目标、执行模式和 IR 确定从哪里接手。例如，读入 Triton adapter 的 `memref.reinterpret_cast` 和 program id，保留它们算出的起始地址和已有 kernel 边界。直接 HIVM 中给定的地址空间和同步也随输入保留。[入口约定][inputs] · [adapter 用例][ta-add] |
| **F02 保留计算、形状与数值语义** | 将逐元素、广播、规约和矩阵运算转换成等价的标量或张量运算，保留动态维、累加类型、初值及舍入方式。例如，将 `f32` 的 `2.5` 转成整数时，`RINT` 得 `2`，`ROUND` 得 `3`。即使两者的输入输出类型相同，后端也要看得见这个区别。[舍入定义][round] · [cast lowering][cast-lower] |
| **F03 表达访存与副作用** | 确定访问哪个地址、在哪些元素上生效、读写什么，以及是否向调用者返回旧值。例如，带 mask 的 load 只读有效地址，其余位置取给定的回填值。`atomic_xchg` 对同一地址不可拆开执行读和写，结果仍是交换前的值。后续融合和调度都要能查询这些效果。[掩码与间接访问][accessops] · [原子交换输入][triton-atomic] |
| **F04 形成 kernel 并覆盖完整迭代域** | 图输入需要建立设备函数边界，为迭代域生成循环、块索引和尾块。动态分块还要让 Host（宿主侧）选中匹配的设备实现。例如，若长度为 130、每块 64，则三块分别处理 64、64、2 个元素。上游动态 shape 用例中 `scf.index_switch` 按 tiling key 调用两个不同实现。若调用方已经划好逻辑 program 而物理核数较少，可让每个物理块循环处理多个逻辑块。[动态分支][tiling] · [逻辑块到物理块][blockify] |
| **F05 选择目标支持的指令** | 根据 SoC、运算、类型和布局查询目标能力，选择 Cube、Vector 或搬运指令。例如，两个 `f16` tile 的 `linalg.matmul` 在该用例中映射为 `hivm.hir.mmadL1`，保留 `f32` 累加。`Ascend910B1` 的搬运用例接受给定的 GM→L1 `nd2nz`，对能力表覆盖不到的 `l12ub` 给出诊断。选择 VF 路线时，函数体必须降到目标接受的向量操作。[矩阵乘映射][matmul] · [搬运能力用例][dma] · [向量化出口检查][vector-exit] |
| **F06 确定存储层次，插入必需的搬运和布局转换** | 输入图中的一条值依赖，在设备上可能要经过几级存储。上游 `Ascend910B3` 用例中，Cube 的矩阵累加结果在 L0C，Vector 要从 UB 读取。编译器插入 `fixpipe` 把结果转为所需布局并写到 GM，再插入 `load` 从 GM 搬入 UB。各段确定地址空间、物理布局和对齐要求后，存储规划才能分配偏移。直接 HIVM 已指定的合法搬运可沿用。[实际搬运链][placement] · [布局插入位置][layout-insert] |
| **F07 分配 Cube/Vector 工作并建立跨核通信** | 决定生产者和消费者在哪类核执行，怎样交换结果，以及拆出的入口如何配对。例如，Cube 做矩阵乘，Vector 消费结果时，同时使用这两类核的 MIX kernel 可拆成带相同核比例约定的 AIC（Cube 核）、AIV（Vector 核）函数。`dav-c220` 通过 GM 中转，`dav-c310` 可对支持的组合采用片上路径。交换方式决定要分配的空间和要同步的两端。[核比例用例][ratio] · [架构特性表][features] |
| **F08 编译线程级程序及混合调用** | SIMT 程序用线程描述计算。编译器把张量元素映射到执行组中的线程（lane），落实共享内存与线程级操作。例如，一个 SIMD 主模块若调用 SIMT 子模块，子模块从 Triton 的线程级 IR（TTIR）独立降到后端指令，编译器要让调用符号和参数在最终产物中匹配。纯 SIMD kernel 可以直接走设备映射路径。[TTIR 流程][simt] · [混合模块编译][mix] |

### 2.2 为数据和操作安排存储、次序与同步

**F09　把张量值落实为 buffer 和视图。** 输入可以同时含有 tensor SSA 和 memref。缓冲化要决定一次更新可以写回原 buffer，还是需要保留旧值。例如，`scf.for` 的 `iter_args` 接收上次迭代 `yield` 的结果。可以原地更新时，各轮可沿用同一块存储。若另一个消费者仍需读更新前的值，就要保留原内容。`subview` 只描述原 buffer 的一部分，不能当作彼此独立的新分配。[缓冲化流程][bufferize] · [循环缓冲化用例][loop-buffer]

**F10　分配和复用物理存储。** 把逻辑 buffer 的字节数、对齐、地址空间、生命期和轮换槽数变成片上偏移或 GM workspace 偏移。例如，两个大小和对齐要求均为 32 B 的 UB 临时量，同时占用时可以分别放在字节偏移 0、32。若逻辑生命期允许，且排布允许第二个的首次写等待第一个的末次异步读，就可尝试复用偏移 0，把这条先读后写约束交给同步模块落实。若排布要求它们并发占用，则要保留不同偏移。[片上存储约束][plan-guide] · [上游规划输入][plan-attempt] · [地址回写][plan-write]

**F11　编排可执行的流水。** 把搬入、计算、搬出分配到相应执行流水，确定同一 tile 和相邻迭代必须满足的先后关系。例如，`load(A[i]) → compute(A[i]) → store(B[i])` 有一条合法的顺序执行方案。若前端指定预取下一块，还要指出该读写用哪个槽、该槽何时可再次覆盖，交给存储规划检查。此处得到操作次序和槽需求。[流水依赖图与排布][cv-schedule] · [独立读写槽用例][slot-lit]

**F12　落实核内及核间同步。** 把必须等待的依赖变成目标支持的事件、置位/等待或屏障，检查输入中已有的显式同步。例如，MTE2 把数据搬入 UB，MTE3 随后从同一区域搬出。两个单元可异步运行，仅把这两条操作写成先后顺序仍可能读到旧数据，需要保证 MTE2 完成后 MTE3 才读取。跨核交换同样要让发送方和接收方配对。[核内子视图用例][alias] · [跨核与核内同步流程测试][vsync]

### 2.3 生成调用方能使用的产物

| 功能点 | 需要完成的转换与例子 |
| --- | --- |
| **F13 生成 Host/Device 启动约定** | 设备入口、参数次序、核类型、tiling 数据、workspace 和按需设置的同步锁都要与调用方一致。例如，若 workspace 中一个 `800 × i32` 的区段从字节偏移 200 开始，且它的末端最大，Host 查询函数就应返回 `3400 B`。动态输入可以由 Host 按 shape 选 tiling key。对于 Triton 现有的无参 workspace 大小回调，须从所选编译方案导出足够的静态字节数。[workspace 大小用例][ws] · [动态偏移与大小的诊断][ws-static] · [Triton 消费端][ta-abi] |
| **F14 指令 lowering、链接与生成设备对象** | 将合法设备 IR 降到后端可接受的指令、intrinsic 或库调用，链接模板、用户 bitcode 和设备符号，生成可加载对象及按需生成的 Host 库。例如，自定义算子调用外部实现时，设备对象要能解析相应符号。设备对象交给 Runtime 加载和启动。[设备编译器][hivmc] · [自定义实现][custom] · [Runtime 用例][vec-run] |
| **F15 接入自定义算子和通信** | 让扩展声明读写、临时区、执行单元和外部依赖。例如，自定义 op 即使没有声明某个实参原地写回，仍可能具有资源级读写效果，调度器须保留。分布式 `allgather + GEMM` 则要带上显式通信、依赖缓冲以及所需 SHMEM 实现。[自定义效果单测][effect-test] · [分布式编译用例][shmem] |
| **F16 单独运行、诊断和观测转换** | 提供 CLI、C/Python 的方言和 pass 接口、可重放的阶段 IR，以及支持子集的 CPU 数值执行。例如，可单独运行一个归约 pass，也可保留出错前的 IR。若输入带嵌套的 Proton 采集区间，产物要保留区间父子关系。设备 `print`、断言等可见副作用也必须保留。[Python pass 调用][py-pass] · [CPU 用例][cpu] · [中间 IR][temps] · [采集用例][proton] · [设备调试][dfx] |

### 2.4 可选择的性能优化

下面按优化作用的位置排列。“观察”给出能在 IR、静态分析或设备上核对的变化。优化是否值得默认开启，最终要比较同一目标上相同输入的结果和耗时。

**在计算图和工作划分上**

| 优化点 | 一个具体的转换，以及应观察什么 |
| --- | --- |
| **P01 图算子融合** | 例如 `%t = mul(x, y)` 只有 `reduce_sum(%t)` 一个消费者，且迭代域和副作用允许融合。把乘法放在规约读取该 tile 的位置，两者可以由同一个 kernel 完成。若原方案跨 kernel 写回整个 `%t`，可省去一次 GM 写和一次 GM 读。观察 kernel 边界和中间张量的读写字节数。[逐元素与规约的融合输入][graph-fuse] · [可融合生产者分析][graph-prod] |
| **P02 选择 tile 大小和并行粒度** | 同一行规约可以整行放进 UB，也可以沿规约轴分段计算再合并。行长很小时过度切分会增加启动或合并开销，长行则可能只有分段方案放得下。静态 shape 固化选择，动态 shape 可用 tiling key 分派。观察每核工作量、访存次数、UB 峰值与分派成本。[分块选择][graph-sched] · [动态 tiling 用例][tiling] |
| **P03 平衡 Cube 与 Vector 负载** | 在目标核比例及迭代独立性允许时，把一个 MIX kernel 中处理 64 个元素的 `vexp → vabs → store` 切成两份，绑定到两个 Vector 子块，各自处理 32 个元素。检查两次写入覆盖互不重叠的半区，再观察 Vector 侧耗时及 Cube 等待时间。[子块切分前后 IR][sub-block] |

**在向量函数和指令上**

| 优化点 | 一个具体的转换，以及应观察什么 |
| --- | --- |
| **P04 VF 融合** | 对能单独降为 VF 的算子，重构以单算子 VF 作为关闭跨算子融合时的基线。多个算子分处不同 VF 时，中间值要跨调用边界传递。SiLU 用例把 `mul → exp → add → div` 收进一个私有 VF，外层循环只调用一次。检查调用数和 VF 内的向量数据流，再看临时读写是否减少。融合范围受实参数目和栈预算限制。[SiLU 融合前后 IR][vf-silu] · [参数预算的正反例][vf-params] |
| **P05 向量化与掩码化简** | 在 VF 路线中，合法化把逐元素 `exp2` 的 `linalg.generic` 降成向量读、向量计算和向量写。可以优化的是一次处理多少元素、相邻计算能否共用循环，以及 mask 如何复用。若每次处理 8 个元素，长度 18 的最后一组只允许 2 个元素读写。另一项可直接检验的优化是把 `if` 两个分支相同的常量 mask 提到分支前共用。观察向量宽度、尾部有效元素以及重复 mask 数量。[向量化单测][vector-unit] · [mask 合并用例][mask-hoist] |
| **P06 改写规约算法** | 对允许重排结合顺序的规约，可先求局部和，再树形合并，缩短串行依赖链。点积式用例中输入投影维长为 64，实际规约轴长为 16，拆分必须按 16 进行。严格要求原浮点累加顺序时保留原实现。观察规约层数、临时量和数值结果。[规约迭代域用例][tree-reduce] |

**在数据搬运、片上资源和流水上**

| 优化点 | 一个具体的转换，以及应观察什么 |
| --- | --- |
| **P07 传播布局、合并格式转换** | 若循环内的 `vexp` 支持 Fractal 分块布局，可以让循环携带 Fractal 张量，把原先夹在循环体内的 ND↔Fractal 转换移到边界，与相邻转换合并。观察循环体内还剩多少次 `convert_layout`，以及实际物化的重排和搬运。[布局传播用例][layout-prop] |
| **P08 消除临时副本、降低峰值占用** | 同一 UB 中若先把数据复制到临时量，随后运算只读临时量，而且原值在此期间不会改变，就可以直接读原 buffer。对于仍需保留的临时量，再按生命期复用地址。前者少一次 copy，后者可降低峰值字节数，两项分别统计。[去除 copy 用例][copy-elim] · [内存规划][plan-guide] |
| **P09 保留 Cube 的片上累加结果** | 两段 `mmadL1` 循环相连，后一段继续使用前一段的 `f32` 累加结果。若可以一直保存在 L0C（Cube 累加存储），就把结果留在那里，只在最后一个消费者需要时用 Fixpipe 搬出。观察两段循环之间是否多出一次搬出。[L0C 累加用例][cube-acc] |
| **P10 软件流水、预取与多缓冲** | 计算第 `i` 块时，可以把第 `i+1` 块搬到另一槽，从而让搬运和计算重叠。增加一槽会提高片上峰值，过深预取还会增加在途数据。观察独立操作是否真正重叠、槽数和峰值，再测设备耗时。[多缓冲机制][buffer-guide] · [流水排布实现][cv-schedule] |
| **P11 消除冗余同步** | 两次搬入分别写 UB 每行的 `[0,256)` 和 `[256,512)`，可省去二者之间的同流水屏障。随后的整行搬出会读取两段，仍要保留搬入到搬出的同步。观察消掉了哪条等待，以及留下的事件能否覆盖真实冲突。[子视图同步用例][alias] |
| **P12 降低 SIMT 共享内存的 bank 冲突** | 调整线程访问共享内存时的物理地址排列（swizzle），让同时访问的不同字落在不同 bank。上游单测的一组布局在 16 bank、每 bank 64 bit 的模型中，使目的侧冲突度从 2 降到 1，源侧保持 1，逻辑元素与地址仍一一对应。这里的数值是模型断言，设备收益需实测。[swizzle 单测][swizzle-refine] |

## 3. 如何组织这些转换

### 3.1 按输入选择起始阶段

图输入从迭代域出发，先形成 kernel 和 tile。Triton adapter 已经给出 program 边界，可以从 tile 内的计算和访存接手。直接 HIVM、TileLang 或 Affinity 输入可以给出更多设备约束，编译器逐项校验并补全缺项。纯 SIMT 及混合输入中的 SIMT 子模块单独处理线程布局，在产物处汇合。[图与 Triton 分流][hf] · [TileLang 接口][tilelang] · [Affinity 输入][affinity] · [SIMT 混合路线][mix]

图中的 MIX 分支采用 HIVM V2 的顺序。MemBase 提前处理跨核交换和拆核的条件见本节末表。

```mermaid
flowchart TD
    G["张量计算图"] --> T["形成 kernel 与 tile"]
    T --> D["选择设备操作、执行单元和数据通路"]
    K["已分块的 adapter"] --> D
    H["显式 HIVM 或 Affinity"] -->|保留指定约束| D
    D -->|MIX| C["记录跨核交换边，安排 CV 流水"]
    D -->|单核| R["缓冲化，分配局部与全局地址"]
    C --> R
    R --> E["需要时配对跨核同步并拆核，再做核内同步"]
    E --> B["生成启动约定、编译与链接"]
    R -. workspace 字节数 .-> B
    T -. tiling 参数 .-> B
    S["SIMT 子模块"] --> L["线程布局、共享内存与线程指令"]
    L --> B
```

以图输入 `Y = exp(A × B)` 为例。假定这次选择 Cube 乘法、Vector 指数并放在同一个 MIX kernel 中，几个关键决定可以沿着中间值看清楚。

1. **在张量上决定算哪些元素。** 融合确定 `%acc = A × B` 在 kernel 内消费。分块给出每个输出 tile 的 M、N 范围和 K 方向累加范围。此时仍能看到 `%acc` 的用户以及迭代轴，适合决定图融合、分块粒度和允许改变结合次序的规约拆分（P01、P02、P06）。
2. **在设备操作上决定由谁计算和交接。** 把乘法映射到 `mmadL1`，保留 `f32` 累加，指出哪个核产生 `%acc`、哪个核消费它。按目标选择通过 GM 或受支持的片上通路交换。这里可以传播布局、让 Cube 累加值留在 L0C。Vector 一侧可先确定子块和 VF 边界，再决定函数体内的向量指令和掩码（P03–P05、P07、P09）。
3. **在已选通路上决定放在哪里、何时可读。** 若经 GM 中转，就需要给交接区分配 workspace，并让 Vector 的读取等待 Cube 的写入完成。若走片上，规划与同步改为使用对应片上空间和通路。选定通路后，才有依据评估复制消除、流水重叠和冗余等待（P08、P10、P11），两种通路的 Host workspace 需求也可能不同。
4. **用同一套决定生成两端产物。** Host 端得到 tiling 和 workspace 查询等实际需要的入口，设备端得到匹配的参数、偏移和同步。若调用者交来的是已经分块的矩阵乘 kernel，可以直接从第二步承接其 M、N、K 划分。

SIMT 分支在共享内存布局仍可调整时选择 swizzle（P12），再生成线程指令。它与 SIMD 主函数共享调用约定和链接结果。

图中的缓冲化、规划和拆核在两条上游路线上顺序不同。重构保留两种输入契约，使跨核通信分析和核内地址分析可以分别调用。

| 适用范围 | 哪些信息齐备后可以工作 |
| --- | --- |
| **跨核交换** | 在未拆的 MIX 上记录生产者、消费者、交换空间、槽和大小上界。若进行 CV 流水排布，此时两端仍然可见。跨核同步根据这些交换边和获分配的槽配对，之后才拆成 AIC/AIV 两个函数。在 MemBase（以存储为中心）的路线中，启用自动 CV workspace 管理时，这部分工作已能在整体缓冲化之前完成。[MemBase 排布与规划][mem-split] · [缓冲化位置][mem-order] |
| **核内存储与同步** | 对已缓冲化的 memref 及其视图规划局部地址。根据每个核实际使用的流水和物理区间生成核内同步。寄存器型目标的一条实现（HIVM V2）先在未拆 MIX 上做 CV 排布和张量向量化，再缓冲化、规划全局与局部地址、配对跨核同步，拆核后生成核内同步。[V2 张量阶段][cv-v2] · [V2 地址规划和拆核][v2] |

两条路线都能把“某一地址空间内、需要多少字节、何时占用”交给同一个分配算法。负责提取这些信息的代码分别读取跨核交换边和核内 memref。编译器因而能保留已有路线的拆核时机，同时只维护一套对齐、容量和复用规则。

### 3.2 流水、存储与同步怎样协作

在允许预取的 tile 循环中，调度提出“计算当前块时搬入下一块”，同时交出跨迭代依赖和两个槽各自的占用区间。存储规划把逻辑槽映射成地址，检查大小、对齐、并发占用和 UB 预算。同步模块读取这份地址分配、操作所在的流水以及视图范围，生成具体事件。若选择复用地址，就把“旧值末次读完成 → 新值首次写”加入候选依赖。只有这条边能由已有顺序或目标事件实现，而且不会形成等待环时，才接受该分配。[槽位物化][slot-lit] · [存储规划][plan-attempt] · [同步分析入口][sync-ir]

动态形状的片上存储仍需有可证明的字节上界。例如，上游用例把最多 256 个元素转换为 `f16`，给动态目标 buffer 写入 512 B 上界。分块模块给出每个 tiling key 的形状条件与 tile 上限，规划器据此分配，Host 分派从同一组条件选择实现。对现有 Triton 无参 workspace 回调，如果同一个入口可以选择多个实现，就要返回覆盖所有可达实现的静态上界。当前生成此回调的 pass 会拒绝动态 workspace 偏移或分配形状。[动态 buffer 上界用例][buffer-bound] · [动态分派][tiling] · [workspace 接口限制][ws-static]

重构后由编译流程把资源失败交回到作出该决定的阶段。双槽超过 UB，可以从该轮排布前的 IR 改试单槽，并重算其后的地址和同步。若问题来自 VF 栈，则回到 VF 分组处尝试更小的合法组。若图输入允许改变 tile，则从分块处重新生成设备实现、tiling 分派和相关回调。每次只改变允许自动选择的参数，显式要求无法满足时给出位置、所需和可用资源。成功尝试的设备对象和 Host 产物一起发布。[上游重试机制][retry] · [VF 栈与 UB 重试回归用例][vf-retry]

### 3.3 HFusion 在新流程中的位置

**标准的预分块 Triton 输入可以从核心编译路径移除 HFusion，旧输入由兼容入口承接。** 图融合、分块和 VF 融合仍然要实现，它们可以直接分析标准 MLIR 的迭代域、use-def 与副作用。已有的 `linalg.matmul → hivm.hir.mmadL1` 用例说明，输入本身可以记全映射所需的矩阵语义，GitCode 调研版本把对应的映射代码放在 `HFusionToHIVM` 库中。[Linalg 输入][mm-input] · [映射代码][mmmap]

迁移要为旧语义逐项找到归属。标准操作完整表达的计算保留为 `linalg`、`tensor`、`arith` 或 `math`。特殊语义需要逐项承接。例如，上游将布尔 `argmin` 降为 `vreduce<min_with_index_left>` 时保留并列最小值取左侧索引的规则。舍入、量化和原子效果也要找到等价的标准表示，或使用有明确语义和 verifier 的专用操作。旧融合属性影响跨核同步的，导入时要转成设备端可识别的通信约束。VF 签名整理则随 VF 代码迁移。退出核心的可检验条件是，关闭兼容库能独立链接和编译标准输入，开启后旧 HFusion 及混合输入仍通过数值、访存与启动约定的对照测试。外部 Triton 转换目前仍会生产 HFusion，兼容入口有实际调用者。[带索引的规约][bool-argmin] · [跨核属性读取][hf-sync] · [VF 签名整理][vfargs] · [外部生产者][ta-compute]

## 4. 代码模块、接口与单元测试

![按六项编译职责对照 GitCode 基线与重构分支的代码目录](../../images/developer_guide/compiler-module-organization-zh.svg)

上游的 `Reduction.cpp` 同时匹配 `linalg.reduce` 和 `hfusion.reduce_with_index`。重构后，两条规则分别位于 `Conversion/ToHIVM` 和 `Compat/HFusion`，标准映射因此可以独立链接和测试。[上游归约映射](https://gitcode.com/Ascend/AscendNPU-IR/blob/7f3319dbf6c20708188f5e69746fc9beabecf760/bishengir/lib/Conversion/HFusionToHIVM/Reduction.cpp#L246) · [标准映射](../../../../bishengir/lib/Conversion/ToHIVM/Reduction.cpp) · [兼容映射](../../../../bishengir/lib/Compat/HFusion/Reduction.cpp)

建议沿用 MLIR 项目的目录约定。下表中的路径相对 `bishengir/lib/`，是拟议的代码归属。方言定义放在 `Dialect/`，目标事实放在 `Target/`，改变表示的 pattern 放在 `Conversion/`，同一表示上的分析和优化放在 `Analysis/`、`Transforms/`。表内并列的小单元可以在同一库内分别测试，初期无需为每个 pass 单建一个库。

### 4.1 计算、分块和设备映射

| 代码位置与主责 | 具体实现与交给下游的结果 | 独立测试示例 |
| --- | --- | --- |
| `Frontend/`（F01）与可选的 `Compat/HFusion/`（F01–F03） | 各输入适配器解读入口约定，记录显式 kernel、布局、排布和同步要求。兼容单元单向调用标准或设备语义转换，翻译旧 op、属性和公开入口。 | 用同一预分块 kernel 的标准版本与旧版本分别导入，检查相同的 program 索引、舍入和访存效果。关闭兼容库后，让标准版本独立编译。 |
| `Conversion/Compute/`、`Conversion/Access/`（分别负责 F02、F03） | 前者实现 shape、类型、数值语义的合法化，后者处理连续、间接、带 mask 及原子访存。输出普通 MLIR 操作或有明确定义的设备操作。 | 一个 cast 用 `±2.5` 区分两种舍入。一个 mask 关闭的越界 load 返回给定回填值。一个原子交换返回旧值且只更新一次。三者均可用单个函数检验。 |
| `Transforms/Tensor/`（F04、P01、P02） | `Fusion` 按迭代域、use-def 和副作用形成 kernel 或融合组。`Tiling` 切分循环，生成尾部范围、逻辑块到物理块的映射及供 Host 分派的 key、形状条件与每个实现的 tile 上界。两者分别暴露 pass。 | 一对生产者/消费者在无副作用时可融合，加入有冲突的写入后保留边界。给定 tile 64 验证长度 130 的覆盖，再测动态 key 与设备实现一一对应。 |
| `Target/NPU/` 与 `Dialect/{HACC,HIVM}/IR/`（F05 的能力及 IR 契约） | 目标表提供 SoC 容量、核组织、存储通路和按类型/布局区分的指令能力。HACC 表达目标和入口约定，HIVM 定义设备操作及读写、流水等接口。查询结果应能区分支持、不支持、尚无覆盖。 | 固定操作和类型，只换目标、地址空间或布局即可核对能力判定。用一条缺参数的设备操作检查 verifier 的诊断。[能力单测][cube-test] · [流水接口][pipe] |
| `Conversion/ToHIVM/` 与 `Transforms/Device/{Transfers,Layout}/`（F05、F06、P07、P09） | 映射单元按能力表选计算指令。`Transfers` 读取生产和消费所需的地址空间，插入必需的 load、store 或 Fixpipe。`Layout` 插入和合并布局转换，给出行距和对齐要求。 | 单测分别检查 `matmul` 保留累加类型，L0C→GM→UB 生成一次 Fixpipe 和一次搬入，连续两段可留在 L0C 的累加只在末端搬出，以及 `vexp` 可传播布局。 |
| `Transforms/Device/CorePartition/`（F07、P03） | 决定核归属、生产消费两端、交换空间和核比例。保留跨核边后，可分别执行子块绑定和 AIC/AIV 函数拆分。 | 对同一条 Cube→Vector 边替换目标配置，检查交换空间。把 64 个元素绑定到两个子块，验证写入覆盖和拆核后两端的比例。 |
| `Transforms/Vector/`（P04–P06，承担 F05 的 VF 路线） | `FormVF` 保留已有 VF，给支持的独立操作形成合法 VF，再按预算合并候选并同步更新调用点。`Vectorize` 接收已形成的 VF，生成合法向量运算、读写和 mask。规约改写单独读取迭代域及数值许可，随后可复用同一向量化入口。 | 分别关闭、开启跨算子融合，检查两种分组均可合法化，再检查 SiLU 的调用数和参数预算。直接给 `Vectorize` 一段手写 VF，检查向量读写、尾块和 mask。单测向 `Reduction` 提供投影轴长 64、规约轴长 16 的输入，核对拆分轴。 |
| `Conversion/SIMT/`（F08、P12） | 将线程布局和共享内存 lowering 到目标指令，在本路线中选择 swizzle，导出子模块符号给后端链接。 | 枚举一组 lane 的共享内存地址，检查仍覆盖相同的逻辑元素，比较 bank 冲突度。用小调用者核对导出符号与参数。 |

### 4.2 缓冲化、流水、存储规划与同步

这四类转换都会读访存信息。建议把“基址、子视图范围、读写效果、能否判定重叠”放进只读的 `Analysis/Access/`（服务 F03、F09、F10、F12）。它沿 SSA 和视图关系查询现有 MLIR 接口，遇到未知范围就返回可能重叠。用同一根 buffer 的不相交子视图、交叠子视图、动态未知范围及跨迭代别名分别测试。设备操作所在的流水从 op 接口读取，物理地址由规划结果提供。[子视图正反例][alias] · [跨迭代用例][alias-loop]

| 代码位置与主责 | 具体实现与交给下游的结果 | 独立测试示例 |
| --- | --- | --- |
| `Transforms/Bufferization/`（F09、P08 的 copy 消除） | 使用 MLIR bufferization 接口处理 tensor→memref、原地更新、循环携带值和函数边界。copy 消除单独查询别名及读写区间。输出带既定地址空间的逻辑 buffer 和视图。 | 给 `insert_slice` 增加一个读取旧 tensor 的消费者，逐案检查是否保留副本。用 `scf.for` 验证 `yield` 的别名可追溯到下一轮。 |
| `Transforms/Schedule/`（F11、P10） | 从操作的值依赖、访存依赖、流水和迭代距离构图。选择操作所属阶段、预取位置及槽数，生成候选循环排布。保留简单顺序排布供内存紧张的情形使用。 | 提供一个搬入、计算和搬出的依赖图，检查先后顺序。给出双槽候选，核对两个并发使用区间。加入跨轮依赖后检查禁止的重排。[上游调度器单测][sched-test] |
| `Transforms/Memory/`（F10、P08 的地址复用） | 接受两类分配请求，分别来自跨核交换区和缓冲化后的局部 buffer。两者都给出空间、字节上界、对齐、指定地址及占用区间。用相同算法分配 UB/L1 或 GM workspace。按指令要求补齐物理行距，保留逻辑视图。输出每个槽的字节偏移、峰值、workspace 大小，以及由复用引入的先后约束或不可行原因。 | 用两段各 32 B 的请求测试同时占用、可复用和容量不足。再用逻辑行宽 13 B、要求 32 B 对齐的三行输入，检查物理行距为 32 B，视图仍只暴露每行 13 B。[行距对齐用例][stride-align] |
| `Transforms/Sync/`（F12、P11） | 跨核入口在未拆 MIX 上读取生产端、消费端和交换槽，配对发送与等待。核内入口读取同一核的流水、memref 区间和复用约束，分配事件并插入或校验 set/wait。对未知别名采用保守依赖。 | 给它手写的偏移、操作次序和流水，直接测试半行写互不冲突、整行读必须等待、下一轮覆写同槽须等待，以及跨核发送和接收配对。 |

对核内循环，编译流程把排布交给规划，再把可行地址和依赖交给同步。这三个模块通过函数参数或已写入 IR 的结果交换信息。只有调试和重放确实需要的结果才写入 IR。单测可直接构造依赖图、分配请求或带物理地址的 MLIR，任一模块都可在另外两个模块未运行时进行验证。

### 4.3 编译出口和验证

| 代码位置与主责 | 具体实现与交给下游的结果 | 独立测试示例 |
| --- | --- | --- |
| `Target/ABI/`（F13） | 从分块模块接收每个 key 的条件与参数，从存储规划接收对应实现的 workspace 上界，连同 kernel 入口生成设备签名、Host 分派、workspace 与锁回调。参数排列与大小计算只定义一次。 | 用给定的分配表生成 `3400 B` 回调，核对参数序号、单位和设备端偏移。给共享一个无参回调的两个实现分别设定 256 B、512 B，检查回调覆盖 512 B，且 Host 将每个 key 派到匹配入口。 |
| `Target/CodeGen/`（F14） | 组织已有 LLVM/设备 lowering、intrinsic 和模板，调用对应后端并完成 SIMD/SIMT、用户库和 Host/Device 产物的链接。 | 用最小设备函数检查导出符号和 unresolved symbol 诊断。用可替换的后端调用测试失败返回、输出路径和产物发布。 |
| `Extensions/{Custom,Distributed,Instrumentation}/`（F15、F16 的设备侧观测） | 将扩展转换为已有 op 接口、外部符号及可选元数据。自定义 op 声明临时区与效果，通信声明运行时符号，插桩生成区间、位置或可见操作。 | 分别给一个带副作用的 custom op、一条显式通信和两层采集区间，核对读写集合、符号及元数据的父子关系。 |
| `Compiler/` 和工具入口（F01、F16） | `Compiler/` 选路线、组织 pass、检查阶段出口、处理可恢复的资源失败并收集产物。CLI、C/Python 绑定、`bishengir-opt` 及 CPU runner 复用同一套注册和转换。wheel 保留现有调用方式。 | 给定一种资源失败，检查仅重试允许调整的选项，失败尝试的回调不会混入成功产物。用同一段 IR 比对 CLI 与 Python 诊断，再给 CPU 子集做一项数值对照。[阶段检查][verify] · [C 注册接口][capi] · [wheel 入口][wheel] |

依赖方向由这些接口决定。`Compiler/` 组合各转换，转换读取方言接口、目标表和只读分析。输入兼容、工具及可选扩展从外层接入。设备转换可以直接以 `ModuleOp`、`func.func` 或循环为入口，调用方无需构造整条编译链或加载 HFusion 才能测试一个规划器。

建议先用三条短链检验架构。第一条用预分块逐元素 kernel 串起 buffer、流水、同步和 workspace 回调。第二条用动态 shape 的图融合 kernel 校对多种 tiling、尾块和 Host 分派。第三条用带向量后处理的矩阵乘检验两类目标的跨核通路，并在支持的目标上单独开关 VF 融合。每条先检查本节列出的模块结果，再把生成的对象交给现有调用方在相应设备上运行。评估优化时固定目标、形状、数值模式和工具链，记录输出、相关 IR 指标和重复测得的设备耗时。这些是重构实现后的验收用例。

### 4.4 当前分支接入了哪些模块

以 Triton 的行归约为例，前端产生预分块的张量、访问掩码和带初值的 `linalg.reduce`。编译入口检查模块能否走标准路径，Triton 适配器处理 kernel 参数与屏障，设备映射读取归约的初值和 combiner。初值是求和单位元且归约维静态非空时可生成 `hivm.hir.vreduce`。初值来自调用者时，循环从该值累加。这样可以用一段 IR 单独测归约语义，也可以用真实 Triton kernel 验证同一转换。[输入判定](../../../../bishengir/lib/Compiler/InputPipeline.cpp) · [设备映射](../../../../bishengir/lib/Conversion/ToHIVM/Reduction.cpp) · [归约用例](../../../../bishengir/test/Conversion/ToHIVM/reduction-accumulators.mlir)

| 模块 | 当前分支可观察的行为 |
| --- | --- |
| 入口与设备映射（F01–F03、F05） | 标准输入从 Triton 适配器导入 kernel 参数。若地址由条件分支选择，适配器追踪所有可能的入口形参。张量算术先转为 Linalg，设备映射再选择矩阵或向量操作。普通 `f32 → f16` 窄化可保留就近偶数舍入，显式舍入或饱和用 `hivm.hir.device_cast` 表达。在 950 上，把运行时标量转换成 FP8 后广播到整个 tile，需要先把转换保留为 `hivm.hir.vcast`，让 VF 生成向量转换指令。提前降成循环内的标量 `fptrunc` 会产生错误数值。[FP8 设备映射](../../../../bishengir/lib/Conversion/ToHIVM/FP8Cast.cpp) · [最终指令用例](../../../../bishengir/test/bishengir-compile/triton/compile-triton-scalar-fp8-cast.mlir) · [入口单测](../../../../bishengir/unittests/Compiler/InputPipelineTest.cpp) · [独立与兼容映射单测](../../../../bishengir/unittests/Conversion/ToHIVM) · [数值用例](../../../../bishengir/test/Conversion/ArithToHIVMAVE) |
| 图分块与 Host tiling（F04、P01–P02） | 图入口分别调用 kernel 形成和分块阶段，沿用现有图融合与 tiling 选择策略。选定 tiling 后，`Target/ABI` 沿调用边传播常量，统一打包 Host 和 Device 参数。[图阶段](../../../../bishengir/lib/Transforms/Tensor/KernelTransforms.cpp) · [tiling 单测](../../../../bishengir/unittests/Target/ABI/TilingTest.cpp) |
| 数据通路、分核与向量函数（F05–F07、P03–P05、P07） | 设备阶段分别组织跨核搬运、布局转换、AIC/AIV 拆分和 VF 形成。VF 合并会检查符号可见性。`VFMergePhase` 明确选择在张量 IR 上合并、在缓冲化后合并或关闭合并。单测检查选定位置至多插入一次合并。给定同一个手写 VF，可以独立运行向量化，再检查循环、向量读写和掩码。[阶段接口](../../../../bishengir/include/bishengir/Transforms/Bufferization/Bufferization.h) · [阶段顺序单测](../../../../bishengir/unittests/Transforms/StageBuildersTest.cpp) · [设备阶段](../../../../bishengir/lib/Transforms/Device) · [VF 合并](../../../../bishengir/lib/Transforms/Vector/MergeVectorFunctions.cpp) · [向量化单测](../../../../bishengir/unittests/Dialect/HIVM/VectorizeLinalgTest.cpp) |
| 规约和 Cube 累加（P06、P09） | 继续使用已有的树形规约与 L0C 累加优化。前者按实际规约轴拆分，后者在允许的两段矩阵乘之间保留片上累加值。[规约轴用例][tree-reduce] · [L0C 搬出用例][cube-acc] |
| SIMT（F08、P12） | 混合调用中的线程级子模块保留 Triton lowering。共享内存 swizzle 已有独立的布局选择接口和 bank 冲突模型，继续使用现有实现。[线程级流水线](../../../../bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp) · [swizzle 单测](../../../../bishengir/unittests/Conversion/TritonAscendGPUToLLVM/SharedMemorySwizzleTest.cpp) |
| 缓冲化与存储（F09–F10、P08） | 分配器按物理行距、偏移和对齐计算片上或 workspace 占用。例如，某一维的长度上界从 4 对齐到 8 后，原来 512 B 的容量上界也要更新到 1024 B。分支与循环的各个来源均参与别名分析。若本轮临时写入在上轮结果的末次读取之前，循环携带当前槽和备用槽，在回边交换两个地址。[存储单测](../../../../bishengir/unittests/Transforms/Memory/StoragePlanTest.cpp) · [跨迭代回归](../../../../bishengir/test/Dialect/HIVM/plan-memory-conditional-aliases.mlir) · [动态对齐上界用例](../../../../bishengir/test/Dialect/HIVM/enable-stride-align-buffer-size.mlir) |
| 流水与同步（F11–F12、P10–P11） | 调度器处理执行资源和跨迭代依赖。核内同步查询切片是否相交。跨核同步可直接读取 `hivm.sync_at_compute_users`，旧输入的 `SHALLOW_CV` 在映射时转为该约定。[调度单测](../../../../bishengir/unittests/Transforms/Schedule/SmsSchedulerTest.cpp) · [同步约束用例](../../../../bishengir/test/Dialect/HIVM/block-sync-contract-errors.mlir) |
| 启动约定与设备对象（F13–F14） | Host 回调和设备取址共用 workspace 字节数和偏移。以 `Ascend910B4` 为例，启用 FFTS 时，启动器在锁、workspace 和用户参数之前传入一个 8 字节的基址，设备入口按同一顺序解码。图调度和独立 pass 调用同一个 tiling 参数打包函数，图调度从这个 pass 获取所需方言和外部模型。Host 的 tiling 大小回调返回 64 位的 `i64` 项数，workspace 回调则返回字节数。设备链接成功后才发布目标文件。[参数打包单测](../../../../bishengir/unittests/Target/ABI/TilingTest.cpp) · [入口参数单测](../../../../bishengir/unittests/Compiler/InputPipelineTest.cpp) · [workspace 单测](../../../../bishengir/unittests/Target/ABI/WorkspaceTest.cpp) · [链接器单测](../../../../bishengir/unittests/Target/CodeGen/DeviceLinkerTest.cpp) |
| 自定义算子与通信（F15） | `Extensions/Custom` 解析原地绑定的输出编号和可选字节视图。HIVM verifier、内存效果分析和缓冲化共用该约定。`Extensions/Distributed` 分别识别需要沿用生产者核类型的通知、沿用输入布局的指针和 token，以及设备链接阶段遇到的 SHMEM 符号。[绑定单测](../../../../bishengir/unittests/Extensions/OperandBindingsTest.cpp) · [符号单测](../../../../bishengir/unittests/Extensions/ShmemTest.cpp) |
| 采集与诊断（F16） | Proton 分析按 A5 采集协议检查区间上限，再分配编号并记录父区间。设备侧标记和 Host 元数据使用同一编号。编译重试只在成功后将结果发布到调用者的模块。从 MLIR pass 调用完整编译器时，驱动在私有上下文中运行，继承宿主为该管线注册的方言和外部接口。仓内 Python 入口通过 `register_dialects(ctx)` 提供这些接口。失败时保留调用方 IR、源位置和诊断附注。成功时写回通过校验的结果，保留嵌套模块在父符号表中的名字和可见性。[上下文与资源单测](../../../../bishengir/unittests/Compiler/CompileInvocationTest.cpp) · [采集单测](../../../../bishengir/unittests/Extensions/ProtonScopesTest.cpp) · [重试单测](../../../../bishengir/unittests/Compiler/RetryTest.cpp) · [Python 入口](../../../../bishengir/test/python/bishengir_compile.py) · [嵌入式编译正例](../../../../bishengir/test/bishengir-compile/hivm/compile-pass-result.mlir) · [失败诊断](../../../../bishengir/test/bishengir-compile/hivm/compile-pass-failure.mlir) |

**HFusion 的边界。** 标准预分块 SIMD 的入口和设备映射均可独立链接。入口程序的 8 个用例中，有一例把张量加法、屏障和两次打印从 Triton adapter 一直编译到 HIVM。设备映射程序的 12 个用例覆盖标准算术、矩阵、归约和目标相关的 FP8 转换。两者的实际链接命令均没有 HFusion 库。含旧操作的混合测试覆盖 7 个用例，链接 HFusion 的兼容、方言和工具库。[标准入口测试](../../../../bishengir/unittests/Compiler/InputPipelineTest.cpp) · [独立和混合设备映射测试](../../../../bishengir/unittests/Conversion/ToHIVM)

符合标准入口条件的 950 Triton kernel 通常采用 V2，VF 合并可在缓冲化前或后完成。指定 UB 预算感知分组、VF 栈限制或 MIX/CV 流水时，自动选路保留实现该策略的流程。用 Triton 实际编译参数在 A2 和 950 重放带尾块加法和带索引 argmax，两例在两台机器上都执行了 `import-standard-triton-kernel`。完整 CLI 仍链接 HFusion。旧算子、图融合、Host tiling 策略、历史 950 V1 和部分 CPU 转换仍有实际消费者。完整产品关闭兼容库是第 3.3 节尚待实现的验收条件。[标准入口判定](../../../../bishengir/lib/Compiler/InputPipeline.cpp) · [兼容接口](../../../../bishengir/lib/Compat/HFusion/CompilerInterfaces.cpp)

**设备验收。** Triton-Ascend 用例核对实际选中的候选编译器，使用独立缓存，并将 NPU 输出与 CPU 参考比较。用例包括带尾块的加法、行求和、softmax、两种 argmax、矩阵乘，以及按运行时行数迭代的 kernel。加法要求前 4099 个元素全部写回，同时检查最后一个 tile 的 253 个无效位置保留哨兵。argmax 分别检查并列负值取左侧索引，以及全 NaN 输入返回有效索引。循环用例分别传入一行和五行，检查零次和多次迭代时对上一行数据的处理。950 另测 E4M3FN 和 E5M2 两种 FP8 格式。用例写回原始字节，检查正负数、零和舍入边界，例如同一个 `1.5` 分别应写成 `0x3c` 和 `0x3e`。[Triton 设备用例](../../../../integration/triton_ascend/test_compiler_architecture.py)

两台服务器验证同一发布源码 `f901e7bf062f`，归档 SHA256 为 `a6c65714c24452f17847ce17063eda4b0a5a37bf528c091e19537e23d69f6422`。验证覆盖 `bishengir-compile`、`bishengir-opt` 和 `hivmc`、全部 38 个模块测试程序及完整 BiShengIR lit。实卡用例使用独立 Triton 缓存，记录 Triton 实际调用的编译器。A2 在同步提交上完成构建，逐一核对两份归档的 6193 个成员后，以发布源码运行实卡用例。[受测实现](https://github.com/KanuaK/AscendNPU-IR/commit/f901e7bf062f5c860b3a1b489b1d3b3034a3dd9d)

| 环境 | 模块单测 | BiShengIR lit | Triton 实卡 |
| --- | --- | --- | --- |
| A2 · Ascend910B4 · CANN 9.0 | 539/539 通过 | 全部 1756 项，1536 通过、196 项环境不支持、2 项预期失败、22 项失败 | 7 项通用用例通过，2 项寄存器架构 FP8 用例跳过 |
| 950 · Ascend950PR_9579 · CANN 9.1 运行时，使用 9.2 weekly 编译工具、模板和反汇编器 | 539/539 通过 | 全部 1756 项，1615 通过、139 项环境不支持、2 项预期失败、0 项失败 | 9/9 通过，含 7 项通用用例和 2 项 FP8 原始字节核对 |

本次 GitCode 同步新增的三项回归在两台服务器上均通过，分别覆盖空掩码不写内存、带步长的向量写入、动态对齐后的缓冲区上界。[空掩码](../../../../bishengir/test/Conversion/VectorToHIVMAVE/continuous-onept-mask.mlir) · [带步长的写入](../../../../bishengir/test/Conversion/VectorToHIVMAVE/strided-transfer-write-a5-word.mlir) · [对齐后的上界](../../../../bishengir/test/Dialect/HIVM/enable-stride-align-buffer-size.mlir)

A2 的 22 项失败在同机运行 GitCode 调研基线 `9cadf481` 时逐项复现。其中 21 项调用 950 编译器时传入了 CANN 9.0 不支持的 `--cce-disable-asc-reserved-ubuf`，另 1 项为 `compact-slice-2d.mlir` 的反汇编检查。该用例编译 950 的 C310 指令。A2 上候选和调研基线生成的对象逐字节相同。950 默认的 CANN 9.1 反汇编器使同一条 FileCheck 失败。换用与目标匹配的 CANN 9.2 objdump，同一对象解出预期的 DMA 指令，完整 lit 的其余结果一致。[C310 用例](../../../../bishengir/test/bishengir-compile/hivm/compact-slice-2d.mlir)

A2 CANN 9.0 设备头缺少上游打印模板使用的 `CCE_PRINT_CC`，该环境实际沿用已校验的 C220 设备模板，并构建本轮 Host bitcode。两套嵌入式入口也分别实际生成了设备对象，并把结果 LLVM IR 交还给调用者。本轮设备用例核对数值与访存边界。优化收益需按第 4.3 节的口径计时。[嵌入式入口用例](../../../../bishengir/test/bishengir-compile/hivm/compile-pass-result.mlir)

[revision]: https://gitcode.com/Ascend/AscendNPU-IR/commit/9cadf4810d8f569512eccd46015ab2793e3e8c1d
[upstream-sync]: https://gitcode.com/Ascend/AscendNPU-IR/commit/7f3319dbf6c20708188f5e69746fc9beabecf760
[fork]: https://github.com/KanuaK/AscendNPU-IR/tree/refactor/compiler-architecture
[inputs]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/conversion/interface_api.md
[ta-add]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/bishengir-compile/triton/compile-triton-add.mlir#L7
[vec-run]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Integration/HIVM/VecAdd/main.cpp#L17
[v2-vf]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/v2/HIVMV2Pipelines.cpp#L120
[vfargs]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HFusion/Transforms/SimplifyVFArgs.cpp#L84
[hf-link]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/CMakeLists.txt#L12
[round]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/include/bishengir/Dialect/HFusion/IR/HFusionEnums.td#L137
[cast-lower]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Conversion/HFusionToHIVM/HFusionToHIVM.cpp#L291
[accessops]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/include/bishengir/Dialect/HFusion/IR/HFusionOps.td#L669
[triton-atomic]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/bishengir-compile/triton/compile-triton-atomic-xchg-5d.mlir#L29
[tiling]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HFusion/AutoSchedule/test-host-multiple-tiling.mlir#L3
[blockify]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/auto_blockify.md#L66
[matmul]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Conversion/HFusionToHIVM/matmul.mlir#L1
[dma]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/verify-dma-capability.mlir#L1
[vector-exit]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/HIVMVectorize.cpp#L249
[placement]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/insert-load-store-mix-cv-native-fixpipe.mlir#L3
[layout-insert]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/v2/HIVMV2Pipelines.cpp#L65
[ratio]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/split-mix-kernel-core-ratio.mlir#L7
[features]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/include/bishengir/Target/NPU/NPUArchitectureFeatures.td#L87
[simt]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/Triton/Pipelines/TritonPipelines.cpp#L97
[mix]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Tools/bishengir-compile/regbase/BiShengIRCompileMain.cpp#L518
[bufferize]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.cpp#L80
[loop-buffer]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/Bufferization/bufferize-and-clone-yield-operand.mlir#L6
[plan-guide]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/plan_memory.md#L14
[plan-attempt]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/PlanMemory.cpp#L4521
[plan-write]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/PlanMemory.cpp#L4773
[cv-schedule]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp#L3310
[slot-lit]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/enable-multi-buffer-slots.mlir#L11
[alias]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/sync-solver-subview-alias.mlir#L4
[vsync]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/hivm-v2-pipeline-sync.mlir#L1
[ws]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/insert-infer-workspace-size-func.mlir#L7
[ws-static]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/insert-infer-workspace-size-func.mlir#L328
[ta-abi]: https://gitcode.com/Ascend/triton-ascend/blob/865691e2e9b656bc58008170207b4108d92e8dd1/third_party/ascend/backend/compiler.py#L625
[hivmc]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Tools/hivmc/A5/HIVMCMainA5.cpp#L1589
[custom]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/custom_op.md#L18
[effect-test]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/unittests/Dialect/HIVM/CustomOpMemoryEffectsTest.cpp#L197
[shmem]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/bishengir-compile/distributed/allgather-gemm.mlir#L1
[py-pass]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/python/bishengir_compile.py#L17
[cpu]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HFusion/test_cumsum_2d.mlir#L1
[temps]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/bishengir-compile/save-temps-pipeline.mlir#L1
[proton]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Conversion/ProtonToHIVM/proton-metadata-file.mlir#L1
[dfx]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/dfx.md#L29
[graph-fuse]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HFusion/OpFusion/test_fuse_sched_flow.mlir#L3
[graph-prod]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HFusion/AutoSchedule/test-fusible-producer-analysis.mlir#L4
[graph-sched]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/hfusion_auto_schedule.md#L26
[sub-block]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/auto_subtiling.md#L25
[vf-silu]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/Analysis/VFFusion/MaxParallelKind/silu_0.mlir#L3
[vf-params]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/Analysis/VFFusion/max-func-params.mlir#L1
[vector-unit]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/unittests/Dialect/HIVM/VectorizeLinalgTest.cpp#L187
[mask-hoist]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/TransformOps/hoist-and-analyze-arith-vector-mask.mlir#L5
[tree-reduce]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HFusion/AutoVectorize/auto-vectorize-v2-tree-reduce-iteration-domain.mlir#L4
[layout-prop]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/propagate-convert-layout.mlir#L62
[copy-elim]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/removeCopyOps.mlir#L52
[cube-acc]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/insert-fixpipe-accumulation-no-outer-fixpipe.mlir#L4
[buffer-guide]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/multi_buffer.md#L9
[swizzle-refine]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/unittests/Conversion/TritonAscendGPUToLLVM/SharedMemorySwizzleTest.cpp#L110
[hf]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HFusion/Pipelines/HFusionPipelines.cpp#L299
[tilelang]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/conversion/tile_lang_interface.md#L198
[affinity]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/bishengir-compile/affinity-auto-sync-ave.mlir#L1
[mem-split]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp#L295
[mem-order]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/HIVMPipelines.cpp#L515
[cv-v2]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/v2/HIVMV2Pipelines.cpp#L89
[v2]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Pipelines/v2/HIVMV2Pipelines.cpp#L228
[sync-ir]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/GraphSyncSolver/SyncSolverIRTranslator.cpp#L250
[buffer-bound]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/hivm-infer-buffer-size-from-slice.mlir#L4
[retry]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Tools/RetriablePassManager/RetriablePassManager.cpp#L134
[vf-retry]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/bishengir-compile/triton/compile-triton-vf-stack-overflow-retry.mlir#L13
[mm-input]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Conversion/HFusionToHIVM/matmul.mlir#L29
[mmmap]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Conversion/HFusionToHIVM/Matmul.cpp#L940
[bool-argmin]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HFusion/normalize-bool-indexed-minmax.mlir#L5
[hf-sync]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/InjectBlockSync.cpp#L516
[ta-compute]: https://gitcode.com/Ascend/triton-ascend/blob/865691e2e9b656bc58008170207b4108d92e8dd1/third_party/ascend/lib/TritonToHFusion/TritonToHFusion.cpp#L74
[cube-test]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/unittests/Target/Capability/CubeLoadCapabilityTest.cpp#L56
[pipe]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/include/bishengir/Dialect/HIVM/Interfaces/OpPipeInterface.td#L27
[alias-loop]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/test/Dialect/HIVM/sync-solver-subview-alias.mlir#L40
[sched-test]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/unittests/Dialect/HIVM/PipeSchedule/SmsSchedulerTest.cpp#L208
[stride-align]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/docs/source/zh_cn/developer_guide/features/stride_align.md#L33
[verify]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/lib/Dialect/HIVM/Transforms/V2/VerifyStage.cpp#L141
[capi]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/include/bishengir-c/RegisterEverything.h#L26
[wheel]: https://gitcode.com/Ascend/AscendNPU-IR/blob/9cadf4810d8f569512eccd46015ab2793e3e8c1d/bishengir/python/wheel/ascendnpuir/compiler.py#L101
