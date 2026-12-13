# 20 数据处理

环境见 [10](10_environment.md)，各数据集的来源和入口见 [datasets](datasets/README.md)，字段见 [60](60_parameters.md)。通用规则只在本页维护。

## 1. 运行与版本约定

- 只编辑 SH，再运行同名 SH；PY 负责类型解析与共享逻辑。一般不接受附加参数，Baseline/Plain 测试另支持 serve PORT。
- 相对路径以项目根为准，正式输入使用 Linux 路径；JSON 列表/字典外层单引号、元素双引号，布尔值写 true/false。
- VERSION 标识题库/语料/索引环境；PROFILE 标识选题、采集或 prepared 数据版本；RUN_NAME 标识一次训练/测试/报告。改变输入、tokenizer、筛选或语料时建新版本，不覆盖旧产物。
- 下载使用 HF_HUB_OFFLINE=0；本地处理使用 1。它不关闭显式教师 API。凭据从外部环境提供，避免写入会被归档的 SH。

<a id="download-transport"></a>

### 统一下载加速与续传

现有下载入口已接入 `scripts/lib/download.sh`：五套 QA 的 00_assets、模型 01、轨迹 10/11/12、基准 30/31/32、向量索引 33 和 [NQ 00_dpr](datasets/nq.md#dpr)，以及旧 HotpotQA 42、MuSiQue 46。无需另起下载任务或手工搬移到 Hub 内部缓存。独立 02_download_wiki18 也使用公共下载参数，与主 QA 的共享 wiki 下载复用同一默认目录和 HTTP 续传状态。

```bash
# Linux 项目根目录；已有 aria2c 可跳过安装，缺少时 auto 会使用 curl。
conda install -c conda-forge aria2
export SA_DOWNLOAD_ENGINE=auto
export SA_DOWNLOAD_ENDPOINT=https://hf-mirror.com
export SA_DOWNLOAD_CONNECTIONS=8
export SA_DOWNLOAD_WORKERS=2
export SA_DOWNLOAD_ATTEMPTS=5
# 先在 SH 中设置 PHASE=download-data、download-corpus 或 download-index。
bash scripts/data/nq/sh/00_assets.sh
```

这些变量可以在调用前 export，也可统一编辑 scripts/lib/download.sh 的默认值；仍在 SH 内编辑 VERSION、PHASE、CORPUS_SOURCE、模型/索引来源等业务参数。DOWNLOAD_ENDPOINT 非空时覆盖各脚本的 HF_ENDPOINT，留空沿用后者。镜像仅改变 Hub 入口，不改 Stanford/UW/Dropbox 等官方 URL，也不保证 Xet 的 CAS/CDN 链路都走镜像。

| 变量 | 默认 / 作用 |
|---|---|
| SA_DOWNLOAD_ENGINE | SH 默认 auto：公共 Hub 文件使用 aria2c，缺少时用 curl；还支持 aria2、curl、hub、xet、hf-transfer |
| SA_DOWNLOAD_HTTP_ENGINE | auto：官方非 Hub URL 使用 aria2/curl；其值独立于 Hub/xet/hf-transfer 模式 |
| SA_DOWNLOAD_ENDPOINT | 空：继承 HF_ENDPOINT；可显式设 https://huggingface.co 或 https://hf-mirror.com |
| SA_DOWNLOAD_CONNECTIONS | 8，1..16，aria2 的单文件连接/分段数；curl 忽略 |
| SA_DOWNLOAD_WORKERS | 2，1..32，外部模式中快照与 NQ 分片的文件并发；总连接量约为 workers×connections |
| SA_DOWNLOAD_ATTEMPTS | 5，1..100，aria2/curl 失败尝试数；原生 Hub/Xet 使用 SDK 自身的重试机制 |
| SA_DOWNLOAD_CACHE | 未设时为 artifacts/cache/downloads，外部 Hub 文件按仓库类型/仓库/commit/文件路径缓存；相对路径以项目根为准 |
| HF_XET_HIGH_PERFORMANCE | 0，只有原生 Hub 选择 Xet 或 engine=xet 时相关；1 显式开启高性能模式，不影响 aria2/curl |

**auto/aria2/curl 模式**：先解析固定 commit 和文件元数据，LFS 文件按上游 SHA256 验证，小型 Git 文件按 Git blob SHA1（包含 blob header）验证；已完成 Hub 缓存可校验复用。未完成 Hub/Xet 文件不当作 HTTP 前缀。外部缓存保存 .part/.aria2/.download.json，模型/语料目标目录仅复制校验完成的文件，避免续传文件被预处理或 fingerprint 当作输入。文件失败后重跑原入口可继续，完成的其他 NQ 分片无需重下。快照 allow/ignore patterns 仍生效，不会扩大下载范围。

外部引擎当前用于公共仓库；需要 gated/private token、额外请求头或特殊 Hub 参数时使用 engine=hub/xet。哈希或 commit 缺失时直接报错，不降级为无验证下载。切换 auto 的具体引擎时，未完成文件仍沿用原 aria2/curl 引擎；显式切换会拒绝，防止混用分段位图和连续前缀。锁与续传状态的保留规则见[共享 wiki 下载](#download-resume)。

**原生 Hub/Xet 模式**：engine=hub 保留 SDK 默认选择和标准 Hub 缓存；engine=xet 显式启用 Xet并检查已安装 hf-xet。支持模型、问题/语料分片及索引下载，但不承诺中断后跨进程从原进度恢复。高性能模式需在启动 Python 前设置：

```bash
export SA_DOWNLOAD_ENGINE=xet
export HF_XET_HIGH_PERFORMANCE=1
bash scripts/data/nq/sh/00_assets.sh
```

高性能模式不是 CAS 错误修复开关。hf_xet 1.7.0 以前，官方建议至少 64 GB RAM；更新版本按可用内存/容器额度调整缓冲。项目不自动升级训练依赖，先用 `python -m pip show huggingface-hub hf-xet` 核对版本。旧的 HF_XET_NUM_CONCURRENT_RANGE_GETS、HF_XET_CHUNK_CACHE_SIZE_BYTES 等变量不作为统一调参入口，避免不同 hf_xet 版本的无效配置。参考 [Xet 官方设置](https://huggingface.co/docs/hub/xet/using-xet-storage#environment-variables)。

**hf_transfer 旧版模式**：Hub 1.x 已移除集成，当前项目直接选择 hf-transfer 会清楚报错。可用独立轻量环境执行下载阶段，不降低训练环境的 Hub 版本：

```bash
python -m venv .venv-download-legacy
.venv-download-legacy/bin/python -m pip install 'huggingface_hub[hf_transfer]==0.34.4'
SA_DOWNLOAD_ENGINE=hf-transfer \
SA_DOWNLOAD_ENDPOINT=https://hf-mirror.com \
PYTHON_BIN="$PWD/.venv-download-legacy/bin/python" \
bash scripts/data/nq/sh/00_assets.sh
```

共享下载器不会自动安装或降级环境。公共层会在 Python 导入前设置 HF_HUB_ENABLE_HF_TRANSFER=1 和 HF_HUB_DISABLE_XET=1；该模式不提供可靠的中断续传，不支持代理。此环境只用于 download 阶段，prepare/index/训练回到项目环境。使用模型入口 01 时设置相同三个变量即可。参考 [Hub 迁移说明](https://huggingface.co/docs/huggingface_hub/v1.0.0.rc7/concepts/migration#hftransfer)。

官方 URL 的 aria2/curl 下载：HotpotQA 额外核验官方 MD5；其他没有发布方哈希的资源按 HEAD/Range 获取 size、ETag/Last-Modified，续传时检查身份并发送 If-Range，完成后记录本地 SHA256。这里的本地 SHA256是首次下载指纹，不冒称发布方校验值。发布方没有校验值也没有稳定 HTTP validator 时，不安全地续传会被拒绝。改变远端验证信息会报错并保留部分文件，先核对来源后选择新目录。已有旧 URL 完整缓存仍按原资源 manifest 复用。

job.json 记录解析后的下载模式、镜像、并发、缓存和高性能开关，source_download.sh 归档公共配置；原资源来源、commit、语料和索引哈希保持各自的校验契约。该设置不会扩大题目划分或关闭关联题排除，也不适用于在线教师 API、评测网页访问或系统软件包安装。

## 2. 模型与原始数据

编辑并运行 `scripts/data/sh/01_download_model.sh`，填写 REPO_ID、REVISION、MODEL_NAME。程序固定实际 commit，输出 `artifacts/models/<name>/<commit>/` 和文件指纹；已有本地模型可直接使用。后续 MODELS 与 MODEL_PATH 使用完全相同的本地 tokenizer 路径。裁判模型另建快照。

QA 从原始问答收集教师轨迹；OpenSeeker/Research/上游 BrowseComp-Plus SFT 已是轨迹。二者不能把原始问答 JSONL 与 verified.jsonl 互换。具体下载源和脚本在各数据集文件中。

## 3. QA 资源与选题

四套 QA 的**问答划分**继续使用 `RUC-NLPIR/FlashRAG_datasets` 固定 commit `bcafb8dd07d453be3cbeeeb3f78be1841bddf92c`，保持原 train/dev/test。HotpotQA、TriviaQA、2WikiMultiHopQA 新资源入口默认 `CORPUS_SOURCE=official`、`VERSION=official_v1`；NQ 默认复用已有 `flashrag_v1` 的 `wiki18_100w`，00_assets 默认只做 verify。MuSiQue 使用自己的候选段落池，默认 `official_v2`。不执行远程数据集代码。

| 数据集 | 默认官方语料 / 证据 | 覆盖范围 |
|---|---|---|
| HotpotQA | 2017-10-01 Wikipedia abstracts tar.bz2 | 官方 fullwiki 检索语料，含干扰文档 |
| NQ（可选 official；默认复用 wiki18_100w） | google-research-datasets/natural_questions 的 default train+validation 文档 | 原始 NQ 页面证据池，含全部来源页；不是完整 Wikipedia |
| TriviaQA | triviaqa-rc.tar.gz 的 evidence/wikipedia 和 evidence/web | 官方 RC 证据池；不是全网或完整 Wikipedia |
| 2WikiMultiHopQA | para_with_hyperlink.zip 的段落 JSONL | 官方段落资源，读取全部标题/句子，不按支持标签选文档 |
| MuSiQue | MuSiQue-Ans train/dev/test 的全部候选段落 | 含干扰项的去重证据池；不是完整 Wikipedia |

来源链接、版本和本地导入格式分别见各[数据集文件](datasets/README.md)。官方证据池与完整维基检索的难度不同，报告必须注明 `corpus_source`、`corpus_scope`、实际文档数和语料指纹。题目仍是 FlashRAG 开放域版本；NQ/TriviaQA 官方证据池不保证覆盖其每一题，不按参考答案筛选文档。

| 阶段 | 00_assets.sh 中的 PHASE | 行为 |
|---|---|---|
| 题目 | download-data | 下载该 QA 的全部公开划分；NQ/MuSiQue 同时下载关联题排除清单 |
| 语料 | download-corpus | 下载本数据集官方资源；共享语料需显式选择 wiki18_100w |
| 关联保护 | download-associations | 单独补齐固定 MuSiQue dev/test 单跳种子清单，适用于已有 NQ/MuSiQue 目录 |
| 预处理 | prepare | 流式转换、官方文档去重/固定切分，分离 train、protected 和评测题 |
| 本地索引 | index | 为本版本构建 SQLite FTS5 BM25 |
| 索引导入 | download-index | 替代本地构建，显式填写 INDEX_REPO/INDEX_REVISION |
| 已有环境复用 | verify | 离线校验 prepared/语料/索引、标题权重和关联题清单；不下载、不重做 prepare/index，保留 job 记录 |

编辑 SH 后逐次运行，同一资源环境沿用同一 VERSION。00_assets 下载阶段使用网络；已缓存的本地预处理/建索引可离线。官方 URL 归档缓存在 `artifacts/cache/qa-evidence/`；NQ 等 Hub 文件按下载模式使用 Hub 或统一外部缓存，共享 wiki 的外部模式复用专用目录；各 benchmark 独立生成 prepared/索引。清单记录上游地址/commit、本地路径和每个原文件 SHA256；HotpotQA 额外校验官方 MD5。首次记录的文件被修改后会拒绝复用。

### 沿用旧 HotpotQA 的阶段与已有产物

五套 QA 均保留独立 SH 参数入口，核心阶段按旧 HotpotQA 的资源→选题→采集→Judge→SFT 使用：00_assets 对应旧 32，01_questions 对应旧 42 的 prepare，02_collect/03_judge/04_prepare_sft 对应旧 43/44/45。教师 native/official-read、工具执行、续收、判分和 SFT 准备共用实现；题目来源、支持事实覆盖和独立评测范围仍按各数据集定义。

已有 prepared 和兼容 SQLite 索引时，统一 00_assets 可设 PHASE=verify 后从 01 开始；有选题则跳到 02，有采集则跳到 03，有完整 verified 则跳到 04。不重新下载和预处理已经完成的资源。只有 ZIP/语料、尚无项目索引时先补 prepare/index 中缺失的步骤。旧 HotpotQA 继续用原 32/42/43/44/45 和原路径，已 Judge 轨迹直接进入 45；不要求迁移到新 HotpotQA official_v1。两套 HotpotQA 的 03/04 也可显式填旧采集/verified 路径，共用同一来源校验。

NQ 的默认 SH 路径现为 `artifacts/benchmarks/nq/flashrag_v1`；这只是默认已有版本名，实际环境位于其他目录时同步修改 VERSION/BENCHMARK_DIR。缺 MuSiQue 关联题清单时只补 download-associations，不重做语料或索引；关联题仍在选题、采集和 SFT 阶段排除。已有选题/采集续跑沿用原 PROFILE，默认的新 wiki18 PROFILE 仅用于尚未建立的产物。

`CORPUS_CHUNK_WORDS=1024` 对官方长文按空白分词固定切段，0 保留全文。短文保持原文档 ID，长文 ID 追加切段大小/序号；切分不读取问题、答案或支持标签。`get_document` 返回索引中该段完整正文。`CORPUS_LIMIT=0` 处理全部资源，正数限制**输出段数**，仅供 smoke 并在清单标记子集；不减少下载量。MuSiQue 保持原候选段落，没有这两个参数。

没有默认可直接使用的官方 SQLite 索引仓库。导入需要 `index.sqlite` 和 `index.manifest.json`，索引格式、benchmark、语料 SHA256、段数和 TITLE_WEIGHT 均须匹配，不能直接填 FAISS/Lucene 文件。切分、语料来源或 TITLE_WEIGHT 变化后需要新 VERSION 和匹配索引。

### 共享 wiki 与本地资源

前四套 QA 保留 `CORPUS_SOURCE=wiki18_100w`：下载固定 FlashRAG 快照中的 `retrieval-corpus/wiki18_100w.zip`。这是所有数据集可共用的上游文件；保持原 100 词 passage 和 ID，忽略官方切分参数，CORPUS_REVISION 留空；CORPUS_PATH 可留空按统一下载模式处理，也可填下述独立下载脚本生成的完整 ZIP。各数据集的 prepared 和索引仍单独校验。新实验可用 `VERSION=wiki18_v1`，并同步修改 01–04、训练/评测的目录和 PROFILE。已有 `flashrag_v1` 继续配原索引使用，不在原目录切换语料。新建 NQ wiki18 环境另外保存段落连续分组和位置，启用前后各一段的读取窗口；旧环境不自动升级，迁移步骤见 [NQ 相邻段落读取](datasets/nq.md#100-词检索与相邻段落读取)。

`CORPUS_SOURCE=official` 时可设 `CORPUS_PATH=/绝对路径/资源` 导入官方格式文件，适合已有下载或网络受限环境。各文件按 SHA256 固定，本地导入始终标记为显式本地资源，不自动声明完整。NQ 支持官方格式 JSONL/JSONL.GZ/Parquet 目录，其他格式见各数据集说明。`CORPUS_REVISION` 仅用于 NQ 官方 Hub 快照，与问答 REVISION 独立；本地导入和其他官方 URL 资源留空。已有目录切换来源、revision 或本地路径须新 VERSION。

<a id="download-resume"></a>

### 共享 wiki 的加速与断点续传

入口：`scripts/data/sh/02_download_wiki18.sh`，在 Linux 项目根目录执行。它针对上述固定 FlashRAG commit 的 `wiki18_100w.zip`，固定字节数 `5130719280`、SHA256 `e5b987a0ce4f6c5fff788162f50c70d41f10fb7762daba507a96a3ad7bb956db`。已完成的 Hub 缓存会先校验并复用；未完成的 Xet 临时文件不导入。

```bash
# 可选：在当前 Conda 环境安装 aria2；已有 aria2c 则无需安装。
conda install -c conda-forge aria2
bash scripts/data/sh/02_download_wiki18.sh
# 连接中断、作业退出后，沿用相同 OUTPUT_DIR 重跑同一脚本。
```

| SH 字段 | 默认 / 含义 |
|---|---|
| OUTPUT_DIR | artifacts/cache/qa-evidence/wiki18_100w_bcafb8dd；使用持久目录，跨作业保持相同路径 |
| SA_DOWNLOAD_ENGINE | auto 优先 aria2c，多连接分段；无 aria2c 时用 curl 单连接；hub/xet/hf-transfer 走对应原生路径与 SDK 缓存 |
| SA_DOWNLOAD_CONNECTIONS | 8，aria2 的单文件连接数和分段数，范围 1..16；curl 忽略。受限或不稳定网络可降至 2–4 |
| SA_DOWNLOAD_ATTEMPTS | 5，外部 HTTP 网络失败尝试上限；重跑仍可使用保存的续传状态 |
| SA_DOWNLOAD_ENDPOINT | https://huggingface.co；可改为可访问的 HTTPS 镜像 origin，固定 commit/大小/SHA256 不变 |

aria2 并行下载保存 `.part` 与 `.part.aria2` 位图；curl 使用连续 `.part` 文件并通过 Range 接续。两者还保存 `.download.json` 身份与引擎记录，完成后检查大小和 SHA256，再发布最终 ZIP。中断后保留全部续传文件，auto 自动沿用原引擎；不能对未完成文件切换引擎，不能把 Xet 的稀疏/重建文件改名作为 curl 前缀。更换镜像可沿用同一版本文件的续传状态，最终哈希仍必须一致。服务端不支持 Range 时会失败，不会把整个响应错误拼接。

脚本使用原子目录锁防止多个作业同时写同一目标。正常失败/退出自动释放锁；kill -9 或节点掉线可能残留 `<ZIP>.download-lock/`，需检查其中 owner.json 的主机/PID并确认所有写入作业已停止，再移走该锁目录重试。不要自动删除未知锁或整个缓存。校验失败的文件保留供检查，先移到其他位置再重新下载。

成功后脚本打印 CORPUS_PATH。在各 QA 的 00_assets 中填写：

```bash
export SA_CORPUS_SOURCE=wiki18_100w
export SA_CORPUS_PATH=/绝对路径/wiki18_100w.zip
export SA_CORPUS_REVISION=''
export SA_VERSION=wiki18_v1
```

随后按 download-data→download-corpus→prepare→index 运行，download-corpus 只校验并登记该本地 ZIP，不再传输语料。全部 QA 可引用同一个 ZIP；各 benchmark 索引仍按各自身份构建。此本地导入只接受代码固定 commit 对应的完整文件，不接受重打包 ZIP。已存在的资源 manifest 指向其他路径时，使用新 VERSION 并同步后续选题/采集/训练/测试目录。

加速取决于服务端限流、集群出口与网络条件，不承诺固定倍率。aria2/curl 不需要 GPU，也不经过 hf-xet；00_assets 已通过统一下载配置默认使用 auto；需要 SDK 原生下载时显式设 SA_DOWNLOAD_ENGINE=hub 或 xet。原始 NQ 的 294 个分片不使用此专用入口。

共享 wiki 的 ZIP 按文件内容识别，支持 Hugging Face snapshots 软链接解析后没有 `.zip` 后缀的 `blobs/<hash>` 缓存。不要重命名 Hub blob 或修改 manifest 来补后缀。若旧代码在 prepare 报 UTF-8 解码错误，先更新代码，再检查原文件是否为有效 ZIP；有效时可保留下载资源、直接重跑 prepare。ZIP 不完整或校验值不符时再处理损坏文件，不使用 errors=ignore 跳过字节。

### 选题与关联保护

01_questions 在 LIMIT/shuffle 前保护全部 dev/test，去除 train 重复题；额外 PROTECTED_QUESTIONS 可提供其他基准 JSONL。SELECTION=original/shuffle，SEED 固定打乱，选题 LIMIT=0 全部。采集前复核所选记录确为当前快照的原 train 成员。索引只含标题/正文，不含答案、metadata、支持事实或分解。

NQ 额外排除 MuSiQue 官方 `dev_test_singlehop_questions_v1.0.json` 中的关联种子：使用固定镜像 commit 和 SHA256，文本按 NFKC、HTML 实体、大小写、标点和空白规范化；有原始 NQ ID 时同时按 ID 匹配。FlashRAG 的 train_0 等是合成 ID，预处理官方 NQ 页面时按规范化问题恢复 `original_nq_ids` 并传递到采集/SFT。共享 wiki 无法补充原始 ID，仍执行种子文本排除。这是公开清单与可恢复 ID 的保护，不是语义改写检测，也不推断 MuSiQue 分解步骤 ID 等于原始 NQ ID。

清单在 `raw/` 固定，NQ 新 prepared 额外保存 `associations.json` 和指纹；SFT 把完整保护规则嵌入 manifest，后续混合/训练不需联网。NQ 缺清单时选题/采集/SFT直接报错；NQ+MuSiQue 混合缺保护规则时也报错，包含零权重情形。升级旧数据的方法见 [NQ](datasets/nq.md#association) 与[混合训练](datasets/mixed.md#association)。

<a id="teacher"></a>

## 4. 教师采集与工具协议

五个 QA 的 02_collect 使用同一 TEACHER_SYSTEM、native API tools 和可选的 official / official-read 学生协议；教师请求只有系统/任务提示、当前问题及实际工具结果。search 固定 top-5、Qwen3-0.6B tokenizer 的 512-token 片段。开启读取时 get_document 返回完整正文。采集用 `SA_ALLOW_VISIT`，测试用 `SA_GENERATION__ALLOW_VISIT`。详见 [get_document 开关、默认值与目录示例](60_parameters.md#get-document)。答案和覆盖诊断只在本地保存，不能作为教师证据。

BrowseComp-Plus 另有 original、official、openseeker、qwen-native 等入口，见[专属文档](datasets/browsecomp-plus.md)。native teacher→文本学生与 qwen-native 浏览器不是同一协议：前者保留原生调用档案再转换为文本；后者保存结构化浏览器消息，训练/测试共用 Qwen 模板与长观测策略。

多调用约定：同一 assistant 轮可发多个独立调用，按顺序执行并等全部真实结果返回；依赖新结果的调用在下一轮发出。工具总预算按对象计数，超预算整批拒绝；一次 completion 仍只计一轮。原生工具 ID 保持配对，不把伪造观测、最终答案或金标准当作执行结果。

归档的 api_messages/api_responses/tool_executions 是原始教师历史；学生 messages 经共享转换器生成，转换结果不回写 API 历史，保留可复用请求前缀。official 原生教师要求 MAX_RECOVERABLE_TOOL_ERRORS=0；旧 text official 可显式启用格式错误反馈，但不能冒充 native 续收。

<a id="scheduling"></a>

## 5. 采集范围、预算与续收

| 参数 | 口径 |
|---|---|
| MAX_QUESTIONS | 0 全部，正数取题集顺序规范化去重后的前 N 题，失败重试不扩范围 |
| TARGET_COUNT | 当前范围累计可复用完整轨迹目标，包括正确和完整待检验，不包括已判错；不是新增量/最终正确数 |
| RETRY_FAILED | 是否重试历史失败/判错；false 也禁用本轮整题额外重试，正确及完整待检验题复用 |
| CANDIDATE_ORDER | failure-count 按累计采集失败+判错数升序，同数按入队顺序；original 按原顺序 |
| QUESTION_RETRIES / ATTEMPTS | 本次单题失败后额外完整 rollout 次数 / 同一次 HTTP 请求尝试次数 |
| MAX_TOKENS / MAX_TOTAL_TOKENS | 单轮/单题累计 completion 预算，含 reasoning，不含输入 |
| MAX_TURNS / MAX_HISTORY_CHARS | assistant 轮数 / 下一请求前的 JSON 历史字符上限，不静默裁历史 |
| WORKERS / PROGRESS_INTERVAL | 并发题数 / 心跳秒数，二者须为正 |

DeepSeek 采集在一次运行内共享一个 `httpx.Client`。最大连接数和最大空闲连接数均为 `WORKERS`，空闲连接保留至多 60 秒。每题独立缓存已追加消息的 JSON 字符数和请求编码，重试复用相同的请求字节。每轮仍发送完整历史，字符限制、教师输入和归档格式保持不变。长轨迹会额外占用一份已编码历史的内存。

原生 `official` / `official-read` 教师在支持并发的 SQLite 后端上，先校验整批工具调用和预算，再按原顺序将相邻的两个搜索、或两个不同且未命中缓存的文档读取并行处理。每题最多同时执行两项，所有题共享一个上限为 `max(2, WORKERS)` 的独立工具线程池。单项调用直接在题目线程执行。跨工具类型保留顺序，缓存、计数、检索记录和工具回复按调用顺序合并。并行调用的 `elapsed_seconds` 记录各自执行时间，不含线程池排队时间。首项失败时另一项可能已执行只读查询，其结果不会写入轨迹。

`official` / `official-read` 的 SQLite FTS5 采集使用每工作线程独立的只读连接，检索与文档读取不再共用工具锁；其他检索后端仍保护共享 ranker，snippet 分词在锁外执行。检索保留原 OR 分词、BM25 权重及同分 rowid 顺序：先只对 `(rowid, score)` 排序并在 SQL 中取 top-k，再读取 top-k 正文，避免对所有候选逐条关联正文表。无需重建现有索引。每题缓存最近 128 条已取得正文，单段 `get_document` 可以复用搜索结果；NQ 邻段读取仍使用索引中的显式窗口，不会把单段缓存当作完整窗口。

NQ 切换到 [DPR](datasets/nq.md#dpr) 时，检索和读取都使用 Wiki-DPR 的独立正文库。原 BM25 索引和邻段配置不变。

原生教师的新轨迹额外保存 `tool_timing` 累计值、`tool_timings` 逐调用值及 `api_seconds`，不加入教师消息或学生训练消息。`lock_wait_seconds` 是工具锁等待；`search_seconds` 是后端检索耗时，SQLite 进一步分为 `sql_rank_seconds`（FTS 评分、排序与同分处理）和 `document_fetch_seconds`（top-k 正文读取）；`document_read_seconds` 是未命中正文缓存的独立文档/邻段读取，缓存命中数见 `document_cache_hits`。这些字段相互包含，不能全部相加。心跳与 `progress.json` 的 `tool_timing` 累加本轮已完成工具批次；正在执行的调用尚未计入，失败调用的最终计时保存在失败轨迹。并发累计秒数可能超过墙钟时间。代码更新后沿用原 PROFILE 续收即可，运行记录自动归档代码 revision；旧轨迹没有这些计时字段。

同 PROFILE 可以调整当前题目范围并复用原轨迹，范围外记录保留但不计目标；模式、system、题库/语料、检索器或索引来源变化要新 PROFILE。代码与生成预算变化按实现允许的范围归档 revision，旧尝试不丢失。不要删除数据库以规避身份校验。

state.sqlite 持久保存尝试与失败计数；同一判分结果不重复记账，裁判未知不计作明确语义答错。旧库迁移先备份，旧计数可能只是可确认历史的下界。`scripts/tools/sh/87_collection_queue.sh` 用 APPLY_MIGRATION=false 在内存副本预览队列，确认后设 true 落库；正常续收也会自动迁移。87 的 TARGET_COUNT=0 读取历史目标，与采集要求正目标不同。

<a id="verification"></a>

## 6. 本地判分与 SFT 准备

02 完成后，启动本地裁判服务，编辑 03_judge 的 COLLECTION_DIR、URLS、MODEL。裁判模型名称必须匹配服务的 served-model-name，可用逗号分隔本机端点。每端点先校准，错误/截断/无法解析记未知。只有完整任务、SHA256 匹配的 verified.jsonl 可进入 04_prepare_sft。

04_prepare_sft 填写 INPUTS、MODELS、新 PROFILE、长度、SEED 及划分比例。完整长度先计量再过滤，不截断；默认 VAL_FRACTION/TEST_FRACTION 各 0.02，按原题哈希分组，和须<1。小样本可能无 validation/test；同题多次尝试不跨 split。这里的 validation/test 仍来自原 train。

预处理保存来源、错误桶、tokenizer 指纹、划分和冻结 isolation；对新 QA 重新核验选题成员与参考答案。OpenSeeker/Research 按原标签 Correct/Incorrect/any 筛选，不在预处理中重新判分。通用 22/23/26 二次筛选复用既有计长，新增 tokenizer 须重新准备；本地采集来源必须从 verified 重新运行专属 SFT 准备，不能绕过监督契约。

<a id="quality"></a>

## 7. 质量筛选与历史假设

NQ 的 [Trajectory Quality Filter](datasets/nq.md#trajectory-quality) 在 04_prepare_sft 按搜索、生成和引用指标筛选。它先于同题去重和错误桶抽样。默认只排除训练集中搜索超过 20 次的候选。关闭错误桶抽样不会关闭该过滤器；要复现旧版 NQ 流程，请将 `SA_TRAJECTORY_QUALITY_FILTER` 设为 `'{}'`。

ERROR_KEEP_RATIOS={}关闭桶抽样；非空时未列出的桶保留 0。桶支持 0、1 等整数、一个 K+尾桶及 unknown，桶不能重叠。每个 split 内保留 `floor(合格桶数量×比例)`，按 SHA256(SAMPLE_SEED:question_id)排序取样；这是桶内保留率，不是最终组成比例。

| ERROR_METRIC | 计数对象 |
|---|---|
| tool_recovery | 当前轨迹内真实工具恢复反馈，逐条重验 |
| incorrect_count | 当前尝试之前完整生成后被明确判错的次数 |
| collection_fail_count | 当前尝试前采集失败次数，可含预算/执行/服务失败 |
| failure_count | 上面两种历史失败之和，不能直接解释为语义难度 |

默认只对 train 抽样，SAMPLE_SEED 独立于划分 SEED。历史计数在采集/判分时冻结为 error_history，缺失保持 unknown，不默认为 0。RECOVERY_POLICY=exclude 排除恢复轨迹；mask 保留上下文，只屏蔽非法 assistant 轮正文与结束标记的监督，后续正确行为仍训练，并记录 mask-invalid-tool-calls-v1 契约。

例如在 SFT 脚本设置：

```bash
export SA_ERROR_METRIC=tool_recovery
export SA_ERROR_KEEP_RATIOS='{"0":1.0,"1":0.5,"2":0.2,"3+":0.0,"unknown":0.0}'
export SA_ERROR_SAMPLE_SPLITS='["train"]'
export SA_SAMPLE_SEED=42
export SA_RECOVERY_POLICY=mask
```

旧 unknown 若需按 0 兼容，显式使用 `scripts/tools/sh/89_assume_legacy_error_zero.sh`，填写 DATASET_DIR、PROFILE、REASON，在新副本记录假设和原/新指纹；不更改原数据库，不影响未来采集，也不改变原判分。需要重新抽样时仍从新的 verified 准备 SFT。

<a id="isolation"></a>

## 8. 混合与隔离检查

[混合训练](datasets/mixed.md)支持命名来源、零权重与无放回抽样。所有父来源的保护题集合都合并，零权重也参与；split 优先级 test→validation→train，保护先于长度/比例筛选。新 QA 训练前复核冻结保护集合和 MuSiQue 单跳关联规则，测试前核对训练指纹和完整目标题集；MuSiQue 评测还会复查实际 NQ 训练数据中的关联种子。

共享 Wikipedia 正文是检索环境的一部分，不把共享文档等同于题目划分泄漏；文本哈希保护也不保证基础模型预训练未见过公开题。BrowseComp-Plus 教师可能采自评测题本身，必须按所属文档单独排除训练重合。报告与产物检查见[70](70_artifacts.md)。
