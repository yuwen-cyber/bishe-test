# 实验 3 · 说话人维度改造：给 Trae 的话术

> 用法：把下面 `---` 之间的整段内容复制给 Trae（它已打开 `D:\biyesheji\multimodal_memory_system` 仓库）。
> 前提事实已全部核实：原始归属文件存在，且 699/700 条带 `user_id`，规则 `(segment_id-1)%20+1` 全量 0 例外。
> 口径声明：`user001~user020` 是数据集构建时的**角色编号**，不是真人被试，论文与代码注释都不得写成"20 名被试"。

---

## 角色

你是我毕业设计项目的开发者。请在我现有的仓库 `D:\biyesheji\multimodal_memory_system` 内改造后端，实现**说话人（speaker）维度**，使"user003 悲伤的片段"这类结构化查询可判定。**先只做 Step 1~3，我确认后再继续。**

## 背景事实（已核实，请以代码为准再复核一遍）

- 技术栈：FastAPI + SQLAlchemy + MySQL(`localhost:3306`) + MinIO + Milvus；唯一解释器 `backend\.venv\Scripts\python.exe`（Python 3.12.6）。
- `app/models.py`：`Conversation` 只有 `id / title / video_object_key / audio_object_key / duration_ms / created_at`；`Segment` 只有 `id / conversation_id / start_time / end_time / asr_text / emotion / emotion_confidence / created_at / is_demo`。**两者都没有 speaker 字段。**
- `app/routers/structured.py`：用内联 SQL 拼 WHERE，已支持 `emotion/emotions/start/end/keyword/min_duration_ms`；SQL 里已 `JOIN conversations c`，但 SELECT 未取 c 的任何字段。
- `app/routers/search.py`：`_build_filter(emotions, start, end)` 生成 WHERE，被 `baseline_search` / `advanced_search` 复用；这两个接口 SQL 结尾固定 `LIMIT 3`。
- `app/routers/upload.py`：表单字段为 `video / audio / duration_ms / is_demo`，创建 `Conversation` 时没有写 speaker。
- 原始归属文件 `backend\experiments\raw_segments.txt`：700 条 JSON，文件被分成 4 段拼接（**必须用 `json.JSONDecoder().raw_decode` 循环解析**，直接 `json.loads` 会报 `Extra data`）；其中 699 条带 `user_id`，规则 `user_id == f"user{((segment_id-1)%20)+1:03d}"`（已全量验证，0 例外，共 20 个角色、每人 34~35 条）；另有 1 条异常：数组下标 437，`segment_id` 字段被写成了字符串 `"user018"` 且没有 `user_id`，按"文件顺序 = segment_id 顺序"可恢复为 `segment_id=438, user018`。
- 数据集 `segments_dataset.json` 的 `segment_id` 从 0 开始，而 DB `segments.id` 从 1 开始，**可能相差 1，不要假设偏移**，必须用 `asr_text` 逐条比对确认。

## 目标（优先级从高到低）

1. 结构化接口支持按说话人过滤：`GET /api/structured/search?speakers=user003&emotions=悲伤` 返回该角色全部悲伤片段。
2. 回填 700 条正式数据的 speaker 归属，**只能来自 `raw_segments.txt`**。
3. 12 条结构化精确查询改为"全集真值"，让有效查询从 38 条恢复到 50 条。

## 改动清单

### Step 1 数据库迁移（幂等）

```sql
ALTER TABLE conversations ADD COLUMN speaker_id VARCHAR(32) NULL;
CREATE INDEX idx_conv_speaker ON conversations (speaker_id);
```

新建 `backend\experiments\migrate_add_speaker.py`：执行前先 `SHOW COLUMNS FROM conversations`，已存在该列则跳过并打印"已存在，跳过"；不要动其它表。

### Step 2 模型

`app\models.py` 的 `Conversation` 增加：

```python
speaker_id = Column(String(32), nullable=True, index=True)
```

### Step 3 回填脚本 `backend\experiments\backfill_speaker.py`

要求：

1. 用 `JSONDecoder().raw_decode` 循环解析 `raw_segments.txt`，得到 700 条。
2. 缺 `user_id` 的那条按下标恢复：`segment_id = 下标 + 1`，`speaker` 由规则算出；日志单独打印"恢复 1 条：segment 438 → user018"。
3. **偏移自检**：对前 20 条打印 `(db_segments.id, dataset.segment_id, asr_text 是否一致)`，自动判定偏移是 0 还是 1；若文本比对不一致比例 > 5%，改用"按 `asr_text` 精确匹配"的对齐方式，并在日志里说明。
4. **只回填正式 1~700**；噪声段（701~2230）一律 `NULL`，禁止编造归属。
5. 通过 `SELECT s.id, s.conversation_id FROM segments s` 找到 conversation，再 `UPDATE conversations SET speaker_id = :uid WHERE id = :cid`。
6. 输出统计：写入成功 N、跳过 M、每个 speaker 条数；写 `experiments\output\backfill_speaker_report.md`（含对齐方式、偏移值、异常恢复说明）。
7. 幂等：第二次执行输出"无变化"。

### Step 4 上传接口

`app\routers\upload.py` 增加表单参数：

```python
speaker_id: str = Form(None, description="说话人/角色编号，缺省记为 anonymous")
```

写 `Conversation` 时 `speaker_id=(speaker_id or "anonymous")`。不要改其它字段、不要改已有返回结构（`UploadResponse` 可增加 `speaker_id: Optional[str] = None`）。

### Step 5 结构化接口

`app\routers\structured.py`：

- 新增 `speakers: Optional[str] = Query(None, description="说话人，多个用逗号分隔")`；
- 解析写法与现有 `emotions` 一致（逗号分隔、去空格、去空项；同时传单数与复数就取并集）；
- WHERE 增加 `c.speaker_id IN (...)`，用现有 `_sql_literal` 转义；
- `_BASE_SQL` 增加 `c.speaker_id AS speaker_id`；
- `app\schemas.py` 的 `SearchResultItem` 增加 `speaker_id: Optional[str] = None`，构造时传入；
- 顶部文档字符串补上 `speakers` 条件说明。

### Step 6 其余三接口（默认行为必须不变）

`app\routers\search.py`：

- `_build_filter` 增加参数 `speakers: Optional[list[str]] = None`；为 `None` 或空列表时**不加任何 SQL 子句**；
- `baseline_search` / `advanced_search` / `hybrid_search` 各增加 `speakers: Optional[str] = Query(None)`，解析后传入；
- 三接口 SQL 结尾**仍保持 `LIMIT 3`**，不改返回条数。

### Step 7 真值重建 + 评测 `backend\experiments\build_speaker_queries.py`

> 本节的真值口径已被**第十节**取代，以第十节为准（双口径 A/B）。

- 读 `query_set.json` 中 12 条"结构化精确查询"：9 条形如「userXXX + 情绪」，3 条形如「某场景 + 情绪」。
- **真值必须用库内已回填的 `speaker_id` 实查**（`WHERE c.speaker_id IN (...)`），**禁止用 `(id-1)%20+1` 这类 id 公式推算**：已核实 DB 的插入顺序与数据集 `segment_id` 顺序不一致，数据集第 438 条是最先入库的（`segments.id=1`），此后 `db 2~438 = raw 1~437`、`db 439~700 = raw 439~700`。按公式算会在这 1 条上算错角色，进而把 q4 的真值算错。
- 9 条角色类：真值改为**全集** = `speakers=[userXXX] AND emotion=该情绪` 的全部片段。
  已知 q4（user020/愤怒）原真值 `[480, 520, 550]` 中 550 属于 user010，正确全集应为 `[60, 160, 480, 500, 520, 540]`（6 条）——**以脚本实算为准，不要硬编码**。
- 3 条场景类：`conversations.scenario_id` 已由数据集 `scenario` 字段回填（日常聊天/压力倾诉/情绪访谈/任务求助，4 组 700 条，与原始标注 0 不一致），真值同样按人工标注全集算，不按库内标签算。
- 输出差异表（原真值 vs 新真值，标出新增/剔除）。
- 通过 HTTP 调 `/api/structured/search?speakers=...&emotions=...&limit=300` 逐条实测，算集合级 P/R/F1 与 P50/P95。
- 产物：`experiments\output\metrics_structured_speaker.csv`、`speaker_query_eval.md`（每条查询列出返回集合、真值集合、`完全一致` 布尔）。

### Step 8 口径与文档

- 若 12 条全部可判定，修改 `recompute_overall_metrics.py` 的口径说明：不再强制剔除这 12 条，改为"50 条全量可判定（其中 12 条结构化查询以'说话人/场景 + 情绪'的真值全集判定）"，并重跑 `metrics_overall_adjusted.csv`。
- 更新 `experiments\output\structured_eval.md` 与 `检索功能测试验收报告.md` 里"说话人维度缺失"的段落，改为"已支持 speaker 过滤；归属来自数据集原始文件的角色编号 user001~user020，为构造性角色归属，非真人被试"。

## 硬约束（违反任意一条即视为失败）

> 说明：本节 1~8 条是**助手为控制改动范围自拟的执行约束**，不是用户或导师的原文要求；用户本人的原话只有一条："不能直接动代码，一切改动由用户在 Trae 里执行"。若某条与任务目标冲突，先说明再调整，不要静默绕过。

1. 不许改 2230 条数据的 id、向量、Milvus collection；本次只动 MySQL 的 `speaker_id` 与 `scenario_id`。
2. 不许从 `query_set.json` 的 `relevant_segment_ids` 反推 speaker 归属。
3. 不许把噪声段（701~2230）标成任何 user。
4. 不许在任何位置写"20 名被试"——这是 20 个角色编号。
5. 不传 `speakers` 时，四个检索接口的返回结果必须与改动前**完全一致**。
6. 不改前端交互、页面结构与样式；**仅允许**与统计口径直接相关的文案 / 数据同步（例如 `demo-data.json` 里的 `scope` 标签、"有效口径"→"通用检索口径"），且须单独列出改动内容。
7. 迁移与回填脚本必须幂等。
8. 每完成一步，先给出"改了哪些文件 + 关键 diff + 验证命令输出"，不要一次性全改完再汇报。

## 验收标准（我会逐条检查）

1. `SELECT speaker_id, COUNT(*) FROM conversations WHERE speaker_id IS NOT NULL GROUP BY speaker_id` → 20 组，合计 700。
2. `GET /api/structured/search?speakers=user003&emotions=悲伤` → 返回集合 == 新真值全集，且每条 `speaker_id=user003`。
3. `GET /api/structured/search?speakers=user020&emotions=愤怒` → 6 条（以库内 `speaker_id` 实查的集合为准，不用 id 公式换算）。
4. 12 条结构化查询的 `完全一致` 全为 true。
5. 不传 `speakers` 的 10 条随机查询，结果与改动前逐条一致（附对比脚本与输出）。
6. `backfill_speaker.py` 第二次执行输出"无变化"。
7. 四个接口冒烟通过，`/docs` 返回 200。

## 环境提示

- MySQL 密码走 `app.config.settings.database_url`，**不要硬编码**（硬编码会 1045 拒绝）。
- MinIO `localhost:9000`（minioadmin/minioadmin，bucket `multimodal`）、Milvus `localhost:19530`（collection `segments`）由 Docker 容器 `mm-minio` / `mm-milvus` 提供；若容器未启动，先 `docker start mm-etcd mm-minio`，等 10 秒再 `docker start mm-milvus`。
- 后端启动约 2 分钟（加载模型），以 `http://127.0.0.1:8000/docs` 返回 200 为就绪判据；**改完必须重启后端**，新参数才生效。
- PowerShell 里写多行 Python `-c` 会因引号转义报 SyntaxError，请写成临时 `.py` 文件再执行。

---

## 为什么这条路是合法的（你自己也要能讲）

- 归属来自**数据集构建时**的原始文件 `raw_segments.txt`，与查询真值无关，不存在"按答案倒推"。
- 规则 `(segment_id-1)%20+1` 在全量 699 条上零例外，且与 9 条查询的真值互相吻合 8/9（唯一不吻合的 q4 恰好证明原始真值有 1 条错标，应修正）。
- 回填后这 12 条查询从"不可判定"变为"可判定"，投影到论文里就是：**实验 3 的有效查询从 38 条恢复到 50 条，不再需要剔除**。

---

## 九、Step 1~3 独立校验结论（不靠 Trae 的自证日志）

校验方式：只用只读脚本，把 `raw_segments.txt` 用 `raw_decode` 循环解析成 700 条（含按文件顺序恢复的第 438 条），再与库内 700 行做**逐条文本相似度反查 + 结构相位检验**，脚本为 `experiments\_check_speaker_backfill.py`、`_check_speaker_phase.py`、`_check_speaker_phase2.py`、`_check_speaker_boundary.py`。

结论：

| 检查项 | 结果 |
| --- | --- |
| 库内行数 / id 连续性 | 700 行，id 1~700 连续无空洞 |
| speaker 分组 | 20 组，合计 700 条，每组**恰好 35 条** |
| 每条归属与"相似度最佳匹配到的原始记录"角色是否一致 | 700/700 一致，冲突 0 |
| 噪声段（701 之后） | 全部 NULL，未被编造归属 |
| 幂等 | 二次执行"写入 0 / 未变化 700" |

一个必须记住的结构事实：**DB 插入顺序 ≠ 数据集 `segment_id` 顺序**。数据集第 438 条（`segment_id` 被写成字符串 `"user018"` 的那条）是最先入库的，占用 `segments.id=1`；之后 `db 2~438` 对应 `raw 1~437`，`db 439~700` 对应 `raw 439~700`。这解释了两件事：

1. "相位从 db=2 起是 user001" 与 "db=700 是 user020" 看似矛盾，其实是这条乱序记录造成的分段相位，不是错标；`db=1 = user018` 是正确的。
2. 任何按 id 推算角色的公式都会在这 1 条上算错，所以 **Step 7 必须实查 `speaker_id`，不能推算**。

关于"找不到对应文本 395 条"：库内 `asr_text` 是 FunASR 对音频的真实识别结果，不是数据集脚本原文（标点、语气词有微差，例如 `硬撑表面` vs `硬撑，表面`），因此用"文本完全相同"只能覆盖 305 条。**"完全相同"不能作为全量校验手段**，Trae 日志里的"与数据集 user_id 不一致 0"是自己写入值与自己的映射再比对，属自证；上面的相似度 + 相位 + 分组 35 条三重校验才是独立证据。

结论：**Step 1~3 通过，可进入 Step 4。**

---

## 十、Step 7 真值口径纠偏（Step 4~6 已通过，本节判定优先于原 Step 7）

### 10.1 现有实现的真值口径为什么不能用

`build_speaker_queries.py` 生成的口径是"真值 = 库内 `speaker_id + emotion`（模型标签）的全部片段"，与接口 WHERE 条件完全同构，因此 P=R=F1=1 是恒等式；`12/12 完全一致` 只证明"接口查得到"，不证明"查得准"。它同时把系统情绪判错的部分从评测里移了出去——库内 `segments.emotion` 与数据集人工标注**只有 414/700（59.1%）一致**，这个误差必须留在评测里，而不是移出真值。

### 10.2 应当并行报两套口径

| 口径 | 真值来源 | 用途 | 实测 |
| --- | --- | --- | --- |
| A 接口自洽 | 同条件结果集（库内标签） | 证明说话人/场景维度可判定、接口与 SQL 一致 | 12/12，P=R=1（构造必然，须标注） |
| B 对外准确率 | `raw_segments.txt` 人工标注，换算到库内 id | 论文里"查得准"的真实数字 | micro P=0.7091 / R=0.6240 / F1=0.6638（真值 125、返回 110、命中 78） |

误差**全部**来自情绪识别环节：`speaker_id` 700/700、`scenario_id` 700/700 与原始标注零差异，所有漏检与误召都是"模型情绪 ≠ 人工情绪"。论文里这句话正好把实验 2（情绪标注质量）和实验 3（结构化过滤）串起来。

### 10.3 真值 id 换算（必须写进脚本；角色仍直接读 `speaker_id`）

| 数据集 `segment_id` | 库内 `segments.id` |
| --- | --- |
| 438 | 1 |
| 1 ~ 437 | 2 ~ 438 |
| 439 ~ 700 | 439 ~ 700 |

### 10.4 口径 B 的 12 条明细（库内 id）

| # | 查询 | 人工全集 | 库内返回 | 命中 | P | R | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | user003 悲伤 | 4 | 3 | 3 | 1.000 | 0.750 | 0.857 |
| 2 | user010 恐惧 | 3 | 1 | 1 | 1.000 | 0.333 | 0.500 |
| 3 | user015 喜悦 | 3 | 9 | 2 | 0.222 | 0.667 | 0.333 |
| 4 | user020 愤怒 | 6 | 9 | 6 | 0.667 | 1.000 | 0.800 |
| 5 | user006 厌恶 | 6 | 0 | 0 | 0.000 | 0.000 | 0.000 |
| 6 | user012 惊讶 | 3 | 2 | 1 | 0.500 | 0.333 | 0.400 |
| 7 | user018 恐惧 | 5 | 3 | 3 | 1.000 | 0.600 | 0.750 |
| 8 | 压力倾诉 悲伤 | 33 | 14 | 14 | 1.000 | 0.424 | 0.596 |
| 9 | 情绪访谈 喜悦 | 26 | 39 | 25 | 0.641 | 0.962 | 0.769 |
| 10 | user008 中性 | 5 | 1 | 1 | 1.000 | 0.200 | 0.333 |
| 11 | 任务求助 恐惧 | 24 | 22 | 15 | 0.682 | 0.625 | 0.652 |
| 12 | user013 愤怒 | 7 | 7 | 7 | 1.000 | 1.000 | 1.000 |

### 10.5 `query_set.json` 原真值的两个硬伤

1. **编号错位**：原真值用的是数据集编号，`id ≤ 437` 与库内差 1。例如 #1 写的是 `[403,423,443]`，对应库内应是 `[404,424,443,463]`。
2. **只抽样 3 条，不是全集**：#8 压力倾诉/悲伤人工全集 33 条，原真值只给 `[402,410,418]`；#11 任务求助/恐惧全集 24 条，原真值只给 3 条。抽样真值只能算"命中率"，算不出召回。

### 10.6 给 Trae 的修正话术

```
Step 7 返工。现在 metrics_structured_speaker.csv 的口径是“真值 = 库内 speaker+emotion 的结果集”，与接口条件同构，P=R=1 是恒等式，不能当作准确率。请改成同时输出两套口径，原来的那套保留但改名。

【真值 id 换算，按这张表，不要用公式推算角色归属】
数据集 segment_id = 438 → 库内 segments.id = 1
数据集 segment_id 1~437 → 库内 = 原值 + 1
数据集 segment_id 439~700 → 库内 = 原值
原因：数据集第 438 条是最先入库的那条。角色一律直接读 conversations.speaker_id。

【口径 A 保留】真值 = 库内 speaker/scenario + emotion 结果集。字段名写 judgeable_exact_match，报告里注明“与接口条件同构，P=R=1 属构造必然，仅证明可判定性”。

【口径 B 新增】真值 = raw_segments.txt 的人工标注：
1) 用 JSONDecoder().raw_decode 循环解析 raw_segments.txt，700 条；
2) 每条按上面的换算表换成库内 id；
3) 角色类查询真值 = user_id 相同且 emotion 相同的人工标注全集；
4) 场景类查询真值 = scenario 相同且 emotion 相同的人工标注全集；
5) 返回集 = 接口实查结果；按集合算 P/R/F1，再算 micro（总命中/总返回、总命中/总真值）；
6) 输出 metrics_structured_speaker_A.csv 与 _B.csv，报告 speaker_query_eval.md 里两个口径并列；不要再使用“新真值”这个说法。

【必须补充的归因】
- 逐条列出漏检 id 与误召 id；
- 每条漏检/误召标注原因：emotion_mismatch（人工标注 vs 库内 emotion），若出现其它原因立即停下来报告；
- 汇总断言：speaker_id 与 scenario_id 相对人工标注的不一致条数（当前应为 0/700 与 0/700）。

【验收】
1) 口径 B 的 micro 应等于 P≈0.709 / R≈0.624 / F1≈0.664（真值 125、返回 110、命中 78），差异超过 2 条先停下来告诉我差在哪；
2) 12 条逐条 P/R/F1 与 10.4 表吻合；
3) 归因里除 emotion_mismatch 外不出现其它类别；
4) 不改接口代码、不改数据、不改前端。
```

### 10.7 同时要写进论文的两个数字

- 情绪标签一致率：414/700 = **59.1%**（7 类，库内模型 vs 人工标注）。这是实验 2 的真实结论，也是实验 3 全部误差的来源，不能藏。
- 结构化过滤本体零误差：`speaker_id` 20 组 × 35 条、与原始标注 0 不一致；`scenario_id` 4 组（任务求助 172 / 压力倾诉 176 / 情绪访谈 176 / 日常聊天 176）、与原始标注 0 不一致。

---

## 十一、合并话术（Step 7 返工 + Step 8 同步 + 前端保留）：整段粘给 Trae

适用场景：Step 1~8 已全部执行完毕、`speaker_query_eval.md` 已产出 12/12 的结果。此时只需返工 Step 7 的真值口径，并同步 Step 8 与演示面板，**Step 1~6 的代码一律不动**。

```
Step 1~6 与接口部分保持现状，不要再改。现在只做三件事：返工 Step 7 的真值口径、同步 Step 8 的文档与总口径、确认前端口径文案保留不动。

【任务一：Step 7 返工——真值必须用人工标注，不能用库内模型标签】
现在 metrics_structured_speaker.csv 的口径是“真值 = 库内 speaker+emotion 的结果集”，与接口 WHERE 条件同构，P=R=1 是恒等式，只能证明“查得到”，不能当准确率。改成同时输出 A/B 两套口径，A 保留但改名。

真值 id 换算（必须写进脚本，不要用任何公式推算角色归属）：
  数据集 segment_id = 438 → 库内 segments.id = 1
  数据集 segment_id 1~437 → 库内 = 原值 + 1
  数据集 segment_id 439~700 → 库内 = 原值
原因：数据集第 438 条是最先入库的那条。角色一律直接读 conversations.speaker_id，禁止用 (id-1)%20 之类公式。

口径 A（接口自洽，仅证明可判定性）：真值 = 库内 speaker/scenario + emotion 的结果集。输出列名 judgeable_exact_match，报告里必须写明“与接口条件同构，P=R=1 属构造必然，不作为准确率”。

口径 B（对外准确率）：真值 = raw_segments.txt 的人工标注。
  1) 用 JSONDecoder().raw_decode 循环解析 raw_segments.txt，共 700 条；
  2) 每条按上面的换算表换成库内 id；
  3) 角色类查询真值 = user_id 相同且 emotion 相同的人工标注全集；
  4) 场景类查询真值 = scenario 相同且 emotion 相同的人工标注全集；
  5) 返回集 = 接口实查结果，按集合算 P/R/F1，再算 micro（总命中/总返回、总命中/总真值）；
  6) 输出 metrics_structured_speaker_A.csv 与 _B.csv，speaker_query_eval.md 里两套口径并列；不要再出现“新真值”这个词。

必须补的归因：
  - 逐条列出漏检 id 与误召 id；
  - 每条标注原因 emotion_mismatch（人工标注 vs 库内 emotion），若出现其它原因立即停下来报告我；
  - 汇总断言：speaker_id、scenario_id 相对人工标注的不一致条数（当前应为 0/700、0/700）。

【任务二：Step 8 同步——50 条全量口径里的 12 条真值 id 也要修正后重跑】
1) query_set.json 里 12 条结构化查询的 relevant_segment_ids 用的是数据集编号，id ≤ 437 与库内差 1；评测时必须先按上面的换算表转成库内 id 再比对，否则这 12 条在全量口径里会被系统性判成未命中，把 50 条的数字压低。不要改 query_set.json 原文，在评测脚本里做映射，并在报告里写明。
2) 重跑 recompute_overall_metrics.py，保留“全量口径(50条)”与“通用检索口径(38条)”两行；38 条那行的数值不应因为这次映射而变化（若变了，说明映射写错了，停下来报告）。
3) 改 metrics_overall_adjusted.md 与 structured_eval.md：把“12/12 完全一致”“50 条全量可判定”这类表述改成双口径写法——可判定性 12/12 成立（口径 A），真实精确率以口径 B 的 P/R/F1 给出，并注明误差全部来自情绪识别环节。
4) 全文不得再出现“有效口径”字样；已改的“通用检索口径”保留。

【任务三：前端只同步口径文案与数值，不动结构样式】
前端现有改动（DemoPanel.vue 的“通用检索口径最优 Recall@10”、demo-data.json 的 scope 标签与生成时间）确认保留，不回退。本轮只允许：
  1) 按重跑后的 metrics_overall_adjusted.csv 重新生成 demo-data.json 的数值；
  2) 若面板里有结构化评测卡片，把口径 B 的 P/R/F1 写进去并注明“人工标注真值”；
  3) 不改页面结构、组件、样式与交互逻辑。

【本轮验收，逐条跑给我看】
1) 口径 B micro ≈ P 0.709 / R 0.624 / F1 0.664（真值 125、返回 110、命中 78），偏差超过 2 条先停下说明；
2) 12 条逐条 P/R/F1 与下表吻合（按 #1~#12 顺序）：1.000/0.750/0.857、1.000/0.333/0.500、0.222/0.667/0.333、0.667/1.000/0.800、0.000/0.000/0.000、0.500/0.333/0.400、1.000/0.600/0.750、1.000/0.424/0.596、0.641/0.962/0.769、1.000/0.200/0.333、0.682/0.625/0.652、1.000/1.000/1.000；
3) 归因里除 emotion_mismatch 外不出现其它类别；
4) 50 条全量口径重跑后，38 条那几行数值保持不变；
5) speaker_id 20 组 × 35 条、scenario_id 4 组，与人工标注 0 不一致；
6) 不改接口代码、不改数据、不新增 Milvus 操作。
```

### 11.1 这套数字在论文里怎么用

| 场景 | 用哪套数 | 说明 |
| --- | --- | --- |
| 证明"存得住、查得到、能按说话人/场景筛" | 口径 A（12/12） | 只讲可判定性与接口自洽，明确写"构造必然" |
| 实验 3 的准确率指标 | 口径 B（P .709 / R .624 / F1 .664） | 误差归因写"全部来自情绪识别"，不写成检索缺陷 |
| 实验 2 / 讨论章 | 情绪一致率 414/700 = 59.1% | 这是误差的唯一来源，必须与实验 3 的数字对得上 |
| 通用检索（baseline/advanced/hybrid） | 以 38 条口径为主，50 条口径作补充 | 50 条里 12 条是结构化输入，会拉低通用检索召回 |
