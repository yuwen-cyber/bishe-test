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

- 读 `query_set.json` 中 12 条"结构化精确查询"：9 条形如「userXXX + 情绪」，3 条形如「某场景 + 情绪」。
- **真值必须用库内已回填的 `speaker_id` 实查**（`WHERE c.speaker_id IN (...)`），**禁止用 `(id-1)%20+1` 这类 id 公式推算**：已核实 DB 的插入顺序与数据集 `segment_id` 顺序不一致，数据集第 438 条是最先入库的（`segments.id=1`），此后 `db 2~438 = raw 1~437`、`db 439~700 = raw 439~700`。按公式算会在这 1 条上算错角色，进而把 q4 的真值算错。
- 9 条角色类：真值改为**全集** = `speakers=[userXXX] AND emotion=该情绪` 的全部片段。
  已知 q4（user020/愤怒）原真值 `[480, 520, 550]` 中 550 属于 user010，正确全集应为 `[60, 160, 480, 500, 520, 540]`（6 条）——**以脚本实算为准，不要硬编码**。
- 3 条场景类：DB 无 `scenario` 字段，继续沿用原真值并在报告里注明口径。
- 输出差异表（原真值 vs 新真值，标出新增/剔除）。
- 通过 HTTP 调 `/api/structured/search?speakers=...&emotions=...&limit=300` 逐条实测，算集合级 P/R/F1 与 P50/P95。
- 产物：`experiments\output\metrics_structured_speaker.csv`、`speaker_query_eval.md`（每条查询列出返回集合、真值集合、`完全一致` 布尔）。

### Step 8 口径与文档

- 若 12 条全部可判定，修改 `recompute_overall_metrics.py` 的口径说明：不再强制剔除这 12 条，改为"50 条全量可判定（其中 12 条结构化查询以'说话人/场景 + 情绪'的真值全集判定）"，并重跑 `metrics_overall_adjusted.csv`。
- 更新 `experiments\output\structured_eval.md` 与 `检索功能测试验收报告.md` 里"说话人维度缺失"的段落，改为"已支持 speaker 过滤；归属来自数据集原始文件的角色编号 user001~user020，为构造性角色归属，非真人被试"。

## 硬约束（违反任意一条即视为失败）

1. 不许改 2230 条数据的 id、向量、Milvus collection；本次只动 MySQL 的 `speaker_id`。
2. 不许从 `query_set.json` 的 `relevant_segment_ids` 反推 speaker 归属。
3. 不许把噪声段（701~2230）标成任何 user。
4. 不许在任何位置写"20 名被试"——这是 20 个角色编号。
5. 不传 `speakers` 时，四个检索接口的返回结果必须与改动前**完全一致**。
6. 不改前端页面。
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
