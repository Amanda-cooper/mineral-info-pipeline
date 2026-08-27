# 矿业新闻 + 政策 + 价格 三源聚合管线 — 设计说明

日期：2026-08-27
状态：已确认（方案 A）

## 1. 目标

从 3 类数据源采集数据，清洗、去重后写入向量库，提供 `/query` 自然语言查询 REST 接口，
并带一套可自动评估（recall@5 + answer faithfulness）的评测集。

交付物：
- `pipeline/` — 采集 + 清洗 + 去重 + 入库
- `serve/` — FastAPI `/query` 接口
- `eval/` — 20 条 ground truth Q&A + 自动评估
- `DATA_NOTES.md` — schema、字段、主键、去重策略

## 2. 关键约束（用户已确认，不可回退）

1. **只写真实爬虫，不造假数据。** 登录墙/频控源（LME、SHFE、上海钢联）采不到就采不到，
   管线需优雅降级并如实记录，**绝不用合成数据补足条数**。
2. **本地嵌入 + Claude API 生成/评判。** 嵌入用本地多语模型 `BAAI/bge-m3`（sentence-transformers）；
   答案生成与 faithfulness 评判用 Claude API（`ANTHROPIC_API_KEY`）。
3. **向量库用 ChromaDB 嵌入式**（持久化到本地目录，零外部服务）。
4. 目标条数是**尽力而为**：新闻源 30 天 200 条可行；政策/价格源受限于公开可得性，
   采多少算多少，`DATA_NOTES.md` 与运行报告如实记录。

### 硬性约束（不可违反）

1. **禁止生成模拟/伪造数据填充条数** —— 任何情况下不得用合成/假数据补足条数。
2. **ChromaDB 元数据不支持嵌套 dict/list**：`meta` 字段必须 `json.dumps` 序列化为字符串后存入 metadata，读取时 `json.loads` 还原；仅标量字段（str/int/float/bool）才直存。
3. **content-hash 去重仅对 `news` 源开启**；`policy`、`price` 源关闭 content-hash 去重，仅做主键去重。
4. **单元测试禁止真实网络请求**：只读 `tests/fixtures/` 本地样本；采集（requests/feedparser）与嵌入（模型下载）在单测中一律 mock/stub。

## 3. 非目标（Non-goals）

- 不实现登录/验证码自动破解、不绕过付费墙、不做高并发分布式采集。
- 不引入 Docker / 外部向量库服务。
- 不实现增量调度（cron / airflow）；只提供可重复执行的一次性 CLI（幂等，可手动重跑）。

## 4. 架构与目录

```
mineral-info-pipeline/
├── pyproject.toml
├── README.md
├── DATA_NOTES.md
├── .gitignore
├── pipeline/
│   ├── __init__.py
│   ├── config.py           # 源 URL、时间窗(默认30天)、UA、频控、重试/退避、代理占位
│   ├── models.py           # Document / RawItem dataclass + schema 常量
│   ├── sources/
│   │   ├── __init__.py     # 注册表：SOURCE_TYPE -> adapter 类
│   │   ├── base.py         # BaseSource 抽象基类 + fetch() 契约
│   │   ├── mining_news.py  # mining.com RSS + 全文爬取
│   │   ├── policy.py       # DISR Critical Minerals + 中国稀土集团
│   │   └── prices.py       # LME / SHFE / 上海钢联
│   ├── clean.py            # 结构化抽取、字段规范化/校验
│   ├── dedupe.py           # 主键去重 + content-hash 近邻去重
│   ├── embed.py            # bge-m3 本地嵌入（懒加载，缓存模型）
│   ├── store.py            # ChromaDB 读写封装
│   └── run.py              # CLI 编排：采集→清洗→去重→入库，输出 pipeline_report.json
├── serve/
│   ├── __init__.py
│   ├── main.py             # FastAPI app，POST /query
│   └── rag.py              # 检索→组装上下文→Claude 生成（无 key 降级纯检索）
├── eval/
│   ├── ground_truth.json   # 20 条 Q&A
│   ├── run_eval.py         # 计算 recall@5 + faithfulness，输出报告
│   └── judge.py            # Claude faithfulness 评判器
└── tests/
    ├── fixtures/           # 固定 RSS/HTML/JSON 样本
    ├── test_sources.py
    ├── test_clean.py
    └── test_dedupe.py
```

数据流：`sources/*.py` → `RawItem` → `clean.py` → `Document` → `dedupe.py` → `embed.py` → `store.py`。
每个源独立跑，单源失败不中断整体，结果记入报告。

## 5. 数据模型

统一记录 `Document`（dataclass / pydantic）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 主键，`<source_type>:<stable_key>`（见下） |
| `source_type` | str | `news` / `policy` / `price` |
| `source` | str | 具体来源：`mining.com` / `disr` / `china_rare_earth` / `lme` / `shfe` / `mysteel` |
| `title` | str | 标题 / 摘要行 |
| `content` | str | 正文或结构化描述（做向量的主字段） |
| `published_at` | str | ISO8601 日期/时间，价格源精确到交易日 |
| `url` | str | 原文链接（可空） |
| `lang` | str | `zh` / `en` |
| `meta` | dict | 结构化抽取字段（见下） |

`meta` 按源类型：
- `news`：`companies`（提及公司）、`commodities`（大宗商品）、`regions`（地区）
- `policy`：`country`（国家/地区）、`topic`（主题，如 critical_minerals/rare_earth/export）、`effective_date`（生效日期，可空）
- `price`：`commodity`（金属）、`unit`（单位，如 USD/t）、`value`（数值）、`change`（涨跌，可空）

**主键规则（stable_key）：**
- `news`：`sha256(url)` 前 16 位（无 url 时用 `sha256(title+published_at)`）
- `policy`：`sha256(url)` 前 16 位
- `price`：`<source>:<commodity>:<YYYY-MM-DD>`（同金属同交易日唯一）

## 6. 采集策略

统一约束：`requests.Session`，模拟浏览器 UA，限速（源级最小间隔）、重试+指数退避、
超时。所有网络/解析异常捕获并记录，不向上抛使管线中断。

| 源 | 入口 | 解析 | 预期 |
|---|---|---|---|
| mining.com 新闻 | RSS `https://www.mining.com/feed/`（feedparser） | 逐条爬正文（BeautifulSoup），抽公司/商品/地区 | ✅ 200 条可行 |
| DISR 政策 | 公开 HTML（Critical Minerals Strategy 页面列表） | BeautifulSoup，抽国家/主题/生效日期 | ⚠️ 公开可得，量少 |
| 中国稀土集团 | 官网新闻/公告页 | BeautifulSoup | ⚠️ 反爬中等，量少 |
| LME | 公开报价页（铜/锌/镍） | HTML/JSON 解析 | ⚠️ 部分需登录 |
| SHFE | 公开结算价（锂/碳酸锂） | HTML 解析 | ⚠️ 频控 |
| 上海钢联 | 铁矿石指数页 | HTML 解析，登录态占位 cookie 注入 | ⚠️ 大概率登录墙 |

**登录墙约定**：价格源在 `config.py` 提供 `AUTH_COOKIES` / `HEADERS` 占位注入点（用户可填真实
登录态），默认空。运行时对 401/403/登录跳转判为「该源本次不可得」，记录后跳过。

**时间窗**：默认近 30 天（`config.py` 可配），按 `published_at` 过滤。

## 7. 清洗 / 去重 / 入库

- **清洗**：HTML 转纯文本（去 script/style/nav）、空白规范化、`published_at` 统一 ISO8601、
  字段非空校验、`lang` 判定、`meta` 结构化抽取（按源类型）。
- **去重**：
  - `news` 源：主键 `id` 去重 + content-hash 近邻去重（`sha256(规范化 content)` 相同则合并）。
  - `policy`、`price` 源：**仅主键 `id` 去重，关闭 content-hash 去重**（政策/价格内容可合法重复，不能合并）。
- **入库**：`store.py` 封装 ChromaDB collection（`mineral_docs`），
  `id` 为 Chroma doc id，`content` 做 embedding，标量字段直存 metadata；
  **`meta`（dict）`json.dumps` 成字符串后存入 metadata，读取时 `json.loads` 还原**。
  写入前先 `get` 已存在 id，跳过重复（幂等）。

## 8. serve/ 接口

`POST /query`：
```json
{ "question": "近 7 天澳洲锂出口政策有何变化？", "top_k": 5 }
```
响应：
```json
{
  "answer": "…带引用…",
  "sources": [ {"id": "...", "source": "disr", "title": "...", "url": "...", "published_at": "..."} ],
  "mode": "generated" | "retrieval_only"
}
```
流程：`bge-m3` 嵌入 question → Chroma `top_k` 检索（可加 source_type 过滤参数）→
拼证据上下文 → Claude API 生成带引用答案。**无 `ANTHROPIC_API_KEY` 时降级 `retrieval_only`**，
只返回检索到的 sources（`answer` 为 null 或拼接摘要）。

`GET /health`：返回向量库是否加载、文档数。

## 9. eval/ 评测

`ground_truth.json` 20 条，每条：
```json
{
  "id": "q01",
  "question": "近 7 天澳洲锂出口政策有何变化？",
  "gold_answer": "…",
  "gold_doc_ids": ["policy:..."],
  "expected_source_type": "policy"
}
```
指标：
- **recall@5**：`gold_doc_ids` 命中 top-5 的比例（跨全部 20 条平均）。
- **answer faithfulness**：Claude 评判器，输入 question + 生成答案 + 检索证据，
  输出 0–1 分 + 理由；判「答案是否忠于检索证据、有无幻觉」。

`run_eval.py` 输出 JSON 报告 + 终端摘要（每指标均值、逐题明细）。

## 10. 测试

- `tests/fixtures/` 放固定 RSS/HTML/JSON 样本。
- `test_sources.py`：adapter 解析逻辑（喂 fixture，断言字段）。
- `test_clean.py`：HTML 清洗、日期规范化、meta 抽取。
- `test_dedupe.py`：主键去重、content-hash 近邻去重（含 news 开/关、policy/price 关闭的断言）。
- **单测严禁真实网络请求**：所有采集（requests/feedparser）通过「可注入 fetcher」注入 fixture；嵌入调用（模型下载）在单测中 mock/stub，不触发 HuggingFace 下载。

## 11. 依赖 / 打包

Python 3.11+，`pyproject.toml` + `pip install -e .`。
核心依赖：`fastapi`、`uvicorn[standard]`、`chromadb`、`sentence-transformers`、`requests`、
`beautifulsoup4`、`feedparser`、`anthropic`、`pydantic`、`lxml`。
开发依赖：`pytest`、`pytest-cov`。

`git init` 起步，分阶段 commit。

## 12. 构建顺序

1. 脚手架：`pyproject.toml`、`.gitignore`、`models.py`、`config.py`、目录结构
2. `sources/base.py` + 三个 adapter（先 mining_news，再 policy，最后 prices）
3. `clean.py` / `dedupe.py` / `embed.py` / `store.py`
4. `run.py` CLI + `pipeline_report.json`
5. `serve/` FastAPI `/query`
6. `eval/` ground_truth + `run_eval.py` + `judge.py`
7. `tests/` + `DATA_NOTES.md` + `README.md`
