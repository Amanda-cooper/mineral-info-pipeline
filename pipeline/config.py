"""Central configuration: source URLs, time window, auth placeholders, extraction vocab."""
from pathlib import Path

DATA_DIR = Path("data")
CHROMA_DIR = DATA_DIR / "chroma"
REPORT_PATH = DATA_DIR / "pipeline_report.json"

SINCE_DAYS = 30

MINING_RSS_URL = "https://www.mining.com/feed/"
DISR_LIST_URL = "https://www.industry.gov.au/publications/australias-critical-minerals-strategy"
CHINA_RE_LIST_URL = "https://www.chinare.com.cn/"
LME_URL = "https://www.lme.com/en/metals/non-ferrous/lme-copper"
SHFE_URL = "https://www.shfe.com.cn/statements/dataview.html?paramid=delaymarket_calcu"
MYSTEEL_URL = "https://index.mysteel.com/price/index.html"

# Login-walled sources: user fills real session cookies/headers here. Empty by default.
AUTH_COOKIES: dict[str, dict] = {}
AUTH_HEADERS: dict[str, dict] = {}

COMMODITIES = [
    "copper", "lithium", "nickel", "zinc", "iron ore", "rare earth", "cobalt",
    "graphite", "aluminium", "gold", "silver", "tin", "lead", "manganese",
    "vanadium", "copper concentrate", "spodumene",
]
COMPANIES = [
    "rio tinto", "bhp", "glencore", "vale", "fortescue", "albemarle",
    "pilbara minerals", "lynas", "chinalco", "northern rare earths", "gmg",
    "mp materials", "sumitomo metal mining",
]
REGIONS = [
    "australia", "china", "chile", "peru", "dr congo", "indonesia", "canada",
    "united states", "brazil", "zambia", "mongolia", "argentina",
]
