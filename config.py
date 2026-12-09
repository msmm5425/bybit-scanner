import os
import re
import json
import math
from datetime import timedelta, timezone

# =============================================================================
# [단일 설정 원천 · Single Source of Truth]
# =============================================================================
KST = timezone(timedelta(hours=9))

SHORT_STATE_FILE = "bot_state_short.json"
LONGTERM_STATE_FILE = "bot_state_long.json"
STATE_FILE = "bot_state.json"
LEGACY_DUPLICATE_STATE_FILE = "scanner_state.json"
ANALYZER_HISTORY_FILE = "analyzer_history.json"
MARKET_CAP_CACHE_FILE = "market_cap_cache.json"
DNA_PROFILE_FILE = "top5_dna_profile.json"
POSTMORTEM_DB_FILE = "postmortem_db.json"

# 진입 커트라인 (신규 88점 · 손절 후 재진입 90점 고정)
SCORE_THRESHOLD = 88
REENTRY_SCORE_THRESHOLD = 90

# 기존 리스크/손절 정책 유지 (단기 -6% / 장기 -20%)
FIXED_SL_PCT = 6
LONGTERM_SL_PCT = 20

# 교차 쿨다운 & 3단계 자동 레짐 변속 정책 (48h 일괄 시간 손절 미도입)
LONGTERM_AFTER_SL_COOLDOWN_SEC = 7 * 86400       # 모든 트랙 SL 후 7일간 Track D 재포착 금지
LONGTERM_AFTER_TP_COOLDOWN_SEC = 72 * 3600       # 모든 트랙 익절·본절 마감 후 72시간 Track D 재포착 금지
LONGTERM_SAME_SYMBOL_COOLDOWN_SEC = 14 * 86400   # 기존 Track D 마감 후 14일간 동일 종목 Track D 재진입 금지

REGIME_POLICY = {
    "BTC_BEAR_MACRO": {
        "short_cut": 91,
        "short_fg_cut": 89,
        "long_cut": 92,
        "max_active_long": 2,
        "allowed_d_subs": ("D6",),
        "allow_track_b_first_break": False,
        "short_tp3_trail_drop": 5.5,
        "long_tp3_trail_drop": 12.0,
    },
    "BTC_NEUTRAL_MACRO": {
        "short_cut": 89,
        "short_fg_cut": 88,
        "long_cut": 90,
        "max_active_long": 5,
        "allowed_d_subs": ("D2", "D4", "D5", "D6"),
        "allow_track_b_first_break": True,
        "short_tp3_trail_drop": 5.5,
        "long_tp3_trail_drop": 12.0,
    },
    "BTC_BULL_MACRO": {
        "short_cut": 88,
        "short_fg_cut": 88,
        "long_cut": 88,
        "max_active_long": 8,
        "allowed_d_subs": ("D1", "D2", "D3", "D4", "D5", "D6"),
        "allow_track_b_first_break": True,
        "short_tp3_trail_drop": 6.5,
        "long_tp3_trail_drop": 14.0,
    },
}

# 하위 호환 별칭 + 공통 리스크·마이크로스트럭처·시장폭 상수
MAX_ACTIVE_LONGTERM = REGIME_POLICY["BTC_NEUTRAL_MACRO"]["max_active_long"]
BEAR_SHORT_SCORE_THRESHOLD = REGIME_POLICY["BTC_BEAR_MACRO"]["short_cut"]
MIN_SHORT_OI_RATIO_PCT = 8.0                     # 단기 전 트랙 공통 최소 OI 비중 (%)
MAX_SPREAD_PCT = 0.15                            # 호가 스프레드 과다 저유동성 종목 차단 (%)
ALT_BLEED_BREADTH_PCT = 30.0                     # 24H 상승 알트 비율 30% 미만 시 알트 출혈장 경보 (%)
ALT_BULL_BREADTH_PCT = 42.0                      # 상승장 승격 최소 알트 시장 폭 (%)

# 3파동 2단계 방어선 & 계단식 트레일링 상수
SHORT_TP1_BUFFER_SL_PCT = -2.0
SHORT_TP1_BE_PCT = 0.5
SHORT_TP1_BE_MFE_TRIGGER = 10.5
SHORT_TP3_PARTIAL_WEIGHT = 0.35
SHORT_TP3_MEGA_MFE_PCT = 35.0
SHORT_TP3_MEGA_TRAIL_DROP_PCT = 7.0

LONG_HARD_SL_PCT = 23.0
LONG_STAGE1A_MFE = 18.0
LONG_STAGE1A_SL_PCT = -5.0
LONG_STAGE1B_MFE = 25.0
LONG_STAGE1B_BE_PCT = 1.5
LONG_STAGE2_MFE = 40.0
LONG_STAGE2_LOCK_PCT = 18.0
LONG_TP3_PARTIAL_WEIGHT = 0.35

# STEP 1 / STEP 4 전환 스위치: 개별 익절 리플레이 영상 자동 발송 기본 비활성화 (Top3·주간 합본 전환 준비)
AUTO_SEND_SINGLE_PROFIT_VIDEO = False

# V2 통합 포착영상(16:9 공용 영문차트 · 하트 황소 썸네일 · X버튼/럼블·유튜브 1탭 복사) 실전 스캐너 연결 스위치
# 기본 활성화(True), 필요 시 환경변수 USE_SIGNAL_VIDEO_V2=false 로 즉시 V1 복귀 가능
USE_SIGNAL_VIDEO_V2 = (os.getenv("USE_SIGNAL_VIDEO_V2", "true") or "true").strip().lower() not in ("0", "false", "no", "off")
AUTO_SEND_TOP3_ON_3_WINS = (os.getenv("AUTO_SEND_TOP3_ON_3_WINS", "true") or "true").strip().lower() not in ("0", "false", "no", "off")
AUTO_SEND_SIGNAL_MLA_ZIP = (os.getenv("AUTO_SEND_SIGNAL_MLA_ZIP", "true") or "true").strip().lower() not in ("0", "false", "no", "off")
V2_ARTIFACT_RETENTION_SEC = 16 * 86400
V2_MAX_TRACKED_ARTIFACTS = 60

# 공개 저장소 보안: 핵심 전략 임계값·가중치·배수 오버라이드용 GitHub Secret(STRATEGY_PARAMS_JSON) 저장소
STRATEGY_EXTRA_PARAMS = {}

_STRATEGY_SCALAR_CASTERS = {
    "SCORE_THRESHOLD": int,
    "REENTRY_SCORE_THRESHOLD": int,
    "FIXED_SL_PCT": int,
    "LONGTERM_SL_PCT": int,
    "LONGTERM_AFTER_SL_COOLDOWN_SEC": int,
    "LONGTERM_AFTER_TP_COOLDOWN_SEC": int,
    "LONGTERM_SAME_SYMBOL_COOLDOWN_SEC": int,
    "MIN_SHORT_OI_RATIO_PCT": float,
    "MAX_SPREAD_PCT": float,
    "ALT_BLEED_BREADTH_PCT": float,
    "ALT_BULL_BREADTH_PCT": float,
    "SHORT_TP1_BUFFER_SL_PCT": float,
    "SHORT_TP1_BE_PCT": float,
    "SHORT_TP1_BE_MFE_TRIGGER": float,
    "SHORT_TP3_PARTIAL_WEIGHT": float,
    "SHORT_TP3_MEGA_MFE_PCT": float,
    "SHORT_TP3_MEGA_TRAIL_DROP_PCT": float,
    "LONG_HARD_SL_PCT": float,
    "LONG_STAGE1A_MFE": float,
    "LONG_STAGE1A_SL_PCT": float,
    "LONG_STAGE1B_MFE": float,
    "LONG_STAGE1B_BE_PCT": float,
    "LONG_STAGE2_MFE": float,
    "LONG_STAGE2_LOCK_PCT": float,
    "LONG_TP3_PARTIAL_WEIGHT": float,
    "BTC_DUMP_DROP_15M_PCT": float,
    "BTC_DUMP_DROP_1H_PCT": float,
    "BTC_CRASH_15M_PCT": float,
    "BTC_CRASH_1H_PCT": float,
}


def apply_strategy_params_override(raw_json_or_dict):
    """GitHub Secret(STRATEGY_PARAMS_JSON)에서 전략 핵심 수치·레짐 정책·추가 가중치를 안전 주입."""
    global MAX_ACTIVE_LONGTERM, BEAR_SHORT_SCORE_THRESHOLD
    if not raw_json_or_dict:
        return False
    try:
        data = json.loads(raw_json_or_dict) if isinstance(raw_json_or_dict, str) else dict(raw_json_or_dict)
    except Exception:
        return False
    if not isinstance(data, dict) or not data:
        return False

    applied = False
    g = globals()
    for k, caster in _STRATEGY_SCALAR_CASTERS.items():
        if k in data and data[k] is not None:
            try:
                g[k] = caster(data[k])
                applied = True
            except Exception:
                pass

    reg_in = data.get("REGIME_POLICY")
    if isinstance(reg_in, dict):
        for reg_name, reg_patch in reg_in.items():
            if reg_name in REGIME_POLICY and isinstance(reg_patch, dict):
                dst = REGIME_POLICY[reg_name]
                for rk, rv in reg_patch.items():
                    if rk == "allowed_d_subs" and isinstance(rv, (list, tuple)):
                        dst[rk] = tuple(str(x) for x in rv)
                    else:
                        dst[rk] = rv
                applied = True

    extra_in = data.get("EXTRA_PARAMS") or data.get("ANALYZER_WEIGHTS")
    if isinstance(extra_in, dict):
        STRATEGY_EXTRA_PARAMS.update(extra_in)
        applied = True

    MAX_ACTIVE_LONGTERM = int(REGIME_POLICY["BTC_NEUTRAL_MACRO"]["max_active_long"])
    BEAR_SHORT_SCORE_THRESHOLD = int(REGIME_POLICY["BTC_BEAR_MACRO"]["short_cut"])
    return applied


def get_strategy_param(name, default=None):
    """전략 핵심 수치·가중치 조회 (STRATEGY_PARAMS_JSON 우선 → config 모듈 상수 → default)."""
    if name in STRATEGY_EXTRA_PARAMS:
        return STRATEGY_EXTRA_PARAMS[name]
    return globals().get(name, default)


def export_current_strategy_params_dict():
    """현재 활성 전략 핵심 수치를 GitHub Secret(STRATEGY_PARAMS_JSON) 등록용 딕셔너리로 직렬화."""
    g = globals()
    out = {k: g[k] for k in _STRATEGY_SCALAR_CASTERS if k in g}
    out["REGIME_POLICY"] = {
        rk: {
            sk: (list(sv) if isinstance(sv, tuple) else sv)
            for sk, sv in rv.items()
        }
        for rk, rv in REGIME_POLICY.items()
    }
    if STRATEGY_EXTRA_PARAMS:
        out["EXTRA_PARAMS"] = dict(STRATEGY_EXTRA_PARAMS)
    return out


_LOG_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]{10,}")
_LOG_SECRET_KV_RE = re.compile(r"(STRATEGY_PARAMS_JSON|TELEGRAM_BOT_TOKEN|TELEGRAM_TOKEN|BYBIT_PROXY_URL|GH_TOKEN)\s*[=:]\s*\S+", re.IGNORECASE)


def sanitize_public_log(text):
    """공개 Actions 로그·에러 메시지에 토큰·프록시·전략 환경변수가 찍히지 않도록 마스킹."""
    s = str(text or "")
    s = _LOG_TOKEN_RE.sub("bot***REDACTED***", s)
    s = _LOG_SECRET_KV_RE.sub(r"\1=***REDACTED***", s)
    for env_k in ("TELEGRAM_TOKEN", "TELEGRAM_BOT_TOKEN", "BYBIT_PROXY_URL", "STRATEGY_PARAMS_JSON"):
        v = (os.getenv(env_k) or "").strip()
        if len(v) >= 8 and v in s:
            s = s.replace(v, "***REDACTED***")
    return s


apply_strategy_params_override(os.getenv("STRATEGY_PARAMS_JSON", ""))

# 실전 원장 정산용 왕복 테이커 수수료 + 슬리피지 보정치 (%)
ROUNDTRIP_FEE_SLIPPAGE_PCT = 0.15

# [1안 · 균형 완화] BTC 3단계 마켓 레짐 게이트 임계치 (%)
# - 2단계(역추세 E·F + 장기 D 허용): 15m <= -1.20% OR 1H <= -2.20%
# - 3단계(신규 전면 차단): 15m <= -2.20% OR 1H <= -3.50%
BTC_DUMP_DROP_15M_PCT = -1.20
BTC_DUMP_DROP_1H_PCT = -2.20
BTC_CRASH_15M_PCT = -2.20
BTC_CRASH_1H_PCT = -3.50

TELEGRAM_BOT_TOKEN = (
    os.getenv("TELEGRAM_TOKEN")
    or os.getenv("TELEGRAM_BOT_TOKEN")
    or ""
).strip()

TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
    or ""
).strip()

# 선택 사항: 본인 소유 Cloudflare Worker 등 프라이빗 Bybit 릴레이 URL (Secrets 등록 시 최우선 사용)
BYBIT_PROXY_URL = (os.getenv("BYBIT_PROXY_URL") or "").strip()

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}

# 초고시총 메이저 코인 제외 목록 (알트코인 급등 포착 집중)
HEAVY_MAJOR_COINS = {
    "BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "TRX",
    "BCH", "LTC", "WBTC", "WETH", "STETH", "WSTETH",
}

# 타 프로젝트 시총 충돌 빈발 단글자·중복 티커 (정상 메이저 알트 OP, AR, ZK, GT, 0G는 보존)
AMBIGUOUS_MC_TICKERS = {
    "H", "B", "M", "S", "Q", "W", "G", "T", "F", "C", "V", "K",
    "LIT", "RAIN",
    "CC", "PI", "FF", "UB", "MX", "BR", "BC", "2Z", "WM", "AB",
}

# 정밀화된 TradFi / 주식 / ETF / 원자재 + 토큰화 주식(Ondo/Backed 등) 블랙리스트
TRADFI_BLACKLIST = {
    "SAMSUNG", "HYNIX", "SKHYNIX", "SKHY", "SSNLF", "HYUNDAI", "POSCO", "NAVER", "KAKAO",
    "CELLTRION", "LGCHEM", "LGES", "COUPANG", "KOSPI", "KOSDAQ",
    "TSLA", "NVDA", "AAPL", "MSFT", "GOOG", "GOOGL", "AMZN", "META", "NFLX", "AMD",
    "INTC", "TSM", "ASML", "PLTR", "COIN", "MSTR", "HOOD", "BABA", "BIDU",
    "PDD", "NIO", "XPEV", "SPY", "QQQ", "IWM", "DIA", "TLT", "ARKK", "SMH",
    "SOXL", "SOXS", "KORU", "TSLL", "NVDL", "NVDX", "TQQQ", "SQQQ", "CONL", "MSTU", "MSTX",
    "GLD", "SLV", "USO", "UNG", "XAU", "XAG", "XPD", "XPT", "WTI", "BRENT", "OIL",
    "NATGAS", "COPPER", "GOLD", "SILVER", "PAXG", "XAUT", "XAUM",
    "SPX", "NDX", "NAS100", "US500", "US30", "DJI", "VIX", "NIKKEI", "FTSE",
    "DAX", "CAC", "HSI", "BRK", "JPM", "BAC", "WFC", "UNH", "JNJ",
    "LLY", "NVO", "PFE", "MRK", "ABBV", "WMT", "COST", "SBUX", "NKE", "DIS",
    "XOM", "CVX", "LMT", "RTX", "UBER", "ABNB", "SNOW", "CRWD", "PANW", "SMCI",
    "AVGO", "ORCL", "CRM", "ADBE", "CSCO", "QCOM", "TXN", "AMAT", "LRCX", "KLAC", "MRVL",
    "SONY", "TOYOTA", "SOFTBANK", "TENCENT", "XIAOMI", "BYD",
    "CRCL", "RKLB", "ASTS", "IONQ", "RGTI", "OKLO", "HIMS", "RDDT", "VST", "CEG", "GEV",
    "DELL", "HPE", "WDC", "STX", "ANET", "VRT", "ALAB", "EWY", "EWJ", "FXI", "KWEB",
    # 토큰화 주식/ETF 파생 심볼 명시 차단 (크립토 티커 오탐 방지 위해 확정 목록만 기재)
    "SPYX", "SPYON", "SPYB", "QQQX", "QQQON", "TQQQB", "TQQQON", "SOXLB", "SOXSB",
    "CRCLX", "CRCLON", "CRCLB", "HOODX", "NVDAX", "TSLAX", "AAPLX", "MSFTX", "AMZNX",
    "METAX", "GOOGLX", "COINX", "MSTRX", "PLTRX", "AMDX", "INTCX", "INTCB", "TSMB",
    "ORCLB", "SLVON", "GLDX", "TLTON", "IVVON", "EWYB", "KORUB", "PDDON", "HIMSON",
    "ABNBON", "VRTON", "SOFION", "SPCXB", "SPCXON", "SPCXX", "STRCX", "STRCON",
    "IEFAON", "IEMGON", "IWFON", "EFAON", "SGOVON", "TIPON", "AGGON", "DYNFON", "ITOTON",
}


def to_float(value, default=0.0):
    """안전 실수 변환 (None · bool · NaN · Inf 방어)"""
    try:
        fallback = float(default)
    except Exception:
        fallback = 0.0
    if value is None or isinstance(value, bool):
        return fallback
    try:
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return fallback
        return v
    except Exception:
        return fallback


def normalize_funding_pct(raw_pct):
    """펀딩비(%) 이상치 방어 및 소수점 4자리 정규화"""
    v = to_float(raw_pct, 0.0)
    if v > 5.0:
        v = 5.0
    elif v < -5.0:
        v = -5.0
    return round(v, 4)


def _extract_base_ticker(symbol_or_base):
    """'BTCUSDT' 또는 'BTC' 입력을 정규 베이스 티커로 통일"""
    b = str(symbol_or_base or "").upper().strip()
    if b.endswith("USDT") and len(b) > 4:
        b = b[:-4]
    return b


def is_tradfi_ticker(base):
    b = _extract_base_ticker(base)
    if not b:
        return True
    return b in TRADFI_BLACKLIST


def is_heavy_major_coin(base):
    b = _extract_base_ticker(base)
    return b in HEAVY_MAJOR_COINS
# === END OF FILE ===
