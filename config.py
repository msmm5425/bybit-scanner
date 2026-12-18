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

# 진입 커트라인 (공개 중립 기본값 — 실전 수치는 GitHub Secret STRATEGY_PARAMS_JSON으로 주입)
SCORE_THRESHOLD = 80
REENTRY_SCORE_THRESHOLD = 82

# 리스크/손절 정책 (공개 중립 기본값 — 실전 수치는 STRATEGY_PARAMS_JSON으로 주입)
FIXED_SL_PCT = 5
LONGTERM_SL_PCT = 15

# 교차 쿨다운 & 3단계 자동 레짐 변속 정책 (공개 중립 기본값 — 실전 수치는 STRATEGY_PARAMS_JSON으로 주입)
LONGTERM_AFTER_SL_COOLDOWN_SEC = 7 * 86400
LONGTERM_AFTER_TP_COOLDOWN_SEC = 72 * 3600
LONGTERM_SAME_SYMBOL_COOLDOWN_SEC = 14 * 86400

REGIME_POLICY = {
    "BTC_BEAR_MACRO": {
        "short_cut": 80,
        "short_fg_cut": 78,
        "long_cut": 80,
        "max_active_short": 20,
        "max_active_long": 8,
        "allowed_d_subs": ("D2", "D4", "D5", "D6"),
        "allow_track_b_first_break": True,
        "short_tp3_trail_drop": 5.0,
        "long_tp3_trail_drop": 10.0,
    },
    "BTC_NEUTRAL_MACRO": {
        "short_cut": 82,
        "short_fg_cut": 80,
        "long_cut": 82,
        "max_active_short": 20,
        "max_active_long": 8,
        "allowed_d_subs": ("D2", "D4", "D5", "D6"),
        "allow_track_b_first_break": True,
        "short_tp3_trail_drop": 5.0,
        "long_tp3_trail_drop": 10.0,
    },
    "BTC_BULL_MACRO": {
        "short_cut": 80,
        "short_fg_cut": 80,
        "long_cut": 80,
        "max_active_short": 20,
        "max_active_long": 8,
        "allowed_d_subs": ("D1", "D2", "D3", "D4", "D5", "D6"),
        "allow_track_b_first_break": True,
        "short_tp3_trail_drop": 6.0,
        "long_tp3_trail_drop": 12.0,
    },
}

# 하위 호환 별칭 + 공통 리스크·마이크로스트럭처·시장폭 상수 (공개 중립 기본값)
MAX_ACTIVE_SHORTTERM = REGIME_POLICY["BTC_NEUTRAL_MACRO"]["max_active_short"]
MAX_ACTIVE_LONGTERM = REGIME_POLICY["BTC_NEUTRAL_MACRO"]["max_active_long"]
BEAR_SHORT_SCORE_THRESHOLD = REGIME_POLICY["BTC_BEAR_MACRO"]["short_cut"]
MIN_SHORT_OI_RATIO_PCT = 5.0
MAX_SPREAD_PCT = 0.25
ALT_BLEED_BREADTH_PCT = 25.0
ALT_BULL_BREADTH_PCT = 45.0

# 3파동 2단계 방어선 & 계단식 트레일링 상수 (공개 중립 기본값 — 실전 수치는 STRATEGY_PARAMS_JSON으로 주입)
SHORT_TP1_BUFFER_SL_PCT = -2.0
SHORT_TP1_BE_PCT = 0.5
SHORT_TP1_BE_MFE_TRIGGER = 10.0
SHORT_TP3_PARTIAL_WEIGHT = 0.35
SHORT_TP3_MEGA_MFE_PCT = 30.0
SHORT_TP3_MEGA_TRAIL_DROP_PCT = 6.0

LONG_HARD_SL_PCT = 20.0
LONG_STAGE1A_MFE = 15.0
LONG_STAGE1A_SL_PCT = -5.0
LONG_STAGE1B_MFE = 22.0
LONG_STAGE1B_BE_PCT = 1.0
LONG_STAGE2_MFE = 35.0
LONG_STAGE2_LOCK_PCT = 15.0
LONG_TP3_PARTIAL_WEIGHT = 0.35

# --- 100% 전량 트레일링 스탑 (Bybit 20초 Set & Forget 1:1 동기화) ---
USE_SIMPLE_TRAILING_100 = True              # True: TP1 발동 100% 전량 트레일링 / False: 기존 다단계 복귀
SHORT_TRAILING_CALLBACK_PCT = 10.0          # 레거시·기본 단기 폴백 콜백 10.0% (기존 활성 보유 포지션 무사고 보호)
LONG_TRAILING_CALLBACK_PCT = 15.0           # 레거시·기본 장기 폴백 콜백 15.0% (기존 활성 보유 포지션 무사고 보호)
LONGTERM_EMERGENCY_SL_PCT = 23.0            # 장기 초기 SL(-20% 1H 종가) 대기 중 급락 비상 하드스탑(-23%)

# --- 3단 고정 트레일링 콜백 (12월 말까지 실전 운용 · 기준 1: 시총 + 변동성 이중 판별 · 0-API-Call) ---
ENABLE_3TIER_FIXED_CALLBACK = True          # True: 저변동 대형주 8.5% / 일반 단기 11.5% / 장기 18.5%
FIXED_SHORT_LOW_VOL_LARGE_CAP_CB_PCT = 8.5  # 저변동 대형주 단기 (시총 >= 500M AND 실효 1H ATR <= 2.5%)
FIXED_SHORT_NORMAL_CB_PCT = 11.5            # 일반 단기 고정 콜백
FIXED_LONG_CB_PCT = 18.5                    # 장기(Track D) 고정 콜백
LARGE_CAP_MIN_MC_M = 500.0                  # 대형주 최소 시가총액 기준 (M USDT)
LOW_VOL_MAX_EFF_1H_ATR_PCT = 2.5            # 저변동 최대 실효 1H ATR 기준 (%)

# --- 1안: 종목별 동적 트레일링 콜백 (Adaptive Chandelier · 1월 전환 대기용 1줄 스위치) ---
ENABLE_ADAPTIVE_TRAILING_CALLBACK = False   # True 전환 시 7.0~11.5% / 12.0~18.0% 연속 동적 콜백 즉시 활성
ENABLE_ADAPTIVE_LONG_CALLBACK = True        # False 시 장기는 기존 LONG_TRAILING_CALLBACK_PCT 고정
ADAPTIVE_SHORT_CB_MIN_PCT = 7.0             # 단기 최소 콜백 (대형 저변동성 알트 본절 방어)
ADAPTIVE_SHORT_CB_MAX_PCT = 11.5            # 단기 최대 콜백 (소형 급등 알트 변동성 팽창 흡수)
ADAPTIVE_SHORT_ATR_MULT = 3.0               # eff_1h_atr * 3.0
ADAPTIVE_SHORT_1D_DIVISOR = 3.0             # 1D ATR / 3.0 (일봉 체급 바닥선)
ADAPTIVE_LONG_CB_MIN_PCT = 12.0             # 장기 최소 콜백
ADAPTIVE_LONG_CB_MAX_PCT = 18.0             # 장기 최대 콜백
ADAPTIVE_LONG_ATR_MULT = 1.8                # eff_1d_atr * 1.8
ADAPTIVE_LONG_4H_MULT = 2.0                 # 4H ATR * 2.0 (단기 급변동 보정)
ADAPTIVE_CB_STEP_PCT = 0.5                  # Bybit 입력 편의용 0.5% 단위 반올림

# --- Tier 1: 데이터 정규화 & Track G / 평탄봉 필터 ---
TRACK_G_FUNDING_8H_MAX_PCT = -0.035         # 8시간 환산 펀딩비 <= -0.035% (퍼센트 단위!)
TRACK_G_RAW_FUNDING_MAX_PCT = -0.008        # 1시간 주기 미세 노이즈 방지용 원시 펀딩 상한 (퍼센트 단위!)
TRACK_G_MAX_RSI6 = 68.0                     # Track G 과열 추격 차단
TRACK_G_MAX_MA20_DISP_PCT = 4.2
MAX_FLAT_BAR_PCT = 10.0                     # 최근 50봉 평탄봉(high == low) 10% 초과 시 차단

# --- Tier 1: Long-Only 오더플로우 방패 (orderflow_shield.py) ---
ENABLE_ORDERFLOW_SHIELD = True              # 입구 Anti-Long Veto & 현물 주도 가산
ENABLE_ORDERFLOW_PROFIT_SHIELD = True       # 보유 고수익권 숏 공격 감지
ORDERFLOW_PROFIT_SHIELD_MODE = "ALERT_ONLY" # "ALERT_ONLY": 10%/15% 트레일링 유지 + 참고 경보만 / "TIGHTEN": 방어선 축소
ORDERFLOW_CACHE_TTL_SEC = 180               # 3분 메모리 캐시
ORDERFLOW_OI_MAX_STALE_SEC = 1800           # OI 데이터 30분 초과 지연 시 무효화
ORDERFLOW_SHORT_OI_MIN_PCT = 0.8            # 15m 코인수량 OI 증가 임계치 (%)
ORDERFLOW_FUT_SELL_MAX_BUY_PCT = 43.0       # 선물 시장가 매수 43% 이하 = 매도 주도
ORDERFLOW_SPOT_SELL_MAX_BUY_PCT = 44.0      # 현물 시장가 매수 44% 이하 = 매도 주도
ORDERFLOW_CROWDED_LONG_PCT = 70.0           # 개미 계정 롱 비중 70% 이상 = 과밀
ORDERFLOW_SPOT_BULL_MIN_PCT = 60.0          # 현물 주도 매집 기준 (%)
ORDERFLOW_HIGH_PROFIT_SHORT_PCT = 25.0      # 단기 숏 공격 참고 경보 최소 수익률 (%)
ORDERFLOW_HIGH_PROFIT_LONG_PCT = 50.0       # 장기 숏 공격 참고 경보 최소 수익률 (%)

# --- Tier 2: 사각지대 확장 (B_HTF / C_ATR / 진성박스 / 스텔스매집) ---
ENABLE_TRACK_B_HTF = True
B_HTF_MIN_TURNOVER_M = 3.0                  # 초박형 잡알트(225K~1.3M) 차단 + 초입 대어 포착
B_HTF_MIN_OI_M = 0.8
B_HTF_MIN_OI_RATIO_PCT = 12.0
B_HTF_BEAR_SCORE_CUT = 92
ENABLE_TRACK_C_ATR = True
C_ATR_BEAR_MIN_RS_PCT = 3.0                 # 1단 하락장 C_ATR 최소 BTC 대비 4H 상대강도 (%)
ENABLE_TRUE_BOX_BONUS = True
ENABLE_STEALTH_ACCUM_BONUS = True

# STEP 1 / STEP 4 전환 스위치: 개별 익절 리플레이 영상 자동 발송 기본 비활성화 (Top3·주간 합본 전환 준비)
AUTO_SEND_SINGLE_PROFIT_VIDEO = False
TOP3_WIN_MIN_REALIZED_PCT = 3.0  # 레거시 호환 상수 (개인 전략 참고용)
TOP3_WIN_MIN_PEAK_PCT = 8.0  # 익절 4종목·월요 TOP 2 차트 영상 포함 최소 진입 후 최고점 PEAK (%) · 트레일링 마감 완료 종목 한정(초기 SL 제외)

# --- 2027-01-01 자동학습 완전 동결(Freeze) 스위치 & 정밀 학습 안전 상수 ---
# AUTO_LEARNING_FROZEN_MODE:
#   "auto"  (기본값): 2027-01-01 00:00:00 KST(1798729200) 정각 도달 시 자동 동결 전환
#   "true"          : 수동 즉시 동결 (DNA·TP·오답노트 스냅샷 영구 고정 + 시총 캐시만 단독 일일 갱신)
#   "false"         : 동결 해제 (자동학습 강제 유지)
AUTO_LEARNING_FROZEN_MODE = (os.getenv("AUTO_LEARNING_FROZEN", "auto") or "auto").strip().lower()
AUTO_LEARNING_FREEZE_TS = 1798729200  # 2027-01-01 00:00:00 KST (UTC 2026-12-31 15:00:00)

# TP1 안전 하한 (3단 고정 콜백 8.5%/11.5%와 정합: 하락장 보수 스케일 후에도 초기 SL -6% 대비 손실 축소 보장)
TP1_LEARNED_MIN_PCT = 7.5
TP1_BEAR_SCALED_FLOOR_PCT = 6.5

# Track A / B 극단 고점 추격 복합 가드 (실전 오답 DB 출혈 구간: RSI6 >= 73.0 AND 20MA 이격 >= 4.5%)
TRACK_AB_MAX_OVERHEAT_RSI6 = 73.0
TRACK_AB_MAX_OVERHEAT_DISP_PCT = 4.5


def is_auto_learning_frozen(now_ts=None):
    """자동학습 동결(Freeze) 여부 판정 ('true'/'false'/'auto' + 2027-01-01 00:00 KST 자동 컷오버)."""
    raw_env = os.getenv("AUTO_LEARNING_FROZEN")
    mode = str(raw_env if raw_env is not None else AUTO_LEARNING_FROZEN_MODE or "auto").strip().lower()
    if mode in ("1", "true", "yes", "on"):
        return True
    if mode in ("0", "false", "no", "off"):
        return False
    cur_ts = int(now_ts if now_ts is not None else time.time())
    return cur_ts >= int(AUTO_LEARNING_FREEZE_TS)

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


# 왕복 수수료·슬리피지 차감 미적용 (0.0% · 실체결가 기준 정산, STRATEGY_PARAMS_JSON 재주입 차단)
ROUNDTRIP_FEE_SLIPPAGE_PCT = 0.0

# BTC 3단계 마켓 레짐 게이트 임계치 (%) — 공개 중립 기본값 (실전 수치는 STRATEGY_PARAMS_JSON으로 주입)
BTC_DUMP_DROP_15M_PCT = -1.50
BTC_DUMP_DROP_1H_PCT = -2.50
BTC_CRASH_15M_PCT = -2.50
BTC_CRASH_1H_PCT = -4.00


def apply_strategy_params_override(raw_json_or_dict):
    """GitHub Secret(STRATEGY_PARAMS_JSON)에서 전략 핵심 수치·레짐 정책·추가 가중치를 안전 주입."""
    global MAX_ACTIVE_SHORTTERM, MAX_ACTIVE_LONGTERM, BEAR_SHORT_SCORE_THRESHOLD
    if not raw_json_or_dict:
        return False
    try:
        data = json.loads(raw_json_or_dict) if isinstance(raw_json_or_dict, str) else dict(raw_json_or_dict)
    except Exception as exc:
        print(f"[경고] STRATEGY_PARAMS_JSON 파싱 실패({type(exc).__name__}) -> 공개 중립 기본값 유지")
        return False
    if not isinstance(data, dict) or not data:
        print("[경고] STRATEGY_PARAMS_JSON 비어있거나 객체가 아님 -> 공개 중립 기본값 유지")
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
                        subs_list = [str(x) for x in rv]
                        if reg_name == "BTC_BEAR_MACRO":
                            # 구버전 Secret의 D6 단독 제한이 약세장 완화를 덮어쓰지 않도록 D2·D4·D5·D6 보장
                            for req_d in ("D2", "D4", "D5", "D6"):
                                if req_d not in subs_list:
                                    subs_list.append(req_d)
                        dst[rk] = tuple(subs_list)
                    elif rk in ("max_active_short", "max_active_long"):
                        # 구버전 STRATEGY_PARAMS_JSON에 남아있는 낮은 슬롯 상한이 운영 상한(단기 20·장기 8)을 축소하지 못하도록 하한 보호
                        try:
                            dst[rk] = max(int(dst.get(rk, 0)), int(rv))
                        except Exception:
                            pass
                    elif reg_name == "BTC_BEAR_MACRO" and rk == "allow_track_b_first_break":
                        # 약세장 완화 정책: Track B 1차 돌파 상시 허용
                        dst[rk] = True
                    else:
                        dst[rk] = rv
                applied = True

    # 약세장 방어 모드 대폭 완화: 구버전 Secret에 높은 약세장 가산 컷이 남아있어도 중립장 기준 이하로 자동 완화
    bear_pol = REGIME_POLICY["BTC_BEAR_MACRO"]
    neu_pol = REGIME_POLICY["BTC_NEUTRAL_MACRO"]
    bear_pol["short_cut"] = min(int(bear_pol["short_cut"]), int(neu_pol["short_cut"]))
    bear_pol["short_fg_cut"] = min(int(bear_pol["short_fg_cut"]), int(neu_pol["short_fg_cut"]))
    bear_pol["long_cut"] = min(int(bear_pol["long_cut"]), int(neu_pol["long_cut"]))
    bear_pol["allow_track_b_first_break"] = True

    extra_in = data.get("EXTRA_PARAMS") or data.get("ANALYZER_WEIGHTS")
    if isinstance(extra_in, dict):
        STRATEGY_EXTRA_PARAMS.update(extra_in)
        applied = True

    MAX_ACTIVE_SHORTTERM = int(REGIME_POLICY["BTC_NEUTRAL_MACRO"]["max_active_short"])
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


_LOG_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]*")
_LOG_BARE_BOT_RE = re.compile(r"\b\d{6,12}:[A-Za-z0-9_-]{15,}\b")
_LOG_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{10,}", re.IGNORECASE)
_LOG_GH_PAT_RE = re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{16,}\b|\bgithub_pat_[A-Za-z0-9_]{16,}\b")
_LOG_JSON_PARAM_RE = re.compile(r"(STRATEGY_PARAMS_JSON\s*[=:]\s*)\{[^}]*\}", re.IGNORECASE)
_LOG_SECRET_KV_RE = re.compile(
    r"""(["']?(?:STRATEGY_PARAMS_JSON|TELEGRAM_BOT_TOKEN|TELEGRAM_TOKEN|TELEGRAM_CHAT_ID|CHAT_ID|BYBIT_PROXY_URL|GH_TOKEN|GITHUB_TOKEN|SMTP_PASS|GMAIL_APP_PASSWORD|SMTP_USER|EMAIL_TO|authorization)["']?\s*[=:]\s*)(?:["'][^"'\r\n]*["']|\S+)""",
    re.IGNORECASE,
)


def sanitize_public_log(text):
    """공개 Actions 로그·에러 메시지에 토큰·프록시·전략 환경변수가 찍히지 않도록 마스킹."""
    s = str(text or "")
    if not s:
        return ""
    s = _LOG_JSON_PARAM_RE.sub(r"\1***REDACTED***", s)
    s = _LOG_TOKEN_RE.sub("bot***REDACTED***", s)
    s = _LOG_BARE_BOT_RE.sub("***REDACTED***", s)
    s = _LOG_BEARER_RE.sub(r"\1***REDACTED***", s)
    s = _LOG_GH_PAT_RE.sub("***REDACTED***", s)
    s = _LOG_SECRET_KV_RE.sub(r"\1***REDACTED***", s)
    for env_k in (
        "TELEGRAM_TOKEN",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "CHAT_ID",
        "BYBIT_PROXY_URL",
        "STRATEGY_PARAMS_JSON",
        "SMTP_PASS",
        "GMAIL_APP_PASSWORD",
        "SMTP_USER",
        "EMAIL_TO",
        "GH_TOKEN",
        "GITHUB_TOKEN",
    ):
        v = (os.getenv(env_k) or "").strip()
        if len(v) >= 6 and v in s:
            s = s.replace(v, "***REDACTED***")
    return s


apply_strategy_params_override(os.getenv("STRATEGY_PARAMS_JSON", ""))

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


def round_price_sig(price, sig_figs=6):
    """저가 밈코인($0.000001 이하) 6자리 절단 왜곡 방지용 동적 유효숫자 반올림."""
    p = to_float(price, 0.0)
    if p == 0.0:
        return 0.0
    ap = abs(p)
    if ap >= 1000.0:
        nd = 2
    elif ap >= 10.0:
        nd = 4
    elif ap >= 0.1:
        nd = 5
    elif ap >= 0.001:
        nd = 6
    else:
        nd = min(10, max(6, -int(math.floor(math.log10(ap))) + int(sig_figs) - 1))
    return round(p, nd)


def trim_unclosed_candle(df, tf_ms, now_ms=None):
    """실시간 형성 중인 미마감 마지막 캔들 제거 (역사적/합성 테스트 타임스탬프는 보존)."""
    if df is None or getattr(df, "empty", True) or len(df) < 3:
        return df
    if "timestamp" not in df.columns:
        return df
    try:
        import time as _t
        ref_now = int(now_ms) if now_ms is not None else int(_t.time() * 1000)
        last_ts = int(to_float(df["timestamp"].iloc[-1], 0.0))
        if last_ts > 0 and last_ts <= ref_now < (last_ts + int(tf_ms)):
            return df.iloc[:-1]
    except Exception:
        pass
    return df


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
