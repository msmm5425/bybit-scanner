"""
B.C.S 중앙 문구 · 로케일 마스터 사전 (Single Source of Truth).

목적:
1. X · Rumble · YouTube 공용 영문 차트 마스터(1종)의 시네마 자막, 9개 활성 로케일(+한국어 기준/선택) TTS 대본,
   X 영어 원문(해시태그 최대 2개), Rumble 영어 원문, YouTube 9개국 메타데이터, 텔레그램 한국어 관리 알림을
   한곳에서 관리합니다.
2. 한국어 기준 문구(ko)를 중심으로 모든 외국어 문구가 대조·정리되어 있어,
   한국어로 문구/자막/알림을 쉽게 검토·수정할 수 있습니다.
3. 팁/후원/Rumble Wallet 문구 0% 원칙 및 zh-TW 간체자 혼입 금지 원칙을 자동 검증합니다.
"""

import html
import json
import re

from config import FIXED_SL_PCT, LONGTERM_SL_PCT, to_float
from video_assets_3d import BRAND_FULL, BRAND_NAME, WATERMARK_HANDLE


# =============================================================================
# 1. 표준 유튜브 다국어 오디오 · 메타데이터 로케일 테이블
#    - Tier 0 (원본 고정): en-US
#    - Tier 1 (핵심 우선): ja-JP, de-DE, zh-TW  (ko-KR은 활성 더빙군에서 제외, 관리/편집 기준 보관)
#    - Tier 2 (고단가 확장): es-419 (TTS: es-MX), ar-XA (TTS: ar-SA), fr-FR
#    - Tier 3 (트래픽 확장): ru-RU, pt-BR
# =============================================================================
YOUTUBE_LOCALE_SPECS = [
    {
        "key": "en",
        "tier": 0,
        "name": "English",
        "name_ko": "영어 (원본 고정)",
        "locale": "en-US",
        "tts_locale": "en-US",
        "yt_code": "en",
        "file_suffix": "en",
        "active": True,
        "is_original": True,
        "rtl": False,
        "coverage": "미국·영국·캐나다·호주·싱가포르·글로벌",
    },
    {
        "key": "ja",
        "tier": 1,
        "name": "Japanese",
        "name_ko": "일본어",
        "locale": "ja-JP",
        "tts_locale": "ja-JP",
        "yt_code": "ja",
        "file_suffix": "ja",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "일본",
    },
    {
        "key": "de",
        "tier": 1,
        "name": "German",
        "name_ko": "독일어",
        "locale": "de-DE",
        "tts_locale": "de-DE",
        "yt_code": "de",
        "file_suffix": "de",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "독일·스위스·오스트리아 (DACH)",
    },
    {
        "key": "zh_tw",
        "tier": 1,
        "name": "Chinese (Traditional)",
        "name_ko": "번체 중국어",
        "locale": "zh-TW",
        "tts_locale": "zh-TW",
        "yt_code": "zh-TW",
        "file_suffix": "zh_tw",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "대만·홍콩·싱가포르·해외 화교 (간체 제외)",
    },
    {
        "key": "es",
        "tier": 2,
        "name": "Spanish (LatAm/US)",
        "name_ko": "스페인어 (중립 라틴/멕시코)",
        "locale": "es-419",
        "tts_locale": "es-MX",
        "yt_code": "es-419",
        "file_suffix": "es",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "미국 히스패닉·중남미·스페인",
    },
    {
        "key": "ar",
        "tier": 2,
        "name": "Arabic (MSA)",
        "name_ko": "아랍어 (표준 MSA/사우디)",
        "locale": "ar-XA",
        "tts_locale": "ar-SA",
        "yt_code": "ar",
        "file_suffix": "ar",
        "active": True,
        "is_original": False,
        "rtl": True,
        "coverage": "UAE·사우디·카타르·쿠웨이트 등 중동 전역",
    },
    {
        "key": "fr",
        "tier": 2,
        "name": "French",
        "name_ko": "프랑스어",
        "locale": "fr-FR",
        "tts_locale": "fr-FR",
        "yt_code": "fr",
        "file_suffix": "fr",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "프랑스·스위스·벨기에·캐나다(퀘벡)",
    },
    {
        "key": "ru",
        "tier": 3,
        "name": "Russian",
        "name_ko": "러시아어",
        "locale": "ru-RU",
        "tts_locale": "ru-RU",
        "yt_code": "ru",
        "file_suffix": "ru",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "카자흐스탄·우크라이나·CIS·두바이 거주권",
    },
    {
        "key": "pt_br",
        "tier": 3,
        "name": "Portuguese (Brazil)",
        "name_ko": "포르투갈어 (브라질)",
        "locale": "pt-BR",
        "tts_locale": "pt-BR",
        "yt_code": "pt-BR",
        "file_suffix": "pt_br",
        "active": True,
        "is_original": False,
        "rtl": False,
        "coverage": "브라질·포르투갈",
    },
    {
        "key": "ko",
        "tier": 1,
        "name": "Korean",
        "name_ko": "한국어 (검토·수정 기준 · 더빙 1군 제외)",
        "locale": "ko-KR",
        "tts_locale": "ko-KR",
        "yt_code": "ko",
        "file_suffix": "ko",
        "active": False,
        "is_original": False,
        "rtl": False,
        "coverage": "한국어 검토·대조 및 선택 생성용 (1군 자동 더빙 제외)",
    },
]

LOCALE_SPEC_BY_KEY = {row["key"]: row for row in YOUTUBE_LOCALE_SPECS}
SIGNAL_YOUTUBE_ACTIVE_LANGS = tuple(row["key"] for row in YOUTUBE_LOCALE_SPECS if row["active"])
SIGNAL_MLA_DUB_LANGS = tuple(row["key"] for row in YOUTUBE_LOCALE_SPECS if row["active"] and not row["is_original"])
ALL_KNOWN_LOCALE_KEYS = tuple(row["key"] for row in YOUTUBE_LOCALE_SPECS)


def export_youtube_locale_json_array(include_inactive=False):
    """IDE/설정 복붙용 표준 로케일 배열 반환."""
    rows = []
    for row in YOUTUBE_LOCALE_SPECS:
        if not include_inactive and not row["active"]:
            continue
        rows.append({
            "tier": row["tier"],
            "name": row["name"],
            "locale": row["locale"],
            "tts_locale": row["tts_locale"],
            "yt_code": row["yt_code"],
            "file_suffix": row["file_suffix"],
        })
    return rows


# =============================================================================
# 2. 문구 안전성 검증 (팁/후원 0% · zh-TW 간체자 금지 · 해시태그 상한)
# =============================================================================
FORBIDDEN_TIP_PATTERNS = (
    r"\btip\s+jar\b",
    r"\btip\s+button\b",
    r"wallet\.rumble\.com/tip",
    r"\bsend\s+(?:a\s+)?tip\b",
    r"\brumble\s+wallet\b",
    r"\bdonat(?:e|ion)\b",
    r"\bbuy\s+me\s+(?:a\s+)?coffee\b",
    r"\bcup\s+of\s+coffee\b",
    r"\bserver\s+(?:fee|costs?)\b",
    r"후원",
    r"팁\s*보내기",
    r"커피값",
    r"커피\s*한\s*잔",
    r"서버비",
    r"寄付",
    r"投げ銭",
    r"サーバー代",
    r"ご支援",
    r"Spende",
    r"Trinkgeld",
    r"贊助",
    r"打賞",
    r"小費",
    r"propina",
    r"donaci[oó]n",
    r"تبرع",
    r"بقشيش",
    r"pourboire",
    r"\bfaire\s+un\s+don\b",
    r"донат",
    r"чаевые",
    r"gorjeta",
    r"doaç[aã]o",
)

SIMPLIFIED_CN_FORBIDDEN_CHARS = set("扫测条开侦标复盘与档遗损训频订阅钟观战顾选错币龙涨额仅议费区撑无结胜线价图表势资风险仓盈亏发实战弹总关铃")

RUMBLE_DISCLAIMER_EN_COPY = (
    "Detected Price, SL, and Reference Resistance (TP) on this account are merely algorithmic scanner outputs "
    "based on detected strategy criteria and do not constitute a recommendation to buy or sell any specific asset, "
    "nor do they guarantee returns. Digital assets carry risk of principal loss, and you are solely responsible for all investment decisions."
)

X_DISCLAIMER_EN_COPY = (
    "Simulation of algorithmic scanner outputs only. Not financial advice (NFA). "
    "Crypto carries high risk; all decisions are your own."
)


def assert_zero_tip_text(text):
    s = str(text or "")
    for pat in FORBIDDEN_TIP_PATTERNS:
        if re.search(pat, s, flags=re.IGNORECASE):
            raise ValueError(f"Forbidden tip/donation wording detected: {pat}")
    return s


def contains_simplified_cn(text):
    return any(ch in SIMPLIFIED_CN_FORBIDDEN_CHARS for ch in str(text or ""))


def count_hashtags(text):
    return len(re.findall(r"(?<!\S)#[^\s#]+", str(text or "")))


def _fmt_price_local(price):
    val = to_float(price, 0.0)
    if val >= 1000:
        return f"{val:,.2f}"
    if val >= 10:
        return f"{val:.3f}"
    if val >= 1:
        return f"{val:.4f}"
    if val >= 0.01:
        return f"{val:.5f}"
    return f"{val:.6f}"


def _base_coin(symbol_or_base):
    raw = str(symbol_or_base or "").upper().strip()
    if raw.endswith("USDT"):
        raw = raw[:-4]
    return raw or "ALT"


def _fmt_usd_compact(v):
    val = to_float(v, 0.0)
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.1f}M"
    if val >= 1e3:
        return f"${val / 1e3:.0f}K"
    return "N/A"


def _fmt_timestamp(sec):
    s = max(0, int(round(to_float(sec, 0.0))))
    return f"{s // 60:02d}:{s % 60:02d}"


def _resolve_tp5_summary(res, display_tps=None):
    """res 또는 display_tps에서 TP5 참고 가격/도달률(%)을 일관 추출."""
    tps_list = list(display_tps or res.get("display_tps") or [])
    price = max(to_float(res.get("price"), 1.0), 1e-8)
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    if len(tps_list) >= 5 and isinstance(tps_list[4], dict):
        p5 = round(to_float(tps_list[4].get("pct"), 0.0), 1)
        px5 = to_float(tps_list[4].get("price"), price * (1.0 + p5 / 100.0))
        px5_str = str(tps_list[4].get("price_str") or _fmt_price_local(px5))
        return p5, px5_str
    raw_pcts = list(res.get("tp_pcts") or [])
    raw_tps = list(res.get("tps") or [])
    if len(raw_pcts) >= 3:
        p3 = to_float(raw_pcts[2], 20.0)
    elif len(raw_tps) >= 3 and to_float(raw_tps[2], 0.0) > price:
        p3 = ((to_float(raw_tps[2]) - price) / price) * 100.0
    else:
        p3 = 45.0 if is_long else 20.0
    p5_est = round(max(220.0 if is_long else 75.0, min(400.0 if is_long else 140.0, p3 * (4.2 if is_long else 3.8))), 1)
    px5_est = price * (1.0 + p5_est / 100.0)
    return p5_est, _fmt_price_local(px5_est)


# =============================================================================
# 3. 한국어 마스터 자막 · 다국어 TTS 사전 (포착영상 V2 — 확정 한국어 반영)
# =============================================================================
def build_signal_v2_tp_copy_bundle(tier, px_str, pct, rr, is_long=False):
    """TP1~TP5 단계별 우측 해설(영문/국문 대조) + 10개 로케일 TTS 문구 생성."""
    rr_s = f"{rr:.1f}"
    p_s = f"{pct:.1f}"
    if tier == 1:
        exp_en = f"15m/1H swing ceiling ({px_str}, {rr_s}R liquidity shelf)"
        exp_ko = f"15m·1H 직전 스윙 상단({px_str}) · {rr_s}R 첫 매물대 돌파"
        tts = {
            "en": f"TP1 reached at plus {p_s} percent, {px_str}. Detected at our {rr_s}R intraday liquidity shelf above the recent 15-minute and 1-hour swing ceiling.",
            "ko": f"1차 저항 TP1 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. 손절 대비 {rr_s}배 거리의 15분·1시간 직전 스윙 상단 첫 매물대 돌파 구간으로 감지되었습니다.",
            "ja": f"第1目標TP1に到達、検出からプラス{p_s}パーセント、{px_str}。リスク比{rr_s}倍の直近15分・1時間足スイング供給帯として検出されました。",
            "de": f"TP1 erreicht bei plus {p_s} Prozent und {px_str}: erkannt am ersten {rr_s}R Liquiditätsziel des 15m- und 1H-Swinghochs.",
            "zh_tw": f"抵達第一阻力 TP1，偵測後上漲正 {p_s}%、目標價 {px_str}，偵測為 {rr_s} 倍風報比的 15 分鐘與 1 小時前高籌碼壓力區。",
            "es": f"TP1 alcanzado en más {p_s} por ciento, {px_str}. Detectado en nuestro primer nivel de liquidez de {rr_s}R sobre el techo de 15m y 1H.",
            "ar": f"تم الوصول إلى الهدف الأول TP1 بنسبة موجب {p_s} بالمئة عند {px_str}، وقد رُصد كأول مستوى سيولة بعائد {rr_s} ضعف.",
            "fr": f"TP1 atteint à plus {p_s} pour cent, {px_str}. Détecté comme premier seuil de liquidité {rr_s}R sur 15m et 1H.",
            "ru": f"TP1 достигнут на плюс {p_s} процента, {px_str}: зафиксирован как первая полка ликвидности {rr_s}R на 15m и 1H.",
            "pt_br": f"TP1 atingido em mais {p_s} por cento, {px_str}. Detectado na primeira faixa de liquidez de {rr_s}R em 15 minutos e 1 hora.",
        }
    elif tier == 2:
        exp_en = f"1H high-volume node & pivot ({px_str}, {rr_s}R acceleration gate)"
        exp_ko = f"1H 거래량 밀집 구조벽({px_str}) · {rr_s}R 추세 가속 분기점"
        tts = {
            "en": f"TP2 arrived at plus {p_s} percent, {px_str}. Detected at the core {rr_s}R 1-hour high-volume node and acceleration pivot.",
            "ko": f"2차 저항 TP2 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 1시간봉 핵심 거래량 밀집 매물대이자 추세 가속 분기점으로 감지되었습니다.",
            "ja": f"第2目標TP2に到達、プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の1時間足出来高集中ノード突破分岐点として検出されました。",
            "de": f"TP2 erreicht bei plus {p_s} Prozent und {px_str}: erkannt am zentralen {rr_s}R Volumenknoten im Stundenchart.",
            "zh_tw": f"抵達第二阻力 TP2，偵測後距離正 {p_s}%、價位 {px_str}，偵測為 {rr_s} 倍風報比的 1 小時圖高成交密集壓力帶。",
            "es": f"TP2 alcanzado en más {p_s} por ciento, {px_str}. Detectado en la zona clave de alto volumen de 1 hora ({rr_s}R).",
            "ar": f"تم بلوغ الهدف الثاني TP2 بنسبة موجب {p_s} بالمئة عند {px_str}، وقد رُصد عند عقدة السيولة الرئيسية على إطار الساعة.",
            "fr": f"TP2 atteint à plus {p_s} pour cent, {px_str}. Détecté sur le nœud de volume majeur 1 heure avec ratio {rr_s}R.",
            "ru": f"TP2 достигнут на плюс {p_s} процента, {px_str}: определён как ключевой объёмный узел часового графика ({rr_s}R).",
            "pt_br": f"TP2 atingido em mais {p_s} por cento, {px_str}. Detectado na zona central de alto volume de 1 hora com alvo {rr_s}R.",
        }
    elif tier == 3:
        exp_en = f"4H Fibonacci 1.618 impulse target ({px_str}, {rr_s}R wave peak)"
        exp_ko = f"4H 추세 확장 Fib 1.618 목표({px_str}) · {rr_s}R 3파동 완성선"
        tts = {
            "en": f"TP3 hit at plus {p_s} percent, {px_str}. Detected at the {rr_s}R 4-hour Fibonacci 1.618 three-wave impulse completion zone.",
            "ko": f"3차 저항 TP3 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 4시간봉 추세 확장 피보나치 1.618 임펄스 완성 구간으로 감지되었습니다.",
            "ja": f"第3目標TP3に到達、プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の4時間足フィボナッチ1.618拡張目標として検出されました。",
            "de": f"TP3 erreicht bei plus {p_s} Prozent und {px_str}: erkannt als {rr_s}R Ziel der 4H-Fibonacci-1.618-Erweiterung.",
            "zh_tw": f"抵達第三阻力 TP3，偵測後距離正 {p_s}%、目標 {px_str}，偵測為 4 小時趨勢延伸黃金比例 1.618 目標位。",
            "es": f"TP3 alcanzado en más {p_s} por ciento, {px_str}. Detectado como objetivo Fibonacci 1.618 de 4 horas ({rr_s}R).",
            "ar": f"تم الوصول إلى TP3 بنسبة موجب {p_s} بالمئة عند {px_str}، وقد رُصد عند امتداد فيبوناتشي 1.618 على الأربع ساعات.",
            "fr": f"TP3 atteint à plus {p_s} pour cent, {px_str}. Détecté comme extension Fibonacci 1.618 en 4 heures ({rr_s}R).",
            "ru": f"TP3 достигнут на плюс {p_s} процента, {px_str}: зафиксирован как цель Фибоначчи 1.618 на 4H-графике ({rr_s}R).",
            "pt_br": f"TP3 atingido em mais {p_s} por cento, {px_str}. Detectado no alvo Fibonacci 1.618 em 4 horas ({rr_s}R).",
        }
    elif tier == 4:
        exp_en = f"Daily swing ceiling & Fib 2.618 ({px_str}, {rr_s}R macro pivot)"
        exp_ko = f"일봉(1D) 중기 매물대 · Fib 2.618 ({px_str}) · {rr_s}R 전환 구간"
        tts = {
            "en": f"TP4 arrived at plus {p_s} percent, {px_str}. Detected at this {rr_s}R daily chart supply ceiling and Fibonacci 2.618 pivot.",
            "ko": f"차트 확장 4차 저항 TP4 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 일봉 중기 매물대 상단과 피보나치 2.618 전환선으로 감지되었습니다.",
            "ja": f"スケール拡大でTP4到達、プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の日足中期サプライ帯・フィボナッチ2.618節目として検出されました。",
            "de": f"Zoom-Out auf TP4 bei plus {p_s} Prozent und {px_str}: erkannt am {rr_s}R Tages-Fibonacci-2.618-Pivot.",
            "zh_tw": f"放大格局抵達 TP4，偵測後距離正 {p_s}%、目標 {px_str}，偵測為日線級別中期壓力區與費波納奇 2.618 轉折位。",
            "es": f"TP4 alcanzado en más {p_s} por ciento, {px_str}. Detectado en el techo diario y pivote Fibonacci 2.618 ({rr_s}R).",
            "ar": f"تم الوصول إلى TP4 بنسبة موجب {p_s} بالمئة عند {px_str}، وقد رُصد عند مقاومة الإطار اليومي ومحور فيبوناتشي 2.618.",
            "fr": f"TP4 atteint à plus {p_s} pour cent, {px_str}. Détecté sur la zone journalière et pivot Fibonacci 2.618 ({rr_s}R).",
            "ru": f"TP4 достигнут на плюс {p_s} процента, {px_str}: выявлен на дневной зоне предложения и уровне 2.618 ({rr_s}R).",
            "pt_br": f"TP4 atingido em mais {p_s} por cento, {px_str}. Detectado na resistência diária e pivô Fibonacci 2.618 ({rr_s}R).",
        }
    else:
        exp_en = f"Weekly breakout band & Fib 3.618 ({px_str}, {rr_s}R max extension)"
        exp_ko = f"주봉(1W) 대시세 유동성 밴드 · Fib 3.618 ({px_str}) · {rr_s}R 최대 거리"
        tts = {
            "en": f"Maximum reference TP5 reached at plus {p_s} percent, {px_str}. Detected along the {rr_s}R weekly Fibonacci 3.618 macro extension band.",
            "ko": f"최종 5차 확장 TP5 도달, 감지 후 최대 거리 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 주봉 대시세 유동성 확장 구간으로 감지되었습니다.",
            "ja": f"最終第5目標TP5到達、最大距離プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の週足フィボナッチ3.618大相場拡張帯として検出されました。",
            "de": f"Maximalziel TP5 bei plus {p_s} Prozent und {px_str} erreicht: erkannt als {rr_s}R Wochen-Ausbruchszone.",
            "zh_tw": f"抵達終極延伸目標 TP5，偵測後最大距離正 {p_s}%、目標 {px_str}，偵測為週線級別 {rr_s} 倍完整擴展阻力帶。",
            "es": f"Objetivo máximo TP5 alcanzado en más {p_s} por ciento, {px_str}. Detectado como extensión semanal completa de {rr_s}R.",
            "ar": f"تم بلوغ الهدف الأقصى TP5 بنسبة موجب {p_s} بالمئة عند {px_str}، وقد رُصد كامتداد أسبوعي كامل بعائد {rr_s}R.",
            "fr": f"Objectif maximal TP5 atteint à plus {p_s} pour cent, {px_str}. Détecté comme extension hebdomadaire complète ({rr_s}R).",
            "ru": f"Максимальная цель TP5 достигнута на плюс {p_s} процента, {px_str}: определена как недельная зона расширения {rr_s}R.",
            "pt_br": f"Alvo máximo TP5 atingido em mais {p_s} por cento, {px_str}. Detectado como extensão semanal completa de {rr_s}R.",
        }

    for k_lang, val_txt in tts.items():
        assert_zero_tip_text(val_txt)
    if contains_simplified_cn(tts["zh_tw"]):
        raise ValueError(f"Simplified Chinese detected in TP{tier} zh_tw TTS copy")

    out = {"explanation_en": exp_en, "explanation_ko": exp_ko}
    for k_lang, val_txt in tts.items():
        out[f"tts_{k_lang}"] = val_txt
    return out


def build_signal_v2_segment_items(base, hz_en, hz_ko, sector, mc_str, vol_str, entry_str, sl_str, display_tps):
    """포착영상 V2 전체 11단계 자막(영문 마스터/한국어 대조) + 10개 로케일 TTS 항목 생성."""
    tp1, tp2, tp3, tp4, tp5 = display_tps[0], display_tps[1], display_tps[2], display_tps[3], display_tps[4]
    items = [
        {
            "key": "hook",
            "sub_en": f"B.C.S AI Scanner · ${base} ({hz_en}) · Scanning 15m Chart",
            "sub_ko_jp": f"${base} ({hz_ko}) 15분봉 차트 스캔 중...",
            "ko_meaning": f"[도입] ${base} ({hz_ko}) 15분봉 차트 스캔 중...",
            "tts_en": f"Bullish Coin Scanner active! Scanning {base} on the live 15-minute chart right now.",
            "tts_ko": f"비씨에스 스캐너 가동중! {base} 종목의 15분봉 실시간 차트 흐름을 스캔하고 있습니다.",
            "tts_ja": f"ビーシーエス・スキャナー稼働中！{base}の15分足リアルタイムチャートをスキャンしています。",
            "tts_de": f"Bullish Coin Scanner aktiv! Live-Scan für {base} im 15-Minuten-Chart.",
            "tts_zh_tw": f"B.C.S 掃描器運作中！正在即時掃描 {base} 15分鐘線圖表走勢。",
            "tts_es": f"¡Bullish Coin Scanner activo! Escaneando el gráfico de 15 minutos de {base} en tiempo real.",
            "tts_ar": f"ماسح بوليش كوين قيد التشغيل! نقوم الآن بفحص شارت الخمس عشرة دقيقة لعملة {base}.",
            "tts_fr": f"Bullish Coin Scanner actif ! Analyse du graphique 15 minutes de {base} en temps réel.",
            "tts_ru": f"Bullish Coin Scanner работает! Сканируем 15-минутный график {base} в реальном времени.",
            "tts_pt_br": f"Bullish Coin Scanner ativo! Escaneando o gráfico de 15 minutos de {base} em tempo real.",
        },
        {
            "key": "profile",
            "sub_en": f"Sector: {sector} · MC: {mc_str} · 24H Vol: {vol_str}",
            "sub_ko_jp": f"섹터: {sector} · 시총 {mc_str} · 24H 거래대금 {vol_str}",
            "ko_meaning": f"[종목 정보] 섹터 {sector} · 시총 {mc_str} · 24시간 거래대금 {vol_str}",
            "tts_en": f"{base} trades in the {sector} sector with {mc_str} market cap and {vol_str} 24-hour volume. Now running neural telemetry scan.",
            "tts_ko": f"{base}는 {sector} 섹터 코인으로 시가총액 {mc_str}, 24시간 거래대금 {vol_str} 규모입니다. 10대 실시간 지표를 스캔합니다.",
            "tts_ja": f"{base}は{sector}セクター、時価総額{mc_str}、24時間出来高{vol_str}。ニューラルテレメトリーを実行します。",
            "tts_de": f"{base} aus dem Sektor {sector} mit {mc_str} Marktkapitalisierung und {vol_str} Volumen.",
            "tts_zh_tw": f"{base} 屬於 {sector} 賽道，市值 {mc_str}，24小時成交額 {vol_str}，正在掃描核心數據。",
            "tts_es": f"{base} pertenece al sector {sector} con {mc_str} de capitalización y {vol_str} de volumen en 24 horas.",
            "tts_ar": f"تتداول {base} في قطاع {sector} بقيمة سوقية {mc_str} وحجم تداول {vol_str} خلال 24 ساعة.",
            "tts_fr": f"{base} évolue dans le secteur {sector} avec {mc_str} de capitalisation et {vol_str} de volume sur 24 heures.",
            "tts_ru": f"{base} относится к сектору {sector} с капитализацией {mc_str} и суточным объёмом {vol_str}.",
            "tts_pt_br": f"{base} atua no setor {sector} com valor de mercado de {mc_str} e volume de {vol_str} em 24 horas.",
        },
        {
            "key": "zone",
            "sub_en": f"Detected {entry_str} · Strategy Invalidation {sl_str}",
            "sub_ko_jp": f"감지가격 {entry_str} 확정 · 하단 전략 무효화(SL) {sl_str}",
            "ko_meaning": f"[감지·SL] 감지가격 {entry_str} 확정 · 하단 전략 무효화(SL) {sl_str}",
            "tts_en": f"Scan locked at {entry_str}! Strategy Invalidation floor is fixed at {sl_str}. Now tracking resistance levels step by step.",
            "tts_ko": f"감지가격 {entry_str} 스캔 완료! 하단 전략 무효화 기준선 {sl_str} 고정 후 1차 저항선부터 순서대로 추적합니다.",
            "tts_ja": f"検出確定 {entry_str}！戦略無効化ライン{sl_str}を固定し、各レジスタンス帯を順に確認します。",
            "tts_de": f"Erkennung bestätigt bei {entry_str}, Invalidierung bei {sl_str}.",
            "tts_zh_tw": f"確認偵測價位 {entry_str}！下方策略失效止損線鎖定於 {sl_str}，依序追蹤上方阻力目標。",
            "tts_es": f"¡Escaneo confirmado en {entry_str}! Nivel de invalidación fijado en {sl_str}. Ahora trazamos las resistencias.",
            "tts_ar": f"تم تأكيد الرصد عند {entry_str}! وتم تثبيت خط الإبطال الاستراتيجي عند {sl_str}.",
            "tts_fr": f"Scan verrouillé à {entry_str} ! Seuil d'invalidation fixé à {sl_str}. Traçage des résistances en cours.",
            "tts_ru": f"Сканирование завершено на {entry_str}! Уровень инвалидации зафиксирован на {sl_str}.",
            "tts_pt_br": f"Escaneamento travado em {entry_str}! Linha de invalidação fixada em {sl_str}. Mapeando resistências agora.",
        },
    ]

    for idx_t, lv in enumerate((tp1, tp2, tp3, tp4, tp5), start=1):
        sub_prefix = f"TP{idx_t} Arrived · +{lv['pct']:.1f}% Max Distance ({lv['price_str']})" if idx_t == 5 else f"TP{idx_t} Arrived · +{lv['pct']:.1f}% Distance ({lv['price_str']})"
        ko_tag = "차트 확장 4차 저항" if idx_t == 4 else ("5차 확장" if idx_t == 5 else f"{idx_t}차 저항")
        tp_item = {
            "key": f"tp{idx_t}",
            "tier": idx_t,
            "sub_en": f"{sub_prefix} · {lv['explanation_en']}",
            "sub_ko_jp": f"{ko_tag} TP{idx_t} 도달 +{lv['pct']:.1f}% ({lv['price_str']}) · {lv['explanation_ko']}",
            "ko_meaning": f"[{ko_tag} 도달] +{lv['pct']:.1f}% ({lv['price_str']}) · {lv['explanation_ko']}",
        }
        for k_lang in ALL_KNOWN_LOCALE_KEYS:
            tp_item[f"tts_{k_lang}"] = lv.get(f"tts_{k_lang}") or lv["tts_en"]
        items.append(tp_item)

    items.extend([
        {
            "key": "summary",
            "sub_en": f"TP1-TP5 Scanner Result Outputs · {entry_str} -> {tp5['price_str']} (+{tp5['pct']:.1f}%)",
            "sub_ko_jp": f"감지 후 TP1~TP5 도달 스캐너 결과값 · {entry_str} -> {tp5['price_str']} (+{tp5['pct']:.1f}%)",
            "ko_meaning": f"[스캐너 결과값] 감지 후 TP1~TP5 도달 스캐너 결과값 ({entry_str} -> {tp5['price_str']}, +{tp5['pct']:.1f}%)",
            "tts_en": f"Here are the scanner output levels for {base}, reaching up to plus {tp5['pct']:.1f} percent after detection.",
            "tts_ko": f"{base} 종목의 감지 후 플러스 {tp5['pct']:.1f}퍼센트까지 스캐너 결과값 데이터 입니다.",
            "tts_ja": f"{base}の検出後プラス{tp5['pct']:.1f}パーセントまでのスキャナー結果データです。",
            "tts_de": f"Hier sind die Scanner-Ergebniswerte für {base} bis plus {tp5['pct']:.1f} Prozent nach Erkennung.",
            "tts_zh_tw": f"以上為 {base} 偵測後延伸至正 {tp5['pct']:.1f}% 的掃描器結果參考數據。",
            "tts_es": f"Estos son los resultados del escáner para {base}, hasta más {tp5['pct']:.1f} por ciento tras la detección.",
            "tts_ar": f"هذه هي مخرجات الماسح لعملة {base} والتي تصل إلى موجب {tp5['pct']:.1f} بالمئة بعد الرصد.",
            "tts_fr": f"Voici les résultats du scanner pour {base}, atteignant plus {tp5['pct']:.1f} pour cent après détection.",
            "tts_ru": f"Таковы расчётные ориентиры сканера по {base} вплоть до плюс {tp5['pct']:.1f} процента от точки обнаружения.",
            "tts_pt_br": f"Estes são os dados de resultado do scanner para {base}, chegando a mais {tp5['pct']:.1f} por cento após a detecção.",
        },
        {
            "key": "teaser",
            "sub_en": "The scanner conditions that detected this coin will be revealed in our upcoming result video! 🔒 Subscribe & Turn on Notifications 🔔",
            "sub_ko_jp": "이 종목이 스캐너에 감지된 조건은 추후 영상으로 업로드 예정입니다! 🔒 팔로우 + 알림설정 해주세요 🔔",
            "ko_meaning": "[조건 비공개 예고] 감지 조건은 추후 결과 영상에서 최초 공개! 구독·팔로우 + 알림설정 유도",
            "tts_en": f"The exact scanner conditions that spotted {base} will be revealed in our upcoming result video! Subscribe and turn on notifications!",
            "tts_ko": f"이 종목이 스캐너에 감지된 정확한 조건은 추후 결과 영상에서 최초 공개 예정입니다! 팔로우와 알림 설정 잊지 마세요!",
            "tts_ja": f"この銘柄が検出された正確な条件は、今後の結果動画で初公開予定です！フォローと通知オンをお忘れなく！",
            "tts_de": f"Die genauen Scanner-Bedingungen werden in unserem kommenden Ergebnisvideo enthüllt! Abonnieren und Glocke aktivieren!",
            "tts_zh_tw": f"這個幣種被掃描器偵測到的關鍵條件，將在後續成果影片中首度公開！記得訂閱並開啟小鈴鐺！",
            "tts_es": f"¡Las condiciones exactas que detectaron a {base} se revelarán en nuestro próximo video de resultados! Suscríbete y activa la campanita.",
            "tts_ar": f"سيتم الكشف عن شروط الرصد الدقيقة لعملة {base} في فيديو النتائج القادم! اشترك وفعّل جرس التنبيهات.",
            "tts_fr": f"Les conditions exactes qui ont détecté {base} seront révélées dans notre prochaine vidéo de résultats ! Abonnez-vous.",
            "tts_ru": f"Точные условия сканера, нашедшие {base}, будут раскрыты в следующем итоговом видео! Подпишитесь и включите уведомления.",
            "tts_pt_br": f"As condições exatas que detectaram {base} serão reveladas no próximo vídeo de resultados! Inscreva-se e ative o sininho.",
        },
        {
            "key": "exit",
            "sub_en": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · Scanner Data Output Simulation (NFA)",
            "sub_ko_jp": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · 스캐너 데이터 결과값 시뮬레이션 (NFA)",
            "ko_meaning": "[아웃트로] 스캐너 데이터 결과값 시뮬레이션 안내 (투자 권유 아님 · NFA)",
            "tts_en": "Bullish Coin Scanner. See you on the next breakout.",
            "tts_ko": "비씨에스 스캐너! 다음 실시간 포착 브리핑으로 돌아오겠습니다.",
            "tts_ja": "ビーシーエス・スキャナー！次のブレイクアウト速報をお楽しみに。",
            "tts_de": "Bullish Coin Scanner. Bis zum nächsten Breakout!",
            "tts_zh_tw": "B.C.S 牛市掃描器，我們下次突破見！",
            "tts_es": "Bullish Coin Scanner. Nos vemos en la próxima ruptura.",
            "tts_ar": "ماسح بوليش كوين. نراكم في الاختراق القادم.",
            "tts_fr": "Bullish Coin Scanner. À très vite pour la prochaine cassure.",
            "tts_ru": "Bullish Coin Scanner. До встречи на следующем пробое.",
            "tts_pt_br": "Bullish Coin Scanner. Até o próximo rompimento.",
        },
    ])

    for it in items:
        assert_zero_tip_text(it["sub_en"])
        assert_zero_tip_text(it["sub_ko_jp"])
        for k_lang in ALL_KNOWN_LOCALE_KEYS:
            assert_zero_tip_text(it[f"tts_{k_lang}"])
        if contains_simplified_cn(it["tts_zh_tw"]):
            raise ValueError(f"Simplified Chinese detected in {it['key']} zh_tw script")
    return items


# =============================================================================
# 4. X (영어 원문 · 해시태그 최대 2개) · Rumble (영어 원문) · 텔레그램 한국어 관리 양식
# =============================================================================
def _normalize_hashtag_token(base_coin):
    cleaned = re.sub(r"[^A-Za-z0-9]", "", str(base_coin or "").upper())
    if not cleaned or cleaned[0].isdigit():
        return "#Altcoin"
    return f"#{cleaned}"


def build_v2_x_post_message(res, display_tps=None):
    """
    [V2 X 포스팅 원문 — A3 통일안]
    - 감지가격 + 최대 결과값 TP5(%) + 영상 확인 + 해시태그 최대 2개
    - 팁/후원 0% · 조건 스포일러 없음 · 순수 영어
    """
    base = _base_coin(res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(res.get("symbol") or f"{base}USDT").upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    price = to_float(res.get("price"))
    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    tp5_pct, tp5_px_str = _resolve_tp5_summary(res, display_tps=display_tps)

    prefix = "[Long-Term Strategy] " if is_long else ""
    primary_tag = _normalize_hashtag_token(base)
    hashtags = f"{primary_tag} #Crypto" if primary_tag != "#Crypto" else "#Crypto #Altcoin"

    msg = (
        f"🔺 {prefix}${base} ({symbol}) | {BRAND_FULL} Live Detection\n\n"
        f"- Detected Price: {_fmt_price_local(e_low)} ~ {_fmt_price_local(e_high)} USDT\n"
        f"- Max Reference Result (TP5): +{tp5_pct:.1f}% ({tp5_px_str})\n\n"
        "Check the full details in the video!\n"
        "Did you find these scanner outputs helpful?\n\n"
        f"{hashtags}\n\n"
        f"{X_DISCLAIMER_EN_COPY}"
    )
    assert_zero_tip_text(msg)
    if count_hashtags(msg) > 2:
        raise ValueError(f"X post hashtag limit exceeded (>2): {count_hashtags(msg)}")
    return msg


def build_v2_rumble_signal_post_message(res, display_tps=None):
    """
    [V2 Rumble 영문 업로드 복사 양식 — A3 통일안 & 한국어 대조]
    - 감지가격 + 최대 결과값 TP5(%) + 영상 확인 유도 + 순수 영어 + 팁 0%
    """
    base = _base_coin(res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(res.get("symbol") or f"{base}USDT").upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    price = to_float(res.get("price"))
    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    tp5_pct, tp5_px_str = _resolve_tp5_summary(res, display_tps=display_tps)

    title_prefix = "[Long-Term] " if is_long else ""
    long_prefix = "[Long-Term Strategy Detected]\n" if is_long else ""
    rumble_title = f"{title_prefix}${base} ({symbol}) {BRAND_FULL} Live Detection | Max TP5 +{tp5_pct:.1f}% Result Map"
    hashtags_en = f"#{base} #Crypto #Altcoin #Bybit #CryptoScanner #ChartAnalysis #BCS"
    rumble_desc = (
        f"{long_prefix}"
        f"🔺 Detected on the {BRAND_FULL} ({BRAND_NAME})\n\n"
        f"${base} ({symbol})\n"
        f"- Detected Price: {_fmt_price_local(e_low)} ~ {_fmt_price_local(e_high)} USDT\n"
        f"- Max Reference Result (TP5): +{tp5_pct:.1f}% ({tp5_px_str})\n\n"
        "Check the full details in this video!\n"
        "Did you find these scanner outputs helpful?\n\n"
        f"{hashtags_en}\n\n"
        f"{RUMBLE_DISCLAIMER_EN_COPY}"
    )
    assert_zero_tip_text(rumble_title)
    assert_zero_tip_text(rumble_desc)

    telegram_html = (
        f"<b>📺 [Rumble 영문 업로드 1탭 복사 · ${html.escape(base)}]</b>\n"
        f"• 사용 영상: X·럼블·유튜브 공용 영문차트 마스터 (영어 음성)\n"
        f"• 업로드 주소: https://rumble.com/upload.php\n\n"
        f"<b>1) 제목 (터치 복사)</b>\n<code>{html.escape(rumble_title)}</code>\n\n"
        f"<b>2) 본문 설명 (터치 복사)</b>\n<pre>{html.escape(rumble_desc)}</pre>"
    )
    return {
        "title_en": rumble_title,
        "description_en": rumble_desc,
        "telegram_html": telegram_html,
    }


def build_v2_youtube_signal_post_message(res, display_tps=None, recipe_doc=None, chapters=None):
    """[V2 YouTube 영문 업로드 1탭 복사 양식] Rumble과 동일한 제목(<code>)/본문(<pre>) 복사 지원."""
    rec = dict(recipe_doc) if isinstance(recipe_doc, dict) else {}
    base = _base_coin(rec.get("base_coin") or res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(rec.get("symbol") or res.get("symbol") or f"{base}USDT").upper()
    price = to_float(rec.get("price") or res.get("price"), 1.0)
    e_low = to_float(rec.get("entry_low") or res.get("entry_low"), price * 0.9970)
    e_high = to_float(rec.get("entry_high") or res.get("entry_high"), price * 1.0015)

    eff_tps = list(display_tps or rec.get("display_tps") or res.get("display_tps") or [])
    if len(eff_tps) < 5:
        tp5_pct, tp5_px_str = _resolve_tp5_summary(res, display_tps=display_tps)
        while len(eff_tps) < 4:
            eff_tps.append({"pct": 0.0, "price_str": _fmt_price_local(price)})
        eff_tps.append({"pct": tp5_pct, "price_str": tp5_px_str})

    eff_chapters = list(chapters or rec.get("chapters") or [])
    if not eff_chapters:
        eff_chapters = [
            {"t": 0.0, "label_en": f"15m Live Candle Scan · ${base}"},
            {"t": 16.0, "label_en": "AI Neural Engine & 10-Node Telemetry"},
            {"t": 21.6, "label_en": "Detection Zone & Strategy Invalidation"},
            {"t": 36.0, "label_en": "TP1-TP5 Arrival & Reason Breakdown"},
            {"t": 84.0, "label_en": "Full Map & Secret Reveal Teaser"},
        ]

    meta_in = {
        "symbol": symbol,
        "base_coin": base,
        "price": price,
        "entry_low": e_low,
        "entry_high": e_high,
        "display_tps": eff_tps,
        "chapters": eff_chapters,
    }
    en_meta = build_signal_youtube_meta_dict(meta_in, langs=("en",))["en"]
    yt_title = en_meta["title"]
    yt_desc = en_meta["description"]
    assert_zero_tip_text(yt_title)
    assert_zero_tip_text(yt_desc)

    telegram_html = (
        f"<b>▶️ [YouTube 영문 업로드 1탭 복사 · ${html.escape(base)}]</b>\n"
        f"• 사용 영상: X·럼블·유튜브 공용 영문차트 마스터 (영어 원본 · 9개국 메타 지원)\n"
        f"• 업로드 주소: https://studio.youtube.com\n\n"
        f"<b>1) 제목 (터치 복사)</b>\n<code>{html.escape(yt_title)}</code>\n\n"
        f"<b>2) 본문 설명 (터치 복사)</b>\n<pre>{html.escape(yt_desc[:3000])}</pre>"
    )
    return {
        "title_en": yt_title,
        "description_en": yt_desc,
        "tags": list(en_meta.get("tags") or []),
        "telegram_html": telegram_html,
    }


def build_v2_telegram_signal_bundle(
    res, duration_sec=102.0, snapshot_path="", recipe_path="", display_tps=None, recipe_doc=None
):
    """텔레그램 관리자 알림(100% 한국어 안내 + X 버튼 + Rumble/YouTube 1탭 영문 복사) 패키지."""
    rec_loaded = dict(recipe_doc) if isinstance(recipe_doc, dict) else None
    if rec_loaded is None and recipe_path:
        try:
            with open(recipe_path, "r", encoding="utf-8") as rf:
                loaded_obj = json.load(rf)
            if isinstance(loaded_obj, dict):
                rec_loaded = loaded_obj
        except Exception:
            rec_loaded = None

    base = _base_coin(res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(res.get("symbol") or f"{base}USDT").upper()
    x_en_text = build_v2_x_post_message(res, display_tps=display_tps)
    rumble_pack = build_v2_rumble_signal_post_message(res, display_tps=display_tps)
    youtube_pack = build_v2_youtube_signal_post_message(res, display_tps=display_tps, recipe_doc=rec_loaded)
    dur_s = round(to_float(duration_sec, 102.0), 1)
    lang_summary = ", ".join(LOCALE_SPEC_BY_KEY[k]["yt_code"] for k in SIGNAL_YOUTUBE_ACTIVE_LANGS)

    video_caption_ko = (
        f"🎬 [포착영상 V2 · 공용 영문차트 마스터] ${base} ({symbol})\n"
        f"• 공용 용도: X / Rumble / YouTube 원본 (1920x1080 · {dur_s:.1f}s · 영어 음성 en-US)\n"
        f"• 유튜브 다국어 오디오/메타(9종): {lang_summary} (썸네일 영문 1종 통일 · 하트 황소봇)"
    )
    x_guide_ko = (
        f"🐦 <b>[X 영문 포스팅 원문 · ${html.escape(base)}]</b>\n"
        f"• 규칙 적용: 영어 원문 + 감지가격/최대 TP5% + 해시태그 {count_hashtags(x_en_text)}개(최대 2개 제한)\n"
        f"<pre>{html.escape(x_en_text)}</pre>"
    )
    meta_paths_note = ""
    if snapshot_path or recipe_path:
        meta_paths_note = f"\n• 스냅샷/레시피: {snapshot_path} | {recipe_path}"
    return {
        "video_caption_ko": video_caption_ko + meta_paths_note,
        "x_post_en": x_en_text,
        "x_guide_ko_html": x_guide_ko,
        "rumble_title_en": rumble_pack["title_en"],
        "rumble_description_en": rumble_pack["description_en"],
        "rumble_guide_ko_html": rumble_pack["telegram_html"],
        "youtube_title_en": youtube_pack["title_en"],
        "youtube_description_en": youtube_pack["description_en"],
        "youtube_guide_ko_html": youtube_pack["telegram_html"],
    }


# =============================================================================
# 5. 통합 영문 썸네일 카피 (포착 · 3종목 · 탑2) & 유튜브 9개 활성 로케일 메타
#    - 썸네일은 A2/사용자 확정: 3종 모두 영문 1장 통일 + AI 황소봇(heart 표정)
# =============================================================================
def get_signal_thumbnail_copy(lang_key="en", tp5_pct=0.0):
    """포착영상 썸네일 영문 통일 카피 (티커 + TP5% + 하트 황소봇 + 블리쉬 코인 스캐너 문구)."""
    tp5_pct_f = to_float(tp5_pct, 0.0)
    has_pct = tp5_pct_f > 0
    return {
        "kicker": "BULLISH COIN SCANNER",
        "tp_line": f"MAX RESULT TP5 +{tp5_pct_f:.0f}%" if has_pct else "TP1-TP5 SCANNER RESULT MAP",
        "mystery": "Detection Conditions Revealed Next Video!",
        "ko_note": "블리쉬 코인 스캐너 (감지 조건 추후 결과 영상 공개)",
        "bull_mood": "heart",
        "rtl": False,
    }


def build_signal_youtube_meta_dict(recipe_doc, langs=SIGNAL_YOUTUBE_ACTIVE_LANGS):
    """포착영상 V2용 다국어 YouTube 메타(A1+A3 통일: 감지가격 + 최대 결과값 TP5% + 조건 추후 공개 + 챕터)."""
    base = _base_coin(recipe_doc.get("base_coin") or recipe_doc.get("symbol"))
    symbol = str(recipe_doc.get("symbol") or f"{base}USDT")
    price = to_float(recipe_doc.get("price"), 1.0)
    e_low = to_float(recipe_doc.get("entry_low"), price * 0.9970)
    e_high = to_float(recipe_doc.get("entry_high"), price * 1.0015)
    e_low_s, e_high_s = _fmt_price_local(e_low), _fmt_price_local(e_high)
    tps = list(recipe_doc.get("display_tps") or [])
    tp5_pct = to_float(tps[4].get("pct"), 0.0) if len(tps) >= 5 else 0.0
    tp5_px_s = str(tps[4].get("price_str") or _fmt_price_local(price * (1.0 + tp5_pct / 100.0))) if len(tps) >= 5 else _fmt_price_local(price)
    chapters = list(recipe_doc.get("chapters") or [])
    ts_lines = "\n".join(f"{_fmt_timestamp(c.get('t', 0))} {c.get('label_en', '')}" for c in chapters)

    all_meta = {
        "en": {
            "locale": "en-US",
            "yt_code": "en",
            "title": f"${base}USDT.P Live Detection · Max Result TP5 (+{tp5_pct:.0f}% Ref) | {BRAND_NAME}",
            "description": (
                f"Live scanner detection alert on ${base}USDT.P ({symbol}).\n"
                f"- Detected Price: {e_low_s} ~ {e_high_s} USDT\n"
                f"- Max Reference Result (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"Check the full 15m chart progression inside this video.\n"
                f"The exact scanner conditions that detected this coin will be revealed in our upcoming result video! Subscribe and turn on notifications.\n\n"
                f"Chapters:\n{ts_lines}\n\n"
                f"Scanner data output simulation only. Not financial advice (NFA). Follow {WATERMARK_HANDLE}."
            ),
            "tags": [base, symbol, "Crypto", "Bybit", "Futures", "Altcoin", "CryptoScanner", BRAND_NAME],
            "ko_summary": f"${base} 영문 원본 (감지가격 + 최대 결과값 TP5 +{tp5_pct:.0f}% · 조건 추후 공개)",
        },
        "ja": {
            "locale": "ja-JP",
            "yt_code": "ja",
            "title": f"${base}USDT.P 速報 · 最大目標値 TP5 (+{tp5_pct:.0f}% 参考) | {BRAND_NAME}",
            "description": (
                f"${base}USDT.P ({symbol}) リアルタイム検出アラート。\n"
                f"- 検出価格帯: {e_low_s} ~ {e_high_s} USDT\n"
                f"- 最大参考結果値 (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"詳細な15分足チャート推移は動画本編をご確認ください。\n"
                f"この銘柄がスキャナーに検出された正確な条件は、今後の結果動画で初公開予定です！チャンネル登録と通知オンをお忘れなく。\n\n"
                f"チャプター:\n{ts_lines}\n\n"
                f"スキャナーデータのシミュレーションであり投資助言ではありません(NFA)。{WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "仮想通貨", "バイビット", "アルトコイン", "テクニカル分析", BRAND_NAME],
            "ko_summary": f"${base} 일본어 (ja-JP · 1군)",
        },
        "de": {
            "locale": "de-DE",
            "yt_code": "de",
            "title": f"${base}USDT.P Live-Signal · Maximalwert TP5 (+{tp5_pct:.0f}% Ref.) | {BRAND_NAME}",
            "description": (
                f"Live-Scanner-Erkennung für ${base}USDT.P ({symbol}).\n"
                f"- Erkannter Preis: {e_low_s} ~ {e_high_s} USDT\n"
                f"- Maximaler Referenzwert (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"Sieh dir den vollständigen 15m-Chartverlauf im Video an.\n"
                f"Die genauen Scanner-Bedingungen werden im kommenden Ergebnisvideo enthüllt! Jetzt abonnieren und Glocke aktivieren.\n\n"
                f"Kapitel:\n{ts_lines}\n\n"
                f"Nur Scanner-Datensimulation. Keine Anlageberatung (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Krypto", "Bybit", "Futures", "Chartanalyse", "Altcoin", BRAND_NAME],
            "ko_summary": f"${base} 독일어 (de-DE · 1군)",
        },
        "zh_tw": {
            "locale": "zh-TW",
            "yt_code": "zh-TW",
            "title": f"${base}USDT.P 即時偵測 · 最大參考目標 TP5 (+{tp5_pct:.0f}%) | {BRAND_NAME}",
            "description": (
                f"${base}USDT.P ({symbol}) 掃描器即時偵測播報。\n"
                f"- 偵測價位區間：{e_low_s} ~ {e_high_s} USDT\n"
                f"- 最大參考結果值 (TP5)：+{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"完整 15 分鐘 K 線走勢請見影片內容。\n"
                f"此幣種被掃描器偵測到的關鍵條件，將於後續成果影片首度公開！歡迎訂閱並開啟通知。\n\n"
                f"章節時間軸：\n{ts_lines}\n\n"
                f"純屬量化數據模擬，不構成任何投資建議 (NFA)。{WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "加密貨幣", "Bybit", "合約交易", "技術分析", "山寨幣", BRAND_NAME],
            "ko_summary": f"${base} 번체 중국어 (zh-TW · 1군 · 간체 금지)",
        },
        "es": {
            "locale": "es-419",
            "yt_code": "es-419",
            "title": f"Alerta ${base}USDT.P · Resultado Máx. TP5 (+{tp5_pct:.0f}% Ref.) | {BRAND_NAME}",
            "description": (
                f"Alerta de detección en tiempo real para ${base}USDT.P ({symbol}).\n"
                f"- Precio detectado: {e_low_s} ~ {e_high_s} USDT\n"
                f"- Resultado máximo de referencia (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"Revisa el desarrollo completo del gráfico de 15m en este video.\n"
                f"¡Las condiciones exactas de detección se revelarán en el próximo video de resultados! Suscríbete y activa las notificaciones.\n\n"
                f"Capítulos:\n{ts_lines}\n\n"
                f"Solo simulación de datos del escáner. No es asesoramiento financiero (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Cripto", "Bybit", "Futuros", "AnalisisTecnico", "Altcoins", BRAND_NAME],
            "ko_summary": f"${base} 스페인어 (es-419 / es-MX · 2군)",
        },
        "ar": {
            "locale": "ar-XA",
            "yt_code": "ar",
            "title": f"رصد ${base}USDT.P · أقصى نتيجة مرجعية TP5 (+{tp5_pct:.0f}%) | {BRAND_NAME}",
            "description": (
                f"تنبيه رصد مباشر لعملة ${base}USDT.P ({symbol}).\n"
                f"- سعر الرصد: {e_low_s} ~ {e_high_s} USDT\n"
                f"- أقصى نتيجة مرجعية (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"شاهد تفاصيل حركة شارت 15 دقيقة كاملة داخل الفيديو.\n"
                f"سيتم الكشف عن شروط الرصد الدقيقة في فيديو النتائج القادم! اشترك وفعّل جرس التنبيهات.\n\n"
                f"الفصول:\n{ts_lines}\n\n"
                f"محاكاة بيانات الماسح فقط وليست نصيحة استثمارية (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "كريبتو", "عملات_رقمية", "بايبت", "تحليل_فني", BRAND_NAME],
            "ko_summary": f"${base} 아랍어 (ar-XA / ar-SA · 2군)",
        },
        "fr": {
            "locale": "fr-FR",
            "yt_code": "fr",
            "title": f"Alerte ${base}USDT.P · Résultat Max TP5 (+{tp5_pct:.0f}% Réf.) | {BRAND_NAME}",
            "description": (
                f"Alerte de détection en direct sur ${base}USDT.P ({symbol}).\n"
                f"- Prix détecté : {e_low_s} ~ {e_high_s} USDT\n"
                f"- Résultat maximal de référence (TP5) : +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"Découvrez l'évolution complète du graphique 15m dans cette vidéo.\n"
                f"Les conditions exactes du scanner seront révélées dans notre prochaine vidéo de résultats ! Abonnez-vous.\n\n"
                f"Chapitres:\n{ts_lines}\n\n"
                f"Simulation de données uniquement. Ceci n'est pas un conseil financier (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Crypto", "Bybit", "Futures", "AnalyseTechnique", "Altcoin", BRAND_NAME],
            "ko_summary": f"${base} 프랑스어 (fr-FR · 2군)",
        },
        "ru": {
            "locale": "ru-RU",
            "yt_code": "ru",
            "title": f"Сигнал ${base}USDT.P · Макс. результат TP5 (+{tp5_pct:.0f}%) | {BRAND_NAME}",
            "description": (
                f"Живой сигнал сканера по ${base}USDT.P ({symbol}).\n"
                f"- Цена обнаружения: {e_low_s} ~ {e_high_s} USDT\n"
                f"- Максимальный ориентир (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"Полную динамику 15-минутного графика смотрите в видео.\n"
                f"Точные условия срабатывания сканера будут раскрыты в следующем итоговом видео! Подпишитесь и включите уведомления.\n\n"
                f"Таймкоды:\n{ts_lines}\n\n"
                f"Только симуляция данных сканера. Не является финансовой рекомендацией (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Крипто", "Bybit", "Фьючерсы", "Теханализ", "Альткоины", BRAND_NAME],
            "ko_summary": f"${base} 러시아어 (ru-RU · 3군)",
        },
        "pt_br": {
            "locale": "pt-BR",
            "yt_code": "pt-BR",
            "title": f"Alerta ${base}USDT.P · Resultado Máx. TP5 (+{tp5_pct:.0f}% Ref.) | {BRAND_NAME}",
            "description": (
                f"Alerta de detecção ao vivo em ${base}USDT.P ({symbol}).\n"
                f"- Preço detectado: {e_low_s} ~ {e_high_s} USDT\n"
                f"- Resultado máximo de referência (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"Confira a evolução completa do gráfico de 15m no vídeo.\n"
                f"As condições exatas de detecção serão reveladas no próximo vídeo de resultados! Inscreva-se e ative o sininho.\n\n"
                f"Capítulos:\n{ts_lines}\n\n"
                f"Apenas simulação de dados do scanner. Não é recomendação financeira (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Cripto", "Bybit", "Futuros", "AnaliseTecnica", "Altcoins", BRAND_NAME],
            "ko_summary": f"${base} 포르투갈어 브라질 (pt-BR · 3군)",
        },
        "ko": {
            "locale": "ko-KR",
            "yt_code": "ko",
            "title": f"${base}USDT.P 실시간 포착 · 최대 결과값 TP5 (+{tp5_pct:.0f}% 참고) | {BRAND_NAME}",
            "description": (
                f"${base}USDT.P ({symbol}) 실시간 스캐너 포착 브리핑입니다.\n"
                f"- 감지가격: {e_low_s} ~ {e_high_s} USDT\n"
                f"- 최대 결과값 (TP5): +{tp5_pct:.1f}% ({tp5_px_s})\n\n"
                f"자세한 15분봉 실시간 차트 흐름은 영상에서 확인하시고,\n"
                f"이 종목이 스캐너에 감지된 정확한 조건은 추후 결과 영상에서 최초 공개 예정입니다! 구독과 알림 설정 부탁드립니다.\n\n"
                f"타임라인:\n{ts_lines}\n\n"
                f"본 영상은 투자 권유가 아닌 스캐너 데이터 결과값 시뮬레이션입니다(NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "바이비트", "알트코인", "선물차트", "스캐너", BRAND_NAME],
            "ko_summary": f"${base} 한국어 기준",
        },
    }

    selected = {}
    for lang_key in langs:
        blk = dict(all_meta.get(lang_key) or all_meta["en"])
        assert_zero_tip_text(blk["title"])
        assert_zero_tip_text(blk["description"])
        if lang_key == "zh_tw" and contains_simplified_cn(blk["title"] + blk["description"]):
            raise ValueError("Simplified Chinese character detected in zh_tw metadata")
        selected[lang_key] = blk
    return selected


# =============================================================================
# 6. 주간 3종목(TOP 3) · 탑2(Monday) 다국어 더빙 / X / Rumble / YouTube 메타 빌더
# =============================================================================
def _weekly_multi_tts_fill(sg, mode, date_str="", sym_txt="", base="", peak=0.0, sl_p=0.0, mfe=0.0, post_hi=0.0, score=90, c_track="", btc_1h=0.0, lesson_en="", atype=""):
    """주간 TOP3 / Monday 세그먼트에 2·3군 다국어(es/ar/fr/ru/pt_br) TTS 문구 확장 주입."""
    key = str(sg.get("key") or "")
    out = dict(sg)
    if mode == "top3":
        if key == "intro":
            extra = {
                "es": f"¡TOP 3 de Bullish Coin Scanner: {sym_txt}! Hoy revelamos las condiciones exactas al llegar a TP3.",
                "ar": f"أفضل ثلاث عملات في ماسح بوليش كوين: {sym_txt}! نكشف اليوم شروط الرصد عند الوصول إلى TP3.",
                "fr": f"TOP 3 de Bullish Coin Scanner : {sym_txt} ! Révélation des conditions exactes dès que TP3 est atteint.",
                "ru": f"Топ-3 лучших сигналов Bullish Coin Scanner: {sym_txt}! Раскрываем точные условия входа при достижении TP3.",
                "pt_br": f"TOP 3 do Bullish Coin Scanner: {sym_txt}! Hoje revelamos as condições exatas ao atingir o TP3.",
            }
        elif key.endswith("_before"):
            extra = {
                "es": f"{base}, alcanzando un pico de más {peak:.1f} por ciento. Aquí está la captura Before original.",
                "ar": f"عملة {base} التي حققت قمة موجب {peak:.1f} بالمئة، وهذه هي لقطة ما قبل الانطلاق.",
                "fr": f"{base}, avec un pic à plus {peak:.1f} pour cent. Voici le graphique initial avant détection.",
                "ru": f"{base}, показавший пик плюс {peak:.1f} процента. Исходный график в момент срабатывания сканера.",
                "pt_br": f"{base}, alcançando pico de mais {peak:.1f} por cento. Veja o gráfico original no momento da detecção.",
            }
        elif key.endswith("_replay"):
            extra = {
                "es": f"Repetición real de velas de {base}, superando TP1, TP2 y TP3 hasta más {peak:.1f} por ciento.",
                "ar": f"إعادة عرض الشموع الحية لعملة {base} وتجاوز TP1 وTP2 وTP3 حتى موجب {peak:.1f} بالمئة.",
                "fr": f"Replay réel des bougies sur {base}, franchissant TP1, TP2 et TP3 jusqu'à plus {peak:.1f} pour cent.",
                "ru": f"Реальный повтор свечей {base}: пробой TP1, TP2 и TP3 вплоть до плюс {peak:.1f} процента.",
                "pt_br": f"Replay real dos candles de {base}, rompendo TP1, TP2 e TP3 até mais {peak:.1f} por cento.",
            }
        elif key.endswith("_reveal"):
            extra = {
                "es": f"¡TP3 alcanzado, condiciones reveladas! {base} activó {c_track} con puntuación {score}.",
                "ar": f"تم بلوغ TP3 وكشف الشروط! عملة {base} رُصدت عبر {c_track} بدرجة {score}.",
                "fr": f"TP3 atteint, conditions dévoilées ! {base} déclenché via {c_track} avec un score de {score}.",
                "ru": f"TP3 достигнут, условия раскрыты! {base} сработал по стратегии {c_track} с рейтингом {score}.",
                "pt_br": f"TP3 atingido, condições reveladas! {base} disparou via {c_track} com pontuação {score}.",
            }
        else:
            extra = {
                "es": "Estos fueron los 3 mejores resultados del ciclo. Suscríbete y activa las alertas para el próximo aviso.",
                "ar": "كانت هذه أفضل ثلاث نتائج لهذا الأسبوع. اشترك وفعّل التنبيهات لمتابعة الإشارة القادمة.",
                "fr": "Voici nos 3 meilleures performances du cycle. Abonnez-vous et activez les alertes.",
                "ru": "Это был разбор топ-3 монет цикла. Подпишитесь и включите уведомления перед следующим сигналом.",
                "pt_br": "Estes foram os 3 maiores destaques do ciclo. Inscreva-se e ative o sino para os próximos alertas.",
            }
    else:
        if key == "intro":
            extra = {
                "es": f"Resumen semanal del lunes ({date_str}): TOP 2 ganadores y 2 lecciones de gestión.",
                "ar": f"المراجعة الأسبوعية ليوم الاثنين ({date_str}): أفضل عملتين ودرسان في إدارة المخاطر.",
                "fr": f"Revue hebdomadaire du lundi ({date_str}) : TOP 2 gagnants et 2 leçons d'invalidation.",
                "ru": f"Понедельный обзор ({date_str}): топ-2 лидера роста и 2 разбора стоп-лоссов.",
                "pt_br": f"Resumo semanal de segunda ({date_str}): TOP 2 vencedoras e 2 lições de gerenciamento.",
            }
        elif "_top_" in key and key.endswith("_before"):
            extra = {
                "es": f"TOP semanal: {base} subiendo más {peak:.1f} por ciento. Captura original Before.",
                "ar": f"من أفضل عملتين: {base} بصعود موجب {peak:.1f} بالمئة، وهذه لقطة الرصد الأولية.",
                "fr": f"TOP hebdomadaire : {base} à plus {peak:.1f} pour cent. Capture initiale avant mouvement.",
                "ru": f"Топ недели: {base}, рост плюс {peak:.1f} процента. Исходная картина до импульса.",
                "pt_br": f"TOP da semana: {base} subindo mais {peak:.1f} por cento. Gráfico original antes da alta.",
            }
        elif "_top_" in key and key.endswith("_replay"):
            extra = {
                "es": f"Replay real de {base} superando TP1, TP2 y TP3 hasta más {peak:.1f} por ciento.",
                "ar": f"إعادة مسار {base} وتجاوز TP1 وTP2 وTP3 نحو موجب {peak:.1f} بالمئة.",
                "fr": f"Replay réel de {base} à travers TP1, TP2 et TP3 jusqu'à plus {peak:.1f} pour cent.",
                "ru": f"Реальный проход {base} через TP1, TP2 и TP3 до плюс {peak:.1f} процента.",
                "pt_br": f"Replay real de {base} rompendo TP1, TP2 e TP3 até mais {peak:.1f} por cento.",
            }
        elif "_top_" in key and key.endswith("_reveal"):
            extra = {
                "es": f"Condición revelada en TP3: {base} mediante {c_track} con {score} puntos.",
                "ar": f"تم كشف شرط TP3 لعملة {base} عبر {c_track} بدرجة {score}.",
                "fr": f"Condition révélée sur TP3 : {base} sur {c_track} avec {score} points.",
                "ru": f"Условие по достижении TP3: {base} через {c_track}, рейтинг {score}.",
                "pt_br": f"Condição revelada no TP3: {base} via {c_track} com {score} pontos.",
            }
        elif "_missed_" in key and key.endswith("_replay"):
            extra = {
                "es": f"Caso {base}: stop en {sl_p:.1f} por ciento tras +{mfe:.1f}% y rebote posterior de +{post_hi:.1f}%.",
                "ar": f"مراجعة {base}: توقف عند {sl_p:.1f}% ثم ارتداد لاحق خلال 24 ساعة حتى +{post_hi:.1f}%.",
                "fr": f"Cas {base} : stop à {sl_p:.1f}% suivi d'un rebond de +{post_hi:.1f}% sous 24 heures.",
                "ru": f"Разбор {base}: стоп {sl_p:.1f}% после +{mfe:.1f}% и последующий отскок +{post_hi:.1f}% за 24 часа.",
                "pt_br": f"Caso {base}: stop em {sl_p:.1f}% seguido de recuperação de +{post_hi:.1f}% em 24 horas.",
            }
        elif "_missed_" in key and key.endswith("_card"):
            extra = {
                "es": f"Diagnóstico postmortem {atype}, BTC 1H en {btc_1h:+.1f}%: {lesson_en}",
                "ar": f"نتيجة الفحص {atype} مع حركة بيتكوين {btc_1h:+.1f}%: {lesson_en}",
                "fr": f"Verdict postmortem {atype}, BTC 1H à {btc_1h:+.1f}% : {lesson_en}",
                "ru": f"Вывод разбора {atype} при BTC {btc_1h:+.1f}%: {lesson_en}",
                "pt_br": f"Diagnóstico {atype} com BTC em {btc_1h:+.1f}%: {lesson_en}",
            }
        else:
            extra = {
                "es": "Concluimos el resumen semanal de 4 monedas. Suscríbete para no perder el próximo escaneo.",
                "ar": "نختتم التقرير الأسبوعي لأربع عملات. اشترك لمتابعة عمليات المسح القادمة.",
                "fr": "Fin de notre bilan hebdomadaire sur 4 actifs. Abonnez-vous pour les prochains signaux.",
                "ru": "На этом недельный разбор 4 монет завершён. Подпишитесь на следующие сигналы.",
                "pt_br": "Encerramos o placar semanal de 4 moedas. Inscreva-se para os próximos alertas.",
            }
    for k_l, val_l in extra.items():
        if not out.get(f"tts_{k_l}"):
            out[f"tts_{k_l}"] = val_l
    out.setdefault("ko_meaning", str(out.get("sub_ko_jp") or out.get("tts_ko") or ""))
    return out


def build_report_x_copy_v2(mode, bundle):
    """TOP3 / Monday 공용 X 원문: 순수 영어 + 해시태그 최대 2개 + 팁 0%."""
    m = str(mode or "top3").strip().lower()
    if m == "top3":
        picks = list(bundle.get("picks") or [])[:3]
        p_txt = " | ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))} +{to_float(p.get('peak_pct')):.1f}%" for p in picks) or "$ALT"
        first_tag = _normalize_hashtag_token(picks[0].get("base_coin") or picks[0].get("symbol")) if picks else "#Altcoins"
        x_en = (
            f"🏆 Weekly TOP 3 PEAK Runners: {p_txt}\n\n"
            "Exact scanner conditions unlocked as each coin breaks TP3 in the full video!\n"
            "Did you find these scanner outputs helpful?\n\n"
            f"{first_tag} #Crypto\n\n"
            f"{X_DISCLAIMER_EN_COPY}"
        )
    else:
        t2_list = list(bundle.get("top2") or [])[:2]
        m2_list = list(bundle.get("missed2") or [])[:2]
        t2 = " | ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))} +{to_float(p.get('peak_pct')):.1f}%" for p in t2_list)
        m2 = " | ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))} {to_float(p.get('sl_pct')):.1f}%" for p in m2_list)
        x_en = (
            f"📊 Monday Review — TOP 2 ({t2}) & 2 Regret Stops ({m2})\n\n"
            "Before charts, live candle replay, TP3 condition reveal & 24H postmortem path inside!\n"
            "Did you find these scanner outputs helpful?\n\n"
            "#Crypto #Altcoin\n\n"
            f"{X_DISCLAIMER_EN_COPY}"
        )
    assert_zero_tip_text(x_en)
    if count_hashtags(x_en) > 2:
        raise ValueError(f"Report X post exceeded 2 hashtags: {count_hashtags(x_en)}")
    return {"en": x_en}


def build_report_rumble_copy_v2(mode, bundle):
    """TOP3 / Monday 공용 Rumble 영어 원문 + 한국어 1탭 복사 헤더."""
    m = str(mode or "top3").strip().lower()
    date_str = str(bundle.get("date_str") or "")
    if m == "top3":
        picks = list(bundle.get("picks") or [])[:3]
        syms_str = " | ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))} +{to_float(p.get('peak_pct')):.1f}%" for p in picks)
        title_en = f"TOP 3 PEAK Winners ({syms_str}) | Scanner Conditions Revealed | {BRAND_FULL}"
        desc_en = (
            f"🏆 {BRAND_FULL} — Weekly TOP 3 PEAK Showcase ({date_str})\n"
            f"{syms_str}\n\n"
            "Watch the Before charts, live Bybit candle replay, and exact scanner condition reveal when each target clears TP3.\n"
            "Did you find these scanner outputs helpful?\n\n"
            "#Crypto #Altcoins #Bybit #CryptoScanner #ChartReplay #BCS\n\n"
            f"{RUMBLE_DISCLAIMER_EN_COPY}"
        )
    else:
        t2 = " | ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))} +{to_float(p.get('peak_pct')):.1f}%" for p in (bundle.get("top2") or [])[:2])
        m2 = " | ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))} {to_float(p.get('sl_pct')):.1f}%" for p in (bundle.get("missed2") or [])[:2])
        title_en = f"Weekly Review ({date_str}): TOP 2 ({t2}) & 2 Missed Stops ({m2}) | {BRAND_FULL}"
        desc_en = (
            f"📊 {BRAND_FULL} — Monday Quantitative Review ({date_str})\n"
            f"▲ TOP 2 PEAK: {t2}\n"
            f"▼ Regret 2 SL: {m2}\n\n"
            "Same unified chart replay, TP3 condition unlock, and 24H post-stop path review.\n"
            "Did you find these scanner outputs helpful?\n\n"
            "#Crypto #WeeklyReview #Bybit #RiskManagement #Altcoins #BCS\n\n"
            f"{RUMBLE_DISCLAIMER_EN_COPY}"
        )
    assert_zero_tip_text(title_en)
    assert_zero_tip_text(desc_en)
    tg_html = (
        f"<b>📺 [Rumble 영문 업로드 1탭 복사 · {'3종목 TOP 3' if m == 'top3' else '주간 TOP2+아쉬운2'}]</b>\n"
        f"• 사용 영상: X·럼블·유튜브 공용 영문차트 마스터 (영어 음성)\n"
        f"• 업로드 주소: https://rumble.com/upload.php\n\n"
        f"<b>1) 제목 (터치 복사)</b>\n<code>{html.escape(title_en)}</code>\n\n"
        f"<b>2) 본문 설명 (터치 복사)</b>\n<pre>{html.escape(desc_en)}</pre>"
    )
    return {"title_en": title_en, "description_en": desc_en, "telegram_html": tg_html}


def build_report_youtube_copy_v2(mode, bundle, meta_i18n=None):
    """TOP3 / Monday 공용 YouTube 영문 원본 1탭 복사 (Rumble 동일 형식)."""
    m = str(mode or (bundle or {}).get("mode") or "top3").strip().lower()
    en_meta = dict((meta_i18n or {}).get("en") or {})
    if not en_meta.get("title") or not en_meta.get("description"):
        en_meta = build_report_youtube_meta_dict(bundle or {}, mode=m, langs=("en",))["en"]
    title_en = str(en_meta.get("title") or "")
    desc_en = str(en_meta.get("description") or "")
    assert_zero_tip_text(title_en)
    assert_zero_tip_text(desc_en)
    tg_html = (
        f"<b>▶️ [YouTube 영문 업로드 1탭 복사 · {'3종목 TOP 3' if m == 'top3' else '주간 TOP2+아쉬운2'}]</b>\n"
        f"• 사용 영상: X·럼블·유튜브 공용 영문차트 마스터 (영어 원본 · 9개국 메타 지원)\n"
        f"• 업로드 주소: https://studio.youtube.com\n\n"
        f"<b>1) 제목 (터치 복사)</b>\n<code>{html.escape(title_en)}</code>\n\n"
        f"<b>2) 본문 설명 (터치 복사)</b>\n<pre>{html.escape(desc_en[:3000])}</pre>"
    )
    return {
        "title_en": title_en,
        "description_en": desc_en,
        "tags": list(en_meta.get("tags") or []),
        "telegram_html": tg_html,
    }


def build_report_youtube_meta_dict(report_bundle, mode="top3", langs=SIGNAL_YOUTUBE_ACTIVE_LANGS):
    """TOP3 / Monday 공용 다국어 9개 활성 로케일(+선택 ko) YouTube 메타 생성 (팁 0% · 번체 zh-TW)."""
    m = str(mode or report_bundle.get("mode") or "top3").strip().lower()
    date_str = str(report_bundle.get("date_str") or "")
    chapters = list(report_bundle.get("chapters") or [])
    ts_lines = "\n".join(f"{_fmt_timestamp(c.get('t', 0))} {c.get('label_en', '')}" for c in chapters)

    if m == "top3":
        picks = list(report_bundle.get("picks") or [])[:3]
        syms_str = ", ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))}" for p in picks) or "$ALT"
        all_meta = {
            "en": {
                "locale": "en-US", "yt_code": "en",
                "title": f"TOP 3 PEAK WINNERS ({syms_str}) · Scanner Conditions Revealed | {BRAND_NAME}",
                "description": (
                    f"Realized PEAK showcase ({date_str}): {syms_str}.\n"
                    f"Watch the Before snapshot, live candle replay past TP1-TP3, and full scanner condition reveal at TP3.\n\n"
                    f"Chapters:\n{ts_lines}\n\nData review only. Not financial advice (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Crypto", "Bybit", "Top3", "Altcoins", "QuantScanner", BRAND_NAME],
            },
            "ko": {
                "locale": "ko-KR", "yt_code": "ko",
                "title": f"실전 TOP 3 최고점 달성 ({syms_str}) · 스캐너 포착 조건 공개 | {BRAND_NAME}",
                "description": (
                    f"{date_str} 실전 TOP 3 ({syms_str}) 최고점 달성 복기입니다.\n"
                    f"Before 스냅샷부터 TP1~TP3 실전 리플레이, 스캐너 포착 조건 최초 공개까지 한 번에 확인하세요.\n\n"
                    f"타임라인:\n{ts_lines}\n\n투자 권유가 아닌 스캐너 데이터 복기입니다(NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["바이비트", "알트코인", "TOP3", "퀀트스캐너", "실전복기", BRAND_NAME],
            },
            "ja": {
                "locale": "ja-JP", "yt_code": "ja",
                "title": f"実績 TOP 3 最高値達成 ({syms_str}) · 検出条件を公開 | {BRAND_NAME}",
                "description": (
                    f"{date_str} 実績ハイライト ({syms_str})。\n"
                    f"BeforeスナップショットからTP1〜TP3実戦リプレイ、そしてTP3到達時のスキャナー検出条件を公開します。\n\n"
                    f"チャプター:\n{ts_lines}\n\n投資助言ではありません(NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["仮想通貨", "バイビット", "アルトコイン", "週間レビュー", BRAND_NAME],
            },
            "de": {
                "locale": "de-DE", "yt_code": "de",
                "title": f"TOP 3 PEAK-GEWINNER ({syms_str}) · Scanner-Bedingungen enthüllt | {BRAND_NAME}",
                "description": (
                    f"Performance-Showcase ({date_str}) für {syms_str}: Before-Snapshot, Live-Kerzen-Replay und Bedingungsanalyse bei TP3.\n\n"
                    f"Kapitel:\n{ts_lines}\n\nKeine Anlageberatung (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Krypto", "Bybit", "Top3", "Futures", "Scanner", BRAND_NAME],
            },
            "zh_tw": {
                "locale": "zh-TW", "yt_code": "zh-TW",
                "title": f"實戰 TOP 3 飆漲精選 ({syms_str}) · 掃描器偵測條件公開 | {BRAND_NAME}",
                "description": (
                    f"{date_str} 實戰精選復盤 ({syms_str})。\n"
                    f"完整呈現偵測前快照、實戰 K 線回放，以及突破 TP3 時公開的掃描器關鍵條件。\n\n"
                    f"章節時間軸：\n{ts_lines}\n\n純屬量化數據復盤，不構成任何投資建議 (NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["加密貨幣", "Bybit", "山寨幣", "量化復盤", "技術分析", BRAND_NAME],
            },
            "es": {
                "locale": "es-419", "yt_code": "es-419",
                "title": f"TOP 3 Máximos ({syms_str}) · Condiciones del Escáner Reveladas | {BRAND_NAME}",
                "description": (
                    f"Resumen de los 3 mayores picos reales ({date_str}): {syms_str}.\n"
                    f"Revisa la captura inicial, el replay de velas TP1-TP3 y las condiciones exactas reveladas.\n\n"
                    f"Capítulos:\n{ts_lines}\n\nSolo simulación de datos. No es asesoramiento financiero (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Cripto", "Bybit", "Top3", "Altcoins", BRAND_NAME],
            },
            "ar": {
                "locale": "ar-XA", "yt_code": "ar",
                "title": f"أفضل 3 عملات ({syms_str}) · الكشف عن شروط الماسح | {BRAND_NAME}",
                "description": (
                    f"استعراض أعلى 3 عملات صعوداً ({date_str}): {syms_str}.\n"
                    f"شاهد لقطة ما قبل الانطلاق وإعادة عرض الشموع وكشف شروط الرصد عند TP3.\n\n"
                    f"الفصول:\n{ts_lines}\n\nمراجعة بيانات فقط وليست نصيحة استثمارية (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["كريبتو", "بايبت", "عملات_رقمية", BRAND_NAME],
            },
            "fr": {
                "locale": "fr-FR", "yt_code": "fr",
                "title": f"TOP 3 Sommets ({syms_str}) · Conditions du Scanner Révélées | {BRAND_NAME}",
                "description": (
                    f"Sélection TOP 3 ({date_str}) : {syms_str}.\n"
                    f"Découvrez la capture initiale, le replay réel TP1-TP3 et les conditions du scanner révélées à TP3.\n\n"
                    f"Chapitres:\n{ts_lines}\n\nRevue de données uniquement. Ceci n'est pas un conseil financier (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Crypto", "Bybit", "Top3", "Altcoin", BRAND_NAME],
            },
            "ru": {
                "locale": "ru-RU", "yt_code": "ru",
                "title": f"Топ-3 роста ({syms_str}) · Раскрытие условий сканера | {BRAND_NAME}",
                "description": (
                    f"Разбор топ-3 монет цикла ({date_str}): {syms_str}.\n"
                    f"Снимок до движения, живой повтор свечей через TP1-TP3 и раскрытие условий поиска.\n\n"
                    f"Таймкоды:\n{ts_lines}\n\nТолько обзор данных. Не является финансовой рекомендацией (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Крипто", "Bybit", "Топ3", "Альткоины", BRAND_NAME],
            },
            "pt_br": {
                "locale": "pt-BR", "yt_code": "pt-BR",
                "title": f"TOP 3 Maiores Altas ({syms_str}) · Condições do Scanner Reveladas | {BRAND_NAME}",
                "description": (
                    f"Destaques TOP 3 ({date_str}): {syms_str}.\n"
                    f"Veja o gráfico Before, o replay real de candles até TP3 e a revelação das condições do scanner.\n\n"
                    f"Capítulos:\n{ts_lines}\n\nApenas análise de dados. Não é recomendação financeira (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Cripto", "Bybit", "Top3", "Altcoins", BRAND_NAME],
            },
        }
    else:
        top2 = list(report_bundle.get("top2") or [])[:2]
        missed2 = list(report_bundle.get("missed2") or [])[:2]
        w_str = ", ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))}" for p in top2) or "TOP2"
        m_str = ", ".join(f"${_base_coin(p.get('base_coin') or p.get('symbol'))}" for p in missed2) or "MISSED2"
        all_meta = {
            "en": {
                "locale": "en-US", "yt_code": "en",
                "title": f"Weekly Review ({date_str}): TOP 2 ({w_str}) & 2 Missed Stops ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Weekly quantitative postmortem ({date_str}): TOP 2 PEAK ({w_str}) & 2 missed invalidations ({m_str}).\n"
                    f"Full chart replay, TP3 condition reveal, and 24H post-SL lessons.\n\n"
                    f"Chapters:\n{ts_lines}\n\nData review only. Not financial advice (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Crypto", "WeeklyReview", "Bybit", "Postmortem", "RiskManagement", BRAND_NAME],
            },
            "ko": {
                "locale": "ko-KR", "yt_code": "ko",
                "title": f"주간 복기 ({date_str}): TOP 2 ({w_str}) & 아쉬운 손절 2선 ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"{date_str} 주간 정량 리포트입니다. 최고 수익 TOP 2 ({w_str}) 및 아쉬운 손절 2선 ({m_str}) 사후 부검 교훈을 정리합니다.\n\n"
                    f"타임라인:\n{ts_lines}\n\n본 영상은 투자 권유가 아닌 데이터 복기입니다(NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["주간리포트", "사후부검", "바이비트", "리스크관리", BRAND_NAME],
            },
            "ja": {
                "locale": "ja-JP", "yt_code": "ja",
                "title": f"週間振り返り ({date_str}): TOP 2 ({w_str}) & 惜敗 2銘柄 ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"{date_str} 週間定量レビュー：TOP 2 急騰銘柄 ({w_str}) と損切り後24H推移の惜敗2銘柄 ({m_str})。\n\n"
                    f"チャプター:\n{ts_lines}\n\n投資助言ではありません(NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["週間レビュー", "仮想通貨", "バイビット", "リスク管理", BRAND_NAME],
            },
            "de": {
                "locale": "de-DE", "yt_code": "de",
                "title": f"Wochenrückblick ({date_str}): TOP 2 ({w_str}) & 2 Lektionen ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Wöchentliche Quant-Analyse ({date_str}): Die besten 2 Gewinner ({w_str}) und 2 schmerzhafte Stops ({m_str}) im Detail.\n\n"
                    f"Kapitel:\n{ts_lines}\n\nKeine Anlageberatung (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["Wochenrückblick", "Krypto", "Bybit", "Risikomanagement", BRAND_NAME],
            },
            "zh_tw": {
                "locale": "zh-TW", "yt_code": "zh-TW",
                "title": f"每週復盤 ({date_str})：TOP 2 ({w_str}) 與 2 檔遺憾止損教訓 ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"{date_str} 每週量化復盤：解析本週最佳 2 檔強勢幣種 ({w_str})，以及 2 檔遺憾止損 ({m_str}) 的後續走勢與風控教訓。\n\n"
                    f"章節時間軸：\n{ts_lines}\n\n純屬量化數據復盤，不構成任何投資建議 (NFA)。{WATERMARK_HANDLE}"
                ),
                "tags": ["每週復盤", "加密貨幣", "Bybit", "風險控管", "山寨幣", BRAND_NAME],
            },
            "es": {
                "locale": "es-419", "yt_code": "es-419",
                "title": f"Resumen Semanal ({date_str}): TOP 2 ({w_str}) y 2 Stops ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Revisión semanal ({date_str}): TOP 2 ganadores ({w_str}) y 2 stops lamentados ({m_str}) con su ruta de 24H.\n\n"
                    f"Capítulos:\n{ts_lines}\n\nSolo revisión de datos. No es asesoramiento financiero (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["ResumenSemanal", "Cripto", "Bybit", BRAND_NAME],
            },
            "ar": {
                "locale": "ar-XA", "yt_code": "ar",
                "title": f"التقرير الأسبوعي ({date_str}): أفضل 2 ({w_str}) و2 إغلاق خسارة ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"مراجعة أسبوعية ({date_str}): أفضل عملتين ({w_str}) ومراجعة درسين لوقف الخسارة ({m_str}).\n\n"
                    f"الفصول:\n{ts_lines}\n\nمراجعة بيانات فقط وليست نصيحة استثمارية (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["تقرير_اسبوعي", "كريبتو", "بايبت", BRAND_NAME],
            },
            "fr": {
                "locale": "fr-FR", "yt_code": "fr",
                "title": f"Bilan Hebdo ({date_str}) : TOP 2 ({w_str}) & 2 Stops Manqués ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Revue hebdomadaire ({date_str}) : TOP 2 ({w_str}) et 2 leçons d'invalidation ({m_str}) sur 24 heures.\n\n"
                    f"Chapitres:\n{ts_lines}\n\nRevue de données uniquement. Ceci n'est pas un conseil financier (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["BilanHebdo", "Crypto", "Bybit", BRAND_NAME],
            },
            "ru": {
                "locale": "ru-RU", "yt_code": "ru",
                "title": f"Недельный обзор ({date_str}): Топ-2 ({w_str}) и 2 стопа ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Недельный отчёт ({date_str}): 2 лучших роста ({w_str}) и разбор 2 стоп-лоссов ({m_str}) за 24 часа.\n\n"
                    f"Таймкоды:\n{ts_lines}\n\nТолько обзор данных. Не является финансовой рекомендацией (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["НедельныйОбзор", "Крипто", "Bybit", BRAND_NAME],
            },
            "pt_br": {
                "locale": "pt-BR", "yt_code": "pt-BR",
                "title": f"Resumo Semanal ({date_str}): TOP 2 ({w_str}) e 2 Stops ({m_str}) | {BRAND_NAME}",
                "description": (
                    f"Revisão semanal ({date_str}): TOP 2 altas ({w_str}) e 2 lições de stop ({m_str}) em 24 horas.\n\n"
                    f"Capítulos:\n{ts_lines}\n\nApenas análise de dados. Não é recomendação financeira (NFA). {WATERMARK_HANDLE}"
                ),
                "tags": ["ResumoSemanal", "Cripto", "Bybit", BRAND_NAME],
            },
        }

    selected = {}
    for lang_key in langs:
        blk = dict(all_meta.get(lang_key) or all_meta["en"])
        assert_zero_tip_text(blk["title"])
        assert_zero_tip_text(blk["description"])
        if lang_key == "zh_tw" and contains_simplified_cn(blk["title"] + blk["description"]):
            raise ValueError("Simplified Chinese character detected in zh_tw report metadata")
        selected[lang_key] = blk
    return selected
