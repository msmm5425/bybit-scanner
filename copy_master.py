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
    r"\bsend\s+(?:a\s+)?tip\b",
    r"\brumble\s+wallet\b",
    r"\bdonat(?:e|ion)\b",
    r"\bbuy\s+me\s+(?:a\s+)?coffee\b",
    r"\bserver\s+fee\b",
    r"후원",
    r"팁\s*보내기",
    r"커피값",
    r"서버비",
    r"寄付",
    r"投げ銭",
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

SIMPLIFIED_CN_FORBIDDEN_CHARS = set("扫测条开侦标复盘与档遗损训频订阅钟观战顾选错币龙涨额仅议费区撑无结胜")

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


# =============================================================================
# 3. 한국어 마스터 자막 · 다국어 TTS 사전 (포착영상 V2)
#    ※ 시네마 자막(영어 마스터) + 9개 활성 로케일 + 한국어 대조(검토/수정용)
# =============================================================================
def build_signal_v2_tp_copy_bundle(tier, px_str, pct, rr, is_long=False):
    """TP1~TP5 단계별 우측 해설(영문/국문 대조) + 10개 로케일 TTS 문구 생성."""
    rr_s = f"{rr:.1f}"
    p_s = f"{pct:.1f}"
    if tier == 1:
        exp_en = f"15m/1H swing ceiling ({px_str}, {rr_s}R liquidity shelf)"
        exp_ko = f"15m·1H 직전 스윙 상단({px_str}) · {rr_s}R 첫 매물대 돌파"
        tts = {
            "en": f"TP1 reached at plus {p_s} percent, {px_str}. That hits our {rr_s}R intraday liquidity shelf above the recent 15-minute and 1-hour swing ceiling.",
            "ko": f"1차 저항 TP1 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. 손절 대비 {rr_s}배 거리의 15분·1시간 직전 스윙 상단 첫 매물대 돌파 구간입니다.",
            "ja": f"第1目標TP1に到達、検出からプラス{p_s}パーセント、{px_str}。リスク比{rr_s}倍の直近15分・1時間足スイング供給帯です。",
            "de": f"TP1 erreicht bei plus {p_s} Prozent und {px_str}: das erste {rr_s}R Liquiditätsziel am 15m- und 1H-Swinghoch.",
            "zh_tw": f"抵達第一阻力 TP1，偵測後上漲正 {p_s}%、目標價 {px_str}，對應 {rr_s} 倍風報比的 15 分鐘與 1 小時前高籌碼壓力區。",
            "es": f"TP1 alcanzado en más {p_s} por ciento, {px_str}. Primer nivel de liquidez de {rr_s}R sobre el techo de 15 minutos y 1 hora.",
            "ar": f"تم الوصول إلى الهدف الأول TP1 بنسبة موجب {p_s} بالمئة عند {px_str}، وهو أول مستوى سيولة بعائد {rr_s} ضعف.",
            "fr": f"TP1 atteint à plus {p_s} pour cent, {px_str}. Premier seuil de liquidité {rr_s}R au-dessus du sommet 15m et 1H.",
            "ru": f"TP1 достигнут на плюс {p_s} процента, {px_str}: первая полка ликвидности {rr_s}R на графике 15 минут и 1 час.",
            "pt_br": f"TP1 atingido em mais {p_s} por cento, {px_str}. Primeira faixa de liquidez de {rr_s}R no topo de 15 minutos e 1 hora.",
        }
    elif tier == 2:
        exp_en = f"1H high-volume node & pivot ({px_str}, {rr_s}R acceleration gate)"
        exp_ko = f"1H 거래량 밀집 구조벽({px_str}) · {rr_s}R 추세 가속 분기점"
        tts = {
            "en": f"TP2 arrived at plus {p_s} percent, {px_str}. This {rr_s}R level clears the core 1-hour high-volume node and trapped supply shelf.",
            "ko": f"2차 저항 TP2 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 1시간봉 핵심 거래량 밀집 매물대이자 추세 가속 분기점입니다.",
            "ja": f"第2目標TP2に到達、プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の1時間足出来高集中ノード突破ラインです。",
            "de": f"TP2 erreicht bei plus {p_s} Prozent und {px_str}: der zentrale {rr_s}R Volumenknoten im Stundenchart.",
            "zh_tw": f"抵達第二阻力 TP2，偵測後距離正 {p_s}%、價位 {px_str}，這是 {rr_s} 倍風報比的 1 小時圖高成交密集壓力帶。",
            "es": f"TP2 alcanzado en más {p_s} por ciento, {px_str}. Zona clave de alto volumen de 1 hora con relación {rr_s}R.",
            "ar": f"تم بلوغ الهدف الثاني TP2 بنسبة موجب {p_s} بالمئة عند {px_str}، عند عقدة السيولة الرئيسية على إطار الساعة بعائد {rr_s}R.",
            "fr": f"TP2 atteint à plus {p_s} pour cent, {px_str}. Nœud de volume majeur sur 1 heure avec objectif {rr_s}R.",
            "ru": f"TP2 достигнут на плюс {p_s} процента, {px_str}: ключевой объёмный узел часового графика с целью {rr_s}R.",
            "pt_br": f"TP2 atingido em mais {p_s} por cento, {px_str}. Zona central de alto volume de 1 hora com alvo {rr_s}R.",
        }
    elif tier == 3:
        exp_en = f"4H Fibonacci 1.618 impulse target ({px_str}, {rr_s}R wave peak)"
        exp_ko = f"4H 추세 확장 Fib 1.618 목표({px_str}) · {rr_s}R 3파동 완성선"
        tts = {
            "en": f"TP3 hit at plus {p_s} percent, {px_str}. This {rr_s}R target marks the 4-hour Fibonacci 1.618 three-wave impulse completion.",
            "ko": f"3차 저항 TP3 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 4시간봉 추세 확장 피보나치 1.618 임펄스 완성 구간입니다.",
            "ja": f"第3目標TP3に到達、プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の4時間足フィボナッチ1.618拡張目標です。",
            "de": f"TP3 erreicht bei plus {p_s} Prozent und {px_str}: das {rr_s}R Ziel der 4H-Fibonacci-1.618-Erweiterung.",
            "zh_tw": f"抵達第三阻力 TP3，偵測後距離正 {p_s}%、目標 {px_str}，對應 4 小時趨勢延伸的黃金比例 1.618 目標位。",
            "es": f"TP3 alcanzado en más {p_s} por ciento, {px_str}. Objetivo Fibonacci 1.618 de 4 horas con relación {rr_s}R.",
            "ar": f"تم الوصول إلى TP3 بنسبة موجب {p_s} بالمئة عند {px_str}، عند امتداد فيبوناتشي 1.618 على إطار الأربع ساعات.",
            "fr": f"TP3 atteint à plus {p_s} pour cent, {px_str}. Extension Fibonacci 1.618 en 4 heures pour un ratio {rr_s}R.",
            "ru": f"TP3 достигнут на плюс {p_s} процента, {px_str}: цель расширения Фибоначчи 1.618 на 4-часовом графике ({rr_s}R).",
            "pt_br": f"TP3 atingido em mais {p_s} por cento, {px_str}. Alvo de extensão Fibonacci 1.618 em 4 horas ({rr_s}R).",
        }
    elif tier == 4:
        exp_en = f"Daily swing ceiling & Fib 2.618 ({px_str}, {rr_s}R macro pivot)"
        exp_ko = f"일봉(1D) 중기 매물대 · Fib 2.618 ({px_str}) · {rr_s}R 전환 구간"
        tts = {
            "en": f"TP4 arrived at plus {p_s} percent, {px_str}. Expanding scale reveals this {rr_s}R daily chart supply ceiling and Fibonacci 2.618 pivot.",
            "ko": f"차트 확장 4차 저항 TP4 도달, 감지 후 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 일봉 중기 매물대 상단과 피보나치 2.618 전환선입니다.",
            "ja": f"スケール拡大でTP4到達、プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の日足中期サプライ帯およびフィボナッチ2.618節目です。",
            "de": f"Zoom-Out auf TP4 bei plus {p_s} Prozent und {px_str}: die mittelfristige Tages-Zone am {rr_s}R Fibonacci-2.618-Pivot.",
            "zh_tw": f"放大格局抵達 TP4，偵測後距離正 {p_s}%、目標 {px_str}，這是日線級別中期供給壓力區與費波納奇 2.618 關鍵轉折位。",
            "es": f"TP4 alcanzado en más {p_s} por ciento, {px_str}. Techo de oferta diaria y pivote Fibonacci 2.618 de {rr_s}R.",
            "ar": f"تم الوصول إلى TP4 بنسبة موجب {p_s} بالمئة عند {px_str}، عند مقاومة الإطار اليومي ومحور فيبوناتشي 2.618.",
            "fr": f"TP4 atteint à plus {p_s} pour cent, {px_str}. Zone d'offre journalière et pivot Fibonacci 2.618 ({rr_s}R).",
            "ru": f"TP4 достигнут на плюс {p_s} процента, {px_str}: дневная зона предложения и уровень Фибоначчи 2.618 ({rr_s}R).",
            "pt_br": f"TP4 atingido em mais {p_s} por cento, {px_str}. Resistência diária e pivô Fibonacci 2.618 de {rr_s}R.",
        }
    else:
        exp_en = f"Weekly breakout band & Fib 3.618 ({px_str}, {rr_s}R max extension)"
        exp_ko = f"주봉(1W) 대시세 유동성 밴드 · Fib 3.618 ({px_str}) · {rr_s}R 최대 거리"
        tts = {
            "en": f"Maximum reference TP5 reached at plus {p_s} percent, {px_str}. That completes the {rr_s}R weekly Fibonacci 3.618 macro breakout path.",
            "ko": f"최종 5차 확장 TP5 도달, 감지 후 최대 거리 플러스 {p_s}퍼센트, {px_str}입니다. {rr_s}배 거리의 주봉 대시세 유동성 확장 구간입니다.",
            "ja": f"最終第5目標TP5到達、最大距離プラス{p_s}パーセント、{px_str}。{rr_s}倍距離の週足フィボナッチ3.618大相場拡張帯です。",
            "de": f"Maximalziel TP5 bei plus {p_s} Prozent und {px_str} erreicht: die volle wöchentliche {rr_s}R Ausbruchszone.",
            "zh_tw": f"抵達終極延伸目標 TP5，偵測後最大距離正 {p_s}%、目標 {px_str}，涵蓋週線級別 {rr_s} 倍完整擴展阻力帶。",
            "es": f"Objetivo máximo TP5 alcanzado en más {p_s} por ciento, {px_str}. Extensión semanal completa de {rr_s}R.",
            "ar": f"تم بلوغ الهدف الأقصى TP5 بنسبة موجب {p_s} بالمئة عند {px_str}، مكملاً الامتداد الأسبوعي بعائد {rr_s}R.",
            "fr": f"Objectif maximal TP5 atteint à plus {p_s} pour cent, {px_str}. Extension hebdomadaire complète de {rr_s}R.",
            "ru": f"Максимальная цель TP5 достигнута на плюс {p_s} процента, {px_str}: недельная зона расширения {rr_s}R.",
            "pt_br": f"Alvo máximo TP5 atingido em mais {p_s} por cento, {px_str}. Extensão semanal completa de {rr_s}R.",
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
            "sub_en": f"B.C.S AI Scanner · ${base} ({hz_en}) · Scanning 15m Candles in Real Time",
            "sub_ko_jp": f"${base} ({hz_ko}) · 15분봉 실시간 파동 스캔 중...",
            "ko_meaning": f"[도입] ${base} ({hz_ko}) 15분봉 실시간 파동 스캔 중...",
            "tts_en": f"Bullish Coin Scanner alert! Watching {base} on the 15-minute chart as momentum builds across key intraday structure.",
            "tts_ko": f"비씨에스 스캐너 알림! {base} 종목의 15분봉 실시간 차트 흐름이 포착 구간을 향해 모이고 있습니다.",
            "tts_ja": f"ビーシーエス・スキャナー速報！{base}の15分足リアルタイムチャートでエネルギーが収束しています。",
            "tts_de": f"Bullish Coin Scanner Live-Scan für {base} im 15-Minuten-Chart!",
            "tts_zh_tw": f"B.C.S 掃描器快訊！即時追蹤 {base} 15分鐘線關鍵動能走勢！",
            "tts_es": f"¡Alerta de Bullish Coin Scanner! Observando {base} en el gráfico de 15 minutos mientras se acumula impulso clave.",
            "tts_ar": f"تنبيه ماسح بوليش كوين! نراقب عملة {base} على إطار الخمس عشرة دقيقة مع تصاعد الزخم.",
            "tts_fr": f"Alerte Bullish Coin Scanner ! Surveillance de {base} sur le graphique 15 minutes alors que le momentum se renforce.",
            "tts_ru": f"Сигнал Bullish Coin Scanner! Отслеживаем {base} на 15-минутном графике по мере набора импульса.",
            "tts_pt_br": f"Alerta Bullish Coin Scanner! Acompanhando {base} no gráfico de 15 minutos conforme o momentum ganha força.",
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
            "sub_ko_jp": f"감지 완료 {entry_str} · 전략 무효화(SL) {sl_str}",
            "ko_meaning": f"[감지·SL] 감지가격 {entry_str} 확정 · 하단 전략 무효화(SL) {sl_str}",
            "tts_en": f"Detection confirmed at {entry_str}! Strategy Invalidation floor is locked at {sl_str}. Now mapping resistance levels step by step.",
            "tts_ko": f"감지가격 {entry_str} 포착 완료! 하단 전략 무효화 기준선 {sl_str} 고정 후 1차 저항선부터 순서대로 추적합니다.",
            "tts_ja": f"検出確定 {entry_str}！戦略無効化ライン{sl_str}を固定し、各レジスタンス帯を順に確認します。",
            "tts_de": f"Erkennung bestätigt bei {entry_str}, Invalidierung bei {sl_str}.",
            "tts_zh_tw": f"確認偵測價位 {entry_str}！下方策略失效止損線鎖定於 {sl_str}，依序追蹤上方阻力目標。",
            "tts_es": f"¡Detección confirmada en {entry_str}! Nivel de invalidación fijado en {sl_str}. Ahora trazamos las resistencias.",
            "tts_ar": f"تم تأكيد الرصد عند {entry_str}! وتم تثبيت خط الإبطال الاستراتيجي عند {sl_str}.",
            "tts_fr": f"Détection confirmée à {entry_str} ! Seuil d'invalidation verrouillé à {sl_str}. Traçage des résistances en cours.",
            "tts_ru": f"Обнаружение подтверждено на {entry_str}! Уровень инвалидации зафиксирован на {sl_str}.",
            "tts_pt_br": f"Detecção confirmada em {entry_str}! Linha de invalidação travada em {sl_str}. Mapeando resistências agora.",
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
            "sub_en": f"Full TP1-TP5 Distance Map Unlocked · {entry_str} -> {tp5['price_str']} (+{tp5['pct']:.1f}%)",
            "sub_ko_jp": f"감지 후 TP1~TP5 도달 거리 전체 완성 · {entry_str} -> {tp5['price_str']} (+{tp5['pct']:.1f}%)",
            "ko_meaning": f"[전체 완성] 감지 후 TP1~TP5 도달 거리 맵 완성 ({entry_str} -> {tp5['price_str']}, +{tp5['pct']:.1f}%)",
            "tts_en": f"All five reference resistance tiers from detection to plus {tp5['pct']:.1f} percent for {base} are now mapped cleanly.",
            "tts_ko": f"{base} 종목의 감지 후 플러스 {tp5['pct']:.1f}퍼센트까지 다섯 단계 참고 저항선이 모두 완성되었습니다.",
            "tts_ja": f"{base}の検出後プラス{tp5['pct']:.1f}パーセントまでの全5段階マップが完成しました。",
            "tts_de": f"Alle fünf Distanzziele bis plus {tp5['pct']:.1f} Prozent für {base} sind jetzt sichtbar.",
            "tts_zh_tw": f"{base} 從偵測價到正 {tp5['pct']:.1f}% 的五階段參考阻力地圖已全部解鎖。",
            "tts_es": f"Los cinco niveles de resistencia de referencia hasta más {tp5['pct']:.1f} por ciento para {base} ya están completos.",
            "tts_ar": f"اكتملت خريطة مستويات المقاومة الخمسة لعملة {base} حتى موجب {tp5['pct']:.1f} بالمئة.",
            "tts_fr": f"Les cinq paliers de résistance jusqu'à plus {tp5['pct']:.1f} pour cent pour {base} sont maintenant cartographiés.",
            "tts_ru": f"Все пять ориентирных уровней сопротивления до плюс {tp5['pct']:.1f} процента для {base} нанесены на карту.",
            "tts_pt_br": f"Todos os cinco níveis de resistência até mais {tp5['pct']:.1f} por cento para {base} foram mapeados.",
        },
        {
            "key": "teaser",
            "sub_en": "The scanner conditions that detected this coin will be revealed in our upcoming result video! 🔒 Subscribe & Turn on Notifications 🔔",
            "sub_ko_jp": "이 종목이 스캐너에 감지된 조건은 추후 영상으로 업로드 예정입니다! 🔒 팔로우 + 알림설정 해주세요 🔔",
            "ko_meaning": "[조건 비공개 예고] 포착 조건은 추후 결과 영상에서 최초 공개! 구독·팔로우 + 알림설정 유도",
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
            "sub_en": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · Simulation Only (NFA)",
            "sub_ko_jp": f"{BRAND_FULL} ({WATERMARK_HANDLE}) · 데이터 시뮬레이션 (NFA)",
            "ko_meaning": "[아웃트로] 데이터 시뮬레이션 안내 (투자 권유 아님 · NFA)",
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


def build_v2_x_post_message(res):
    """
    [V2 X 포스팅 원문]
    - 영어 원문 + 공용 영문차트 영상(영어 음성 지원) 결합용
    - 해시태그 엄격 제한: 최대 2개 (#{BASE} #Crypto 또는 #Altcoin #Crypto)
    - 팁/후원 0% · 조건 스포일러 없음 · NFA 면책 포함
    """
    base = _base_coin(res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(res.get("symbol") or f"{base}USDT").upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    price = to_float(res.get("price"))
    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    sl_p = to_float(res.get("stop_price"), price * (1.0 - (LONGTERM_SL_PCT if is_long else FIXED_SL_PCT) / 100.0))

    raw_tps = list(res.get("tps") or [])
    tp1 = to_float(raw_tps[0], price * 1.08) if len(raw_tps) >= 1 else price * 1.08
    tp2 = to_float(raw_tps[1], price * 1.15) if len(raw_tps) >= 2 else price * 1.15
    tp3 = to_float(raw_tps[2], price * 1.22) if len(raw_tps) >= 3 else price * 1.22

    prefix = "[Long-Term Strategy] " if is_long else ""
    primary_tag = _normalize_hashtag_token(base)
    hashtags = f"{primary_tag} #Crypto" if primary_tag != "#Crypto" else "#Crypto #Altcoin"

    msg = (
        f"🔺 {prefix}${base} ({symbol}) | {BRAND_FULL} Live Detection\n\n"
        f"- Detected Price: {_fmt_price_local(e_low)} ~ {_fmt_price_local(e_high)} USDT\n"
        f"- Strategy Invalidation (SL): {_fmt_price_local(sl_p)} USDT\n"
        f"- Reference Resistance: TP1 {_fmt_price_local(tp1)} | TP2 {_fmt_price_local(tp2)} | TP3 {_fmt_price_local(tp3)}\n\n"
        "Exact scanner conditions will be revealed in our upcoming result video.\n"
        "Which altcoin structure are you watching next?\n\n"
        f"{hashtags}\n\n"
        f"{X_DISCLAIMER_EN_COPY}"
    )
    assert_zero_tip_text(msg)
    if count_hashtags(msg) > 2:
        raise ValueError(f"X post hashtag limit exceeded (>2): {count_hashtags(msg)}")
    return msg


def build_v2_rumble_signal_post_message(res):
    """
    [V2 Rumble 영문 업로드 복사 양식]
    - Rumble 영어 원문 + 공용 영문차트 영상(영어 음성 지원)
    - 텔레그램에 표시되는 안내 헤더/설명 문구는 100% 한국어
    - 팁/후원/Rumble Wallet 0%
    """
    base = _base_coin(res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(res.get("symbol") or f"{base}USDT").upper()
    is_long = bool(res.get("is_long_term") or str(res.get("track_type", "")).upper() == "TRACK_D")
    price = to_float(res.get("price"))
    e_low = to_float(res.get("entry_low"), price * 0.9970)
    e_high = to_float(res.get("entry_high"), price * 1.0015)
    sl_p = to_float(res.get("stop_price"), price * (1.0 - (LONGTERM_SL_PCT if is_long else FIXED_SL_PCT) / 100.0))

    raw_tps = list(res.get("tps") or [])
    tp1 = to_float(raw_tps[0], price * 1.08) if len(raw_tps) >= 1 else price * 1.08
    tp2 = to_float(raw_tps[1], price * 1.15) if len(raw_tps) >= 2 else price * 1.15
    tp3 = to_float(raw_tps[2], price * 1.22) if len(raw_tps) >= 3 else price * 1.22

    title_prefix = "[Long-Term] " if is_long else ""
    long_prefix = "[Long-Term Strategy Detected]\n" if is_long else ""
    rumble_title = f"{title_prefix}${base} ({symbol}) {BRAND_FULL} Live Detection | TP1-TP5 Resistance Map"
    hashtags_en = f"#{base} #Crypto #Altcoin #Bybit #CryptoScanner #ChartAnalysis #BCS"
    rumble_desc = (
        f"{long_prefix}"
        f"🔺 Detected on the {BRAND_FULL} ({BRAND_NAME})\n\n"
        f"${base} ({symbol})\n"
        f"- Detected Price: {_fmt_price_local(e_low)} ~ {_fmt_price_local(e_high)} USDT\n"
        f"- Strategy Invalidation (SL): {_fmt_price_local(sl_p)} USDT\n"
        "- Reference Resistance (TP)\n"
        f"- TP1: {_fmt_price_local(tp1)}\n"
        f"- TP2: {_fmt_price_local(tp2)}\n"
        f"- TP3: {_fmt_price_local(tp3)}\n\n"
        "The exact scanner conditions that triggered this alert will be revealed in our upcoming result video.\n"
        "Which coin would you like scanned next?\n\n"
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


def build_v2_telegram_signal_bundle(res, duration_sec=102.0, snapshot_path="", recipe_path=""):
    """
    텔레그램 관리자 알림(100% 한국어 안내 + X 영문 복사 + Rumble 영문 복사) 패키지 반환.
    ※ 기존 스캐너(scanner.py)에는 아직 연결하지 않고 V2 단독 테스트/검토용으로 사용.
    """
    base = _base_coin(res.get("base_coin") or res.get("base") or res.get("symbol"))
    symbol = str(res.get("symbol") or f"{base}USDT").upper()
    x_en_text = build_v2_x_post_message(res)
    rumble_pack = build_v2_rumble_signal_post_message(res)
    dur_s = round(to_float(duration_sec, 102.0), 1)
    lang_summary = ", ".join(LOCALE_SPEC_BY_KEY[k]["yt_code"] for k in SIGNAL_YOUTUBE_ACTIVE_LANGS)

    video_caption_ko = (
        f"🎬 [포착영상 V2 · 공용 영문차트 마스터] ${base} ({symbol})\n"
        f"• 공용 용도: X / Rumble / YouTube 원본 (1920x1080 · {dur_s:.1f}s · 영어 음성 en-US)\n"
        f"• 유튜브 확장 준비 로케일(9종): {lang_summary}"
    )
    x_guide_ko = (
        f"🐦 <b>[X 영문 포스팅 원문 · ${html.escape(base)}]</b>\n"
        f"• 규칙 적용: 영어 원문 + 영어 음성 공용 영상 + 해시태그 {count_hashtags(x_en_text)}개(최대 2개 제한)\n"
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
    }


# =============================================================================
# 5. 유튜브 다국어 썸네일 카피 · 9개 활성 로케일 메타데이터
# =============================================================================
def get_signal_thumbnail_copy(lang_key, tp5_pct=0.0):
    tp5_pct_f = to_float(tp5_pct, 0.0)
    has_pct = tp5_pct_f > 0
    table = {
        "en": (
            "AI BULL SCANNER · LIVE DETECTION",
            f"MAX TARGET TP5 +{tp5_pct_f:.0f}%" if has_pct else "TP1-TP5 RESISTANCE MAP",
            "Detection Conditions Revealed Next Video",
            "B.C.S AI 차트 스캐너 · 실시간 포착",
        ),
        "ja": (
            "AIブル・スキャナー · リアルタイム検出",
            f"最大参考目標 TP5 +{tp5_pct_f:.0f}%" if has_pct else "TP1~TP5 レジスタンス",
            "検出条件は今後の結果動画で初公開！",
            "AI 황소 스캐너 · 실시간 포착 (일본어)",
        ),
        "de": (
            "AI BULL SCANNER · LIVE-SIGNAL",
            f"MAXIMALZIEL TP5 +{tp5_pct_f:.0f}%" if has_pct else "TP1-TP5 WIDERSTANDSKARTE",
            "Bedingungen werden im Ergebnisvideo enthüllt!",
            "AI 황소 스캐너 · 실시간 포착 (독일어)",
        ),
        "zh_tw": (
            "AI 牛市掃描器 · 即時偵測",
            f"終極參考目標 TP5 +{tp5_pct_f:.0f}%" if has_pct else "TP1~TP5 阻力地圖",
            "偵測條件將於後續成果影片公開！",
            "AI 황소 스캐너 · 실시간 포착 (대만 번체)",
        ),
        "es": (
            "ESCÁNER ALCISTA IA · DETECCIÓN EN VIVO",
            f"OBJETIVO MÁX. TP5 +{tp5_pct_f:.0f}%" if has_pct else "MAPA DE RESISTENCIAS TP1-TP5",
            "¡Condiciones reveladas en el próximo video!",
            "AI 황소 스캐너 · 실시간 포착 (스페인어)",
        ),
        "ar": (
            "ماسح الثور بالذكاء الاصطناعي · رصد مباشر",
            f"الهدف الأقصى TP5 +{tp5_pct_f:.0f}%" if has_pct else "خريطة المقاومات TP1-TP5",
            "سيتم الكشف عن شروط الرصد في الفيديو القادم!",
            "AI 황소 스캐너 · 실시간 포착 (아랍어)",
        ),
        "fr": (
            "SCANNER HAUSSIER IA · DÉTECTION LIVE",
            f"OBJECTIF MAX TP5 +{tp5_pct_f:.0f}%" if has_pct else "CARTE RÉSISTANCES TP1-TP5",
            "Conditions révélées dans la prochaine vidéo !",
            "AI 황소 스캐너 · 실시간 포착 (프랑스어)",
        ),
        "ru": (
            "ИИ-СКАНЕР БЫКОВ · ЖИВОЙ СИГНАЛ",
            f"МАКС. ЦЕЛЬ TP5 +{tp5_pct_f:.0f}%" if has_pct else "КАРТА УРОВНЕЙ TP1-TP5",
            "Условия поиска раскроем в следующем видео!",
            "AI 황소 스캐너 · 실시간 포착 (러시아어)",
        ),
        "pt_br": (
            "SCANNER ALTA IA · DETECÇÃO AO VIVO",
            f"ALVO MÁX. TP5 +{tp5_pct_f:.0f}%" if has_pct else "MAPA DE RESISTÊNCIAS TP1-TP5",
            "Condições reveladas no próximo vídeo!",
            "AI 황소 스캐너 · 실시간 포착 (브라질 포르투갈어)",
        ),
        "ko": (
            "AI 황소 스캐너 · 실시간 포착",
            f"최대 참고목표 TP5 +{tp5_pct_f:.0f}%" if has_pct else "TP1~TP5 저항 지도",
            "포착 조건은 다음 결과 영상에서 공개!",
            "AI 황소 스캐너 · 실시간 포착 (한국어)",
        ),
    }
    kicker, tp_line, mystery, ko_note = table.get(lang_key, table["en"])
    assert_zero_tip_text(kicker + " " + tp_line + " " + mystery)
    if lang_key == "zh_tw" and contains_simplified_cn(kicker + tp_line + mystery):
        raise ValueError("Simplified Chinese detected in zh_tw thumbnail copy")
    return {
        "kicker": kicker,
        "tp_line": tp_line,
        "mystery": mystery,
        "ko_note": ko_note,
        "rtl": bool(LOCALE_SPEC_BY_KEY.get(lang_key, {}).get("rtl")),
    }


def build_signal_youtube_meta_dict(recipe_doc, langs=SIGNAL_YOUTUBE_ACTIVE_LANGS):
    """포착영상 V2용 다국어 YouTube 메타데이터(9개 활성 로케일 + 선택 ko) 생성."""
    base = _base_coin(recipe_doc.get("base_coin") or recipe_doc.get("symbol"))
    symbol = str(recipe_doc.get("symbol") or f"{base}USDT")
    tps = list(recipe_doc.get("display_tps") or [])
    tp5_pct = to_float(tps[4].get("pct"), 0.0) if len(tps) >= 5 else 0.0
    chapters = list(recipe_doc.get("chapters") or [])
    ts_lines = "\n".join(f"{_fmt_timestamp(c.get('t', 0))} {c.get('label_en', '')}" for c in chapters)

    all_meta = {
        "en": {
            "locale": "en-US",
            "yt_code": "en",
            "title": f"${base}USDT.P Alert · TP1-TP5 Resistance Roadmap (+{tp5_pct:.0f}% Max Ref) | {BRAND_NAME}",
            "description": (
                f"Live breakout structure spotted on ${base}USDT.P ({symbol}).\n"
                f"Check fixed invalidation and multi-tier reference targets TP1 through TP5 (up to +{tp5_pct:.0f}%).\n"
                f"The exact scanner detection conditions will be revealed in our upcoming result video! Subscribe and turn on notifications.\n\n"
                f"Chapters:\n{ts_lines}\n\n"
                f"Data simulation only. Not financial advice (NFA). Follow {WATERMARK_HANDLE}."
            ),
            "tags": [base, symbol, "Crypto", "Bybit", "Futures", "TechnicalAnalysis", "Altcoin", BRAND_NAME],
            "ko_summary": f"${base} 영문 원본 (TP5 +{tp5_pct:.0f}% 참고, 조건 추후 공개, 투자권유 아님)",
        },
        "ja": {
            "locale": "ja-JP",
            "yt_code": "ja",
            "title": f"${base}USDT.P 速報 · TP1~TP5 レジスタンス目標 (+{tp5_pct:.0f}% 参考) | {BRAND_NAME}",
            "description": (
                f"${base} ({symbol}) リアルタイム検出アラートとTP1〜TP5参考目標ライン。\n"
                f"この銘柄がスキャナーに検出された正確な条件は、今後の結果動画で初公開予定です！フォローと通知オンをお忘れなく。\n\n"
                f"チャプター:\n{ts_lines}\n\n"
                f"投資助言ではありません(NFA)。データ分析シミュレーションです。{WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "仮想通貨", "バイビット", "アルトコイン", "テクニカル分析", BRAND_NAME],
            "ko_summary": f"${base} 일본어 (ja-JP · 1군)",
        },
        "de": {
            "locale": "de-DE",
            "yt_code": "de",
            "title": f"${base}USDT.P Signal · TP1-TP5 Widerstandskarte (+{tp5_pct:.0f}% Max) | {BRAND_NAME}",
            "description": (
                f"Live-Erkennung für ${base} ({symbol}) mit fester Invalidierung und TP1-TP5 Referenzzielen (+{tp5_pct:.0f}%).\n"
                f"Die genauen Scanner-Bedingungen werden im kommenden Ergebnisvideo enthüllt! Jetzt abonnieren.\n\n"
                f"Kapitel:\n{ts_lines}\n\n"
                f"Keine Anlageberatung (NFA). Nur Datensimulation. {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Krypto", "Bybit", "Futures", "Chartanalyse", "Altcoin", BRAND_NAME],
            "ko_summary": f"${base} 독일어 (de-DE · 1군)",
        },
        "zh_tw": {
            "locale": "zh-TW",
            "yt_code": "zh-TW",
            "title": f"${base}USDT.P 即時偵測 · TP1~TP5 阻力目標地圖 (+{tp5_pct:.0f}% 參考) | {BRAND_NAME}",
            "description": (
                f"${base} ({symbol}) 掃描器即時偵測播報，整理失效止損線與 TP1 至 TP5 參考阻力目標 (+{tp5_pct:.0f}%)。\n"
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
            "title": f"Alerta ${base}USDT.P · Mapa TP1-TP5 (+{tp5_pct:.0f}% Ref. Máx) | {BRAND_NAME}",
            "description": (
                f"Estructura alcista detectada en tiempo real para ${base}USDT.P ({symbol}).\n"
                f"Revisa la línea de invalidación fija y los objetivos de referencia TP1 a TP5 (hasta +{tp5_pct:.0f}%).\n"
                f"¡Las condiciones exactas de detección se revelarán en el próximo video de resultados! Suscríbete y activa las notificaciones.\n\n"
                f"Capítulos:\n{ts_lines}\n\n"
                f"Solo simulación de datos. No es asesoramiento financiero (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Cripto", "Bybit", "Futuros", "AnalisisTecnico", "Altcoins", BRAND_NAME],
            "ko_summary": f"${base} 스페인어 (es-419 / es-MX · 2군)",
        },
        "ar": {
            "locale": "ar-XA",
            "yt_code": "ar",
            "title": f"تنبيه ${base}USDT.P · خريطة مقاومات TP1-TP5 (+{tp5_pct:.0f}%) | {BRAND_NAME}",
            "description": (
                f"رصد مباشر لحركة ${base}USDT.P ({symbol}) مع تحديد خط الإبطال وأهداف المقاومة المرجعية TP1 إلى TP5 (حتى +{tp5_pct:.0f}%).\n"
                f"سيتم الكشف عن شروط الرصد الدقيقة في فيديو النتائج القادم! اشترك وفعّل جرس التنبيهات.\n\n"
                f"الفصول:\n{ts_lines}\n\n"
                f"محاكاة بيانات خوارزمية فقط وليست نصيحة استثمارية (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "كريبتو", "عملات_رقمية", "بايبت", "تحليل_فني", BRAND_NAME],
            "ko_summary": f"${base} 아랍어 (ar-XA / ar-SA · 2군)",
        },
        "fr": {
            "locale": "fr-FR",
            "yt_code": "fr",
            "title": f"Alerte ${base}USDT.P · Carte TP1-TP5 (+{tp5_pct:.0f}% Réf. Max) | {BRAND_NAME}",
            "description": (
                f"Structure de cassure détectée en direct sur ${base}USDT.P ({symbol}).\n"
                f"Consultez le seuil d'invalidation fixe et les objectifs TP1 à TP5 (jusqu'à +{tp5_pct:.0f}%).\n"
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
            "title": f"Сигнал ${base}USDT.P · Карта уровней TP1-TP5 (+{tp5_pct:.0f}% макс.) | {BRAND_NAME}",
            "description": (
                f"Живой сигнал сканера по ${base}USDT.P ({symbol}): фиксированный уровень инвалидации и ориентиры TP1-TP5 (до +{tp5_pct:.0f}%).\n"
                f"Точные условия срабатывания сканера будут раскрыты в следующем итоговом видео! Подпишитесь и включите уведомления.\n\n"
                f"Таймкоды:\n{ts_lines}\n\n"
                f"Только симуляция данных. Не является финансовой рекомендацией (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Крипто", "Bybit", "Фьючерсы", "Теханализ", "Альткоины", BRAND_NAME],
            "ko_summary": f"${base} 러시아어 (ru-RU · 3군)",
        },
        "pt_br": {
            "locale": "pt-BR",
            "yt_code": "pt-BR",
            "title": f"Alerta ${base}USDT.P · Mapa TP1-TP5 (+{tp5_pct:.0f}% Ref. Máx) | {BRAND_NAME}",
            "description": (
                f"Estrutura detectada ao vivo em ${base}USDT.P ({symbol}) com nível de invalidação fixo e alvos de referência TP1 a TP5 (até +{tp5_pct:.0f}%).\n"
                f"As condições exatas de detecção serão reveladas no próximo vídeo de resultados! Inscreva-se e ative o sininho.\n\n"
                f"Capítulos:\n{ts_lines}\n\n"
                f"Apenas simulação de dados. Não é recomendação financeira (NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "Cripto", "Bybit", "Futuros", "AnaliseTecnica", "Altcoins", BRAND_NAME],
            "ko_summary": f"${base} 포르투갈어 브라질 (pt-BR · 3군)",
        },
        "ko": {
            "locale": "ko-KR",
            "yt_code": "ko",
            "title": f"${base}USDT.P 실시간 포착 · TP1~TP5 저항 지도 (+{tp5_pct:.0f}% 확장 참고) | {BRAND_NAME}",
            "description": (
                f"${base} ({symbol}) 선물 스캐너 포착 브리핑 및 TP1~TP5 참고 저항 지도입니다.\n"
                f"이 종목이 스캐너에 감지된 정확한 조건은 추후 결과 영상에서 최초 공개 예정입니다! 팔로우 + 알림설정 부탁드립니다.\n\n"
                f"타임라인:\n{ts_lines}\n\n"
                f"본 영상은 투자 권유가 아닌 데이터 기반 참고 시뮬레이션입니다(NFA). {WATERMARK_HANDLE}"
            ),
            "tags": [base, symbol, "바이비트", "알트코인", "선물분석", "차트분석", BRAND_NAME],
            "ko_summary": f"${base} 한국어 기준/참고용",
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
