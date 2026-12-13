import json
import os
from typing import Optional, Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

APP_NAME = "NEXORA CRYPTO AI v3.0"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
NEXORA_API_TOKEN = os.getenv("NEXORA_API_TOKEN", "")
FRONTEND_ORIGINS = [
    x.strip() for x in os.getenv("FRONTEND_ORIGINS", "*").split(",") if x.strip()
]

app = FastAPI(title=APP_NAME, version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-NEXORA-TOKEN"],
)

class IndicatorData(BaseModel):
    timeframe: str = "15m"
    rsi: Optional[float] = None
    ema12: Optional[float] = None
    ema26: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    atr: Optional[float] = None

class OrderBookData(BaseModel):
    best_bid: Optional[float] = None
    best_ask: Optional[float] = None
    bid_value_usdt: float = Field(default=0, ge=0)
    ask_value_usdt: float = Field(default=0, ge=0)
    bid_levels: int = Field(default=0, ge=0)
    ask_levels: int = Field(default=0, ge=0)
    bid_whale_levels: int = Field(default=0, ge=0)
    ask_whale_levels: int = Field(default=0, ge=0)
    whale_threshold_usdt: float = Field(default=100000, gt=0)

class MarketSnapshot(BaseModel):
    exchange: Literal["binance", "bybit"]
    symbol: str = Field(min_length=3, max_length=20)
    last_price: float = Field(gt=0)
    spread: Optional[float] = None
    spread_percent: Optional[float] = None
    buy_pressure_percent: float = Field(ge=0, le=100)
    sell_pressure_percent: float = Field(ge=0, le=100)
    indicators: IndicatorData
    orderbook: OrderBookData
    observed_at: Optional[str] = None

class AnalyzeRequest(BaseModel):
    snapshot: MarketSnapshot

class AnalysisResponse(BaseModel):
    symbol: str
    exchange: str
    signal: Literal["BUY_SETUP", "BEARISH_AVOID", "WAIT"]
    summary: str
    reasons: list[str]
    risks: list[str]
    invalidation: str
    entry_guidance: str
    stop_loss_guidance: str
    take_profit_guidance: str
    data_limitations: list[str]
    model: str

def check_token(token: Optional[str]):
    # Configure a long random NEXORA_API_TOKEN in Render environment variables.
    if not NEXORA_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Backend setup incomplete: NEXORA_API_TOKEN is not configured."
        )
    if token != NEXORA_API_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid NEXORA API token.")

@app.get("/")
def root():
    return {"app": APP_NAME, "status": "running", "version": "3.0.0"}

@app.get("/health")
def health():
    return {
        "status": "ok",
        "gemini_configured": bool(GEMINI_API_KEY),
        "model": GEMINI_MODEL,
        "api_auth_configured": bool(NEXORA_API_TOKEN),
    }

@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze(
    request: AnalyzeRequest,
    x_nexora_token: Optional[str] = Header(default=None),
):
    check_token(x_nexora_token)

    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")

    snapshot = request.snapshot.model_dump()
    prompt = f"""
You are the analysis component of NEXORA CRYPTO AI, a cautious spot-market
research assistant. Analyze ONLY the supplied market snapshot.

STRICT RULES:
- This is not financial advice and you do not execute trades.
- Never invent prices, indicators, support/resistance, volume, news, or order-flow facts.
- Order-book values are visible resting limit orders, not executed volume.
- A large visible order is not proof of a whale identity or intent; it can be cancelled.
- If signals conflict, data is missing, or evidence is weak, choose WAIT.
- Do not treat buy/sell pressure alone as a trade signal.
- Do not promise profit or claim certainty.
- Entry/stop/target guidance must be conditional and must not invent exact prices.
- Do not provide leverage or futures instructions. This system is spot-focused.
- Return valid JSON only, matching the requested fields.

Allowed signal values:
BUY_SETUP = multiple supplied indicators support a cautiously bullish setup.
BEARISH_AVOID = supplied indicators support bearish conditions; avoid initiating a new spot buy.
WAIT = insufficient, mixed, or unreliable evidence.

Required JSON fields:
signal, summary, reasons (array), risks (array), invalidation,
entry_guidance, stop_loss_guidance, take_profit_guidance, data_limitations (array).

MARKET SNAPSHOT:
{json.dumps(snapshot, ensure_ascii=False)}
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        raw = response.text or ""
        result = json.loads(raw)
        allowed = {"BUY_SETUP", "BEARISH_AVOID", "WAIT"}
        signal = result.get("signal")
        if signal not in allowed:
            signal = "WAIT"

        def safe_list(value):
            return [str(x)[:300] for x in value[:8]] if isinstance(value, list) else []

        return AnalysisResponse(
            symbol=request.snapshot.symbol.upper(),
            exchange=request.snapshot.exchange,
            signal=signal,
            summary=str(result.get("summary", "Analysis unavailable."))[:1000],
            reasons=safe_list(result.get("reasons")),
            risks=safe_list(result.get("risks")),
            invalidation=str(result.get("invalidation", "Not established from supplied data."))[:500],
            entry_guidance=str(result.get("entry_guidance", "Wait for confirmation."))[:500],
            stop_loss_guidance=str(result.get("stop_loss_guidance", "Define risk before any trade."))[:500],
            take_profit_guidance=str(result.get("take_profit_guidance", "No target established."))[:500],
            data_limitations=safe_list(result.get("data_limitations")),
            model=GEMINI_MODEL,
        )
    except json.JSONDecodeError:
        raise HTTPException(status_code=502, detail="Gemini returned invalid JSON. Retry later.")
    except Exception as exc:
        # Do not expose API keys or provider internals to the browser.
        print(f"Gemini analysis error: {type(exc).__name__}: {exc}")
        raise HTTPException(status_code=502, detail="AI analysis provider error. Check backend logs.")
