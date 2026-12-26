"""Pydantic data contracts for the O-UVC API and provenance records."""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class HistoricalPeriod(str, Enum):
    ONE_WEEK = "1w"
    ONE_MONTH = "1m"
    THREE_MONTHS = "3m"
    SIX_MONTHS = "6m"
    ONE_YEAR = "1y"
    TWO_YEARS = "2y"
    FIVE_YEARS = "5y"
    CUSTOM = "custom"


class ReturnMethod(str, Enum):
    SIMPLE = "simple"
    LOG = "log"


class DataDelayStatus(str, Enum):
    REAL_TIME = "real_time"
    DELAYED = "delayed"
    END_OF_DAY = "end_of_day"
    HISTORICAL = "historical"


class SolverType(str, Enum):
    EXACT_ENUMERATION = "exact_enumeration"
    SIMULATED_ANNEALING = "simulated_annealing"
    QAOA_STATEVECTOR = "qaoa_statevector"
    QAOA_NOISY_SIM = "qaoa_noisy_sim"
    QAOA_IBM_RUNTIME = "qaoa_ibm_runtime"


class IBMExecutionMode(str, Enum):
    WARM_START_HARDWARE = "warm_start_hardware"
    SESSION_CLOSED_LOOP = "session_closed_loop"


class QAOAOptimizer(str, Enum):
    COBYLA = "COBYLA"
    NELDER_MEAD = "Nelder-Mead"
    SPSA = "SPSA"


class AllocationMethod(str, Enum):
    EQUAL_WEIGHT = "equal_weight"
    INVERSE_VOLATILITY = "inverse_volatility"
    MARKOWITZ_MVO = "markowitz_mvo"


class StockInfo(BaseModel):
    ticker: str
    company: str
    exchange: str
    currency: str
    sector: str
    industry: str = "General"
    market_cap_usd_b: Optional[float] = None
    avg_daily_volume_m: Optional[float] = None
    provider_beta: Optional[float] = None
    status: str = "active"  # active | delisted | renamed | limited_history
    status_note: Optional[str] = None
    has_data: bool = True


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    benchmark: str = Field(default="SPY", min_length=1, max_length=16)
    currency: str = Field(default="USD", min_length=3, max_length=6)
    provider: str = Field(default="local_research")
    tickers: list[str] = Field(default_factory=list)
    description: str = ""


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    benchmark: Optional[str] = None
    currency: Optional[str] = None
    provider: Optional[str] = None
    tickers: Optional[list[str]] = None
    description: Optional[str] = None


class ProjectRecord(BaseModel):
    project_id: str
    name: str
    benchmark: str
    currency: str
    provider: str
    tickers: list[str]
    description: str
    created_at: str
    updated_at: str


class MarketDataRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=1)
    benchmark: str = "SPY"
    provider: str = "local_research"
    period: HistoricalPeriod = HistoricalPeriod.ONE_YEAR
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    return_method: ReturnMethod = ReturnMethod.SIMPLE
    risk_free_rate: float = Field(default=0.04, ge=0.0, le=0.25)
    min_coverage_ratio: float = Field(default=0.80, ge=0.1, le=1.0)
    force_refresh: bool = False

    @model_validator(mode="after")
    def validate_custom_dates(self) -> "MarketDataRequest":
        if self.period == HistoricalPeriod.CUSTOM:
            if not self.start_date or not self.end_date:
                raise ValueError("start_date and end_date are required for custom range.")
            if self.start_date >= self.end_date:
                raise ValueError("start_date must be earlier than end_date.")
        return self


class PortfolioConstraints(BaseModel):
    # First constraint: exclude stocks whose Financial Beta is outside [0, 1] before circuit generation
    require_stock_beta_0_to_1: bool = False
    # Cardinality: either exact K or [min_k, max_k]
    exact_k: Optional[int] = Field(default=3, ge=1)
    min_k: Optional[int] = Field(default=None, ge=1)
    max_k: Optional[int] = Field(default=None, ge=1)
    # Sector concentration: max stocks per sector (global cap or per-sector map)
    max_per_sector: Optional[int] = Field(default=None, ge=1)
    sector_caps: dict[str, int] = Field(default_factory=dict)
    # Risk & liquidity thresholds
    max_portfolio_beta: Optional[float] = Field(default=None, gt=0.0)
    max_stock_volatility: Optional[float] = Field(default=None, gt=0.0)
    min_avg_daily_volume_m: Optional[float] = Field(default=None, ge=0.0)
    min_market_cap_b: Optional[float] = Field(default=None, ge=0.0)
    # Inclusion / exclusion lists
    mandatory_tickers: list[str] = Field(default_factory=list)
    excluded_tickers: list[str] = Field(default_factory=list)
    # Objective risk-aversion lambda
    risk_aversion_lambda: float = Field(default=0.5, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "PortfolioConstraints":
        if self.exact_k is None and (self.min_k is None or self.max_k is None):
            raise ValueError("Provide either exact_k or both min_k and max_k.")
        if self.min_k is not None and self.max_k is not None and self.min_k > self.max_k:
            raise ValueError("min_k cannot exceed max_k.")
        overlap = set(self.mandatory_tickers) & set(self.excluded_tickers)
        if overlap:
            raise ValueError(f"Tickers cannot be both mandatory and excluded: {sorted(overlap)}")
        return self


class OptimizationRequest(BaseModel):
    project_id: Optional[str] = None
    market_request: MarketDataRequest
    constraints: PortfolioConstraints
    solver_type: SolverType = SolverType.QAOA_STATEVECTOR
    # QAOA configuration
    qaoa_depth_p: int = Field(default=2, ge=1, le=6)
    shots: int = Field(default=1024, ge=64, le=16384)
    optimizer: QAOAOptimizer = QAOAOptimizer.COBYLA
    max_iterations: int = Field(default=40, ge=5, le=300)
    noise_rate: float = Field(default=0.015, ge=0.0, le=0.25)
    seed: int = 42
    # Optional explicit QAOA angle overrides (QAOA gamma / QAOA beta rotation angles)
    custom_qaoa_gamma: Optional[list[float]] = None
    custom_qaoa_beta: Optional[list[float]] = None
    include_market_index_qubit: bool = False
    # IBM Quantum Runtime controls
    ibm_backend_name: Optional[str] = None
    ibm_execution_mode: IBMExecutionMode = IBMExecutionMode.WARM_START_HARDWARE
    wait_for_ibm_result: bool = True
    # Candidate retention & allocation
    top_n: int = Field(default=20, ge=1, le=200)
    allocation_method: AllocationMethod = AllocationMethod.EQUAL_WEIGHT
    capital_usd: float = Field(default=100000.0, gt=0.0)
    # Classical SA settings
    sa_steps: int = Field(default=1500, ge=100, le=50000)
    sa_restarts: int = Field(default=12, ge=1, le=100)


class CredentialsUpdateRequest(BaseModel):
    ibm_quantum_token: Optional[str] = None
    ibm_quantum_instance: Optional[str] = None
    ibm_quantum_channel: Optional[str] = None
    polygon_api_key: Optional[str] = None
    polygon_realtime_licensed: Optional[bool] = None
    tiingo_api_key: Optional[str] = None


class BetaSweepRequest(BaseModel):
    market_request: MarketDataRequest
    constraints: PortfolioConstraints
    qaoa_depth_p: int = Field(default=1, ge=1, le=6)
    gamma_value: float = Field(default=0.45)
    beta_min: float = Field(default=0.0, ge=0.0, le=6.2832)
    beta_max: float = Field(default=3.1416, ge=0.0, le=6.2832)
    num_points: int = Field(default=15, ge=3, le=41)
    shots: int = Field(default=512, ge=64, le=8192)
    use_ibm_runtime: bool = False
    ibm_backend_name: Optional[str] = None
    include_market_index_qubit: bool = False
    seed: int = 42


class CircuitTemplate(str, Enum):
    EVEN_STOCKS_MARKET_INDEX = "even_stocks_market_index"
    RY_CNOT_COMPOSER = "ry_cnot_composer"
    BETA_RISK_COUPLED = "beta_risk_coupled"
    QAOA_PORTFOLIO = "qaoa_portfolio"
    CUSTOM_QASM = "custom_qasm"


class BetaEncodingMode(str, Enum):
    ONE_MINUS_BETA = "one_minus_beta"
    TARGET_BETA_TILT = "target_beta_tilt"
    DIRECT_BETA_ANGLE = "direct_beta_angle"
    QAOA_COST_MIXER = "qaoa_cost_mixer"


class CircuitLabRequest(BaseModel):
    market_request: MarketDataRequest
    require_stock_beta_0_to_1: bool = False
    circuit_template: CircuitTemplate = CircuitTemplate.EVEN_STOCKS_MARKET_INDEX
    beta_encoding_mode: BetaEncodingMode = BetaEncodingMode.ONE_MINUS_BETA
    market_index_rise_prob: float = Field(default=0.60, ge=0.0, le=1.0)
    target_financial_beta: float = Field(default=1.0, gt=0.0, le=5.0)
    beta_scale: float = Field(default=0.6, ge=-3.14, le=3.14)
    base_theta: float = Field(default=1.2, ge=0.0, le=6.2832)
    qaoa_gamma: float = Field(default=0.45)
    qaoa_beta_angle: float = Field(default=0.55)
    custom_thetas: dict[str, float] = Field(default_factory=dict)
    custom_qasm: Optional[str] = None
    inject_beta_layer_on_custom: bool = True
    risk_aversion_lambda: float = Field(default=0.5, ge=0.0, le=100.0)
    exact_k: Optional[int] = Field(default=None, ge=1)
    shots: int = Field(default=1024, ge=64, le=16384)
    backend_target: str = Field(default="local_statevector", pattern="^(local_statevector|local_noisy|ibm_runtime)$")
    noise_rate: float = Field(default=0.015, ge=0.0, le=0.25)
    ibm_backend_name: Optional[str] = None
    allocation_method: AllocationMethod = AllocationMethod.EQUAL_WEIGHT
    capital_usd: float = Field(default=100000.0, gt=0.0)
    seed: int = 42


class AllocationRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=1)
    market_request: MarketDataRequest
    method: AllocationMethod = AllocationMethod.MARKOWITZ_MVO
    capital_usd: float = Field(default=100000.0, gt=0.0)
    min_weight: float = Field(default=0.05, ge=0.0, le=1.0)
    max_weight: float = Field(default=0.60, ge=0.05, le=1.0)
    risk_aversion_lambda: float = Field(default=0.5, ge=0.0, le=100.0)


class BacktestRequest(BaseModel):
    project_id: Optional[str] = None
    selected_tickers: list[str] = Field(..., min_length=1)
    weights: Optional[dict[str, float]] = None
    allocation_method: AllocationMethod = AllocationMethod.EQUAL_WEIGHT
    benchmark: str = "SPY"
    provider: str = "local_research"
    period: HistoricalPeriod = HistoricalPeriod.TWO_YEARS
    start_date: Optional[date] = None
    end_date: Optional[date] = None
    rebalance_frequency: str = Field(default="monthly", pattern="^(weekly|monthly|quarterly)$")
    transaction_cost_bps: float = Field(default=10.0, ge=0.0, le=200.0)
    slippage_bps: float = Field(default=5.0, ge=0.0, le=200.0)
    train_lookback_days: int = Field(default=60, ge=10, le=252)
    initial_capital: float = Field(default=100000.0, gt=0.0)


class GenericMessage(BaseModel):
    status: str
    detail: str
    data: Optional[dict[str, Any]] = None
