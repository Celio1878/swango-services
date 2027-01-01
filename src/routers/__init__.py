"""FastAPI router registry for SwanGo Local-First Desktop Orchestrator."""

from src.routers.ai import router as ai_router
from src.routers.finances import router as finances_router
from src.routers.health import router as health_router
from src.routers.markets import router as markets_router
from src.routers.ml import router as ml_router
from src.routers.research import router as research_router
from src.routers.sharing import router as sharing_router
from src.routers.tax_reform import router as tax_reform_router
from src.routers.workspace import router as workspace_router

__all__ = [
    "ai_router",
    "finances_router",
    "health_router",
    "markets_router",
    "ml_router",
    "research_router",
    "sharing_router",
    "tax_reform_router",
    "workspace_router",
]
