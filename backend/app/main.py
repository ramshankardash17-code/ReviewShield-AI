"""FastAPI application entrypoint for ReviewShield AI."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import analytics, dashboard, entities, investigations, reviews
from app.core.config import get_settings
from app.core.logging import logger
from app.database.seed import seed_demo_data
from app.database.session import SessionLocal, init_db
from app.ml.prediction import get_predictor

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize schema, load lightweight ML artifact (if present), and seed demo data."""
    logger.info("Starting %s (%s)...", settings.APP_NAME, settings.ENVIRONMENT)
    init_db()
    predictor = get_predictor()
    logger.info("ML Model Status: %s", predictor.get_status()["message"])

    if settings.SEED_DEMO_DATA:
        db = SessionLocal()
        try:
            seed_demo_data(db)
        finally:
            db.close()
    yield
    logger.info("Shutting down %s.", settings.APP_NAME)


app = FastAPI(
    title=settings.APP_NAME,
    description="Explainable Fake Review Detection & Investigation Platform API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def safe_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Log error server-side without leaking stack traces to the frontend."""
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again."},
    )


@app.get("/", tags=["Health"])
def root_info():
    """Friendly root endpoint pointing to API health and documentation."""
    return {
        "service": settings.APP_NAME,
        "status": "running",
        "health": f"{settings.API_V1_PREFIX}/health",
        "docs": "/docs",
    }


@app.get(f"{settings.API_V1_PREFIX}/health", tags=["Health"])
def health_check():
    """Health check endpoint verifying API, DB dialect, and ML artifact status."""
    predictor = get_predictor()
    return {
        "status": "healthy",
        "service": settings.APP_NAME,
        "environment": settings.ENVIRONMENT,
        "database_backend": "postgresql" if "postgresql" in settings.DATABASE_URL else "sqlite",
        "model_available": predictor.is_ready,
        "groq_configured": bool(settings.GROQ_API_KEY.strip()),
    }


app.include_router(dashboard.router, prefix=settings.API_V1_PREFIX)
app.include_router(reviews.router, prefix=settings.API_V1_PREFIX)
app.include_router(entities.router, prefix=settings.API_V1_PREFIX)
app.include_router(investigations.router, prefix=settings.API_V1_PREFIX)
app.include_router(analytics.router, prefix=settings.API_V1_PREFIX)
