"""軽量 Zero-Torch 推論 API サーバー (FastAPI + RuriV3Lite / RuriV3RerankerLite)"""
from contextlib import asynccontextmanager
import hmac
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Union

from fastapi import Depends, FastAPI, Header, HTTPException
import onnxruntime as ort
from pydantic import BaseModel, Field, field_validator

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST_ASSETS_DIR = os.path.join(APP_ROOT, "dist_assets")
if DIST_ASSETS_DIR not in sys.path:
    sys.path.insert(0, DIST_ASSETS_DIR)

from ruri_v3_lite import RuriV3Lite  # noqa: E402
from ruri_v3_reranker_lite import RuriV3RerankerLite  # noqa: E402

logger = logging.getLogger("embedding_lite_server")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

MAX_BATCH_ITEMS = 256

_state: Dict[str, Any] = {
    "embedder": None,
    "reranker": None,
    "embed_repo_id": None,
    "rerank_repo_id": None,
}


def _env_int(name: str) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    val = int(raw)
    if val <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return val


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _verify_api_key(authorization: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("API_KEY", "").strip()
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Unauthorized")
    token = authorization[len("Bearer "):].strip()
    if not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Unauthorized")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    device = os.environ.get("DEVICE", "auto").strip() or "auto"
    if device in ("cuda", "auto") and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception as exc:
            logger.warning("onnxruntime.preload_dlls() skipped: %s", exc)

    embed_repo = os.environ.get("EMBED_REPO_ID", "Chottokun/ruri-v3-30m-lite").strip()
    embed_precision = os.environ.get("EMBED_PRECISION", "auto").strip() or "auto"
    embed_max_len = _env_int("EMBED_MAX_SEQ_LENGTH")
    logger.info(
        "Loading embedder: repo_id=%s device=%s precision=%s max_seq_length=%s",
        embed_repo, device, embed_precision, embed_max_len,
    )
    _state["embed_repo_id"] = embed_repo
    _state["embedder"] = RuriV3Lite(
        repo_id=embed_repo,
        device=device,
        precision=embed_precision,
        max_seq_length=embed_max_len,
    )

    if _env_bool("RERANK_ENABLED", True):
        rerank_repo = os.environ.get("RERANK_REPO_ID", "Chottokun/ruri-v3-reranker-310m-lite").strip()
        rerank_precision = os.environ.get("RERANK_PRECISION", "auto").strip() or "auto"
        rerank_max_len = _env_int("RERANK_MAX_LENGTH")
        logger.info(
            "Loading reranker: repo_id=%s device=%s precision=%s max_length=%s",
            rerank_repo, device, rerank_precision, rerank_max_len,
        )
        _state["rerank_repo_id"] = rerank_repo
        _state["reranker"] = RuriV3RerankerLite(
            repo_id=rerank_repo,
            device=device,
            precision=rerank_precision,
            max_length=rerank_max_len,
        )
    else:
        _state["rerank_repo_id"] = None
        _state["reranker"] = None

    yield
    _state["embedder"] = None
    _state["reranker"] = None


app = FastAPI(title="embedding-sentencepiece-lite API", version="0.1.0", lifespan=lifespan)


class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: Optional[str] = None
    max_length: Optional[int] = Field(default=None, gt=0)
    normalize_embeddings: bool = True

    @field_validator("input")
    @classmethod
    def validate_input(cls, v: Union[str, List[str]]) -> Union[str, List[str]]:
        if isinstance(v, list):
            if len(v) == 0:
                raise ValueError("input list must not be empty")
            if len(v) > MAX_BATCH_ITEMS:
                raise ValueError(f"input list exceeds maximum batch size ({MAX_BATCH_ITEMS})")
        return v


class RerankRequest(BaseModel):
    query: str
    documents: List[str]
    top_k: Optional[int] = Field(default=None, gt=0)
    max_length: Optional[int] = Field(default=None, gt=0)
    normalize: bool = True
    return_documents: bool = True

    @field_validator("documents")
    @classmethod
    def validate_documents(cls, v: List[str]) -> List[str]:
        if len(v) == 0:
            raise ValueError("documents list must not be empty")
        if len(v) > MAX_BATCH_ITEMS:
            raise ValueError(f"documents list exceeds maximum batch size ({MAX_BATCH_ITEMS})")
        return v


@app.get("/health")
def health() -> Dict[str, Any]:
    embedder = _state.get("embedder")
    reranker = _state.get("reranker")
    if embedder is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    return {
        "status": "ok",
        "embed_model": _state["embed_repo_id"],
        "embed_precision": getattr(embedder, "precision", None),
        "embed_model_filename": getattr(embedder, "model_filename", None),
        "embed_provider": embedder.session.get_providers()[0],
        "embed_dim": embedder.embedding_dim,
        "embed_max_seq_length": embedder.max_seq_length,
        "rerank_enabled": reranker is not None,
        "rerank_model": _state["rerank_repo_id"],
        "rerank_precision": getattr(reranker, "precision", None) if reranker is not None else None,
        "rerank_provider": reranker.session.get_providers()[0] if reranker is not None else None,
        "rerank_max_length": reranker.max_length if reranker is not None else None,
    }


@app.post("/v1/embeddings", dependencies=[Depends(_verify_api_key)])
def create_embeddings(req: EmbeddingRequest) -> Dict[str, Any]:
    embedder = _state.get("embedder")
    if embedder is None:
        raise HTTPException(status_code=503, detail="Embedder not ready")
    texts = [req.input] if isinstance(req.input, str) else req.input
    try:
        vectors = embedder.encode(
            texts,
            max_length=req.max_length,
            normalize_embeddings=req.normalize_embeddings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Embedding inference failed")
        raise HTTPException(status_code=500, detail="Internal inference error")

    data = [
        {"object": "embedding", "index": idx, "embedding": vec.tolist()}
        for idx, vec in enumerate(vectors)
    ]
    return {
        "object": "list",
        "model": req.model or _state["embed_repo_id"],
        "data": data,
    }


@app.post("/v1/rerank", dependencies=[Depends(_verify_api_key)])
def create_rerank(req: RerankRequest) -> Dict[str, Any]:
    reranker = _state.get("reranker")
    if reranker is None:
        raise HTTPException(status_code=503, detail="Reranker is disabled or not ready")
    try:
        results = reranker.rerank(
            query=req.query,
            documents=req.documents,
            top_k=req.top_k,
            return_documents=req.return_documents,
            normalize=req.normalize,
            max_length=req.max_length,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        logger.exception("Rerank inference failed")
        raise HTTPException(status_code=500, detail="Internal inference error")

    return {
        "model": _state["rerank_repo_id"],
        "results": results,
    }
