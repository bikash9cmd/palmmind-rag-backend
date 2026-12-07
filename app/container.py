"""Wires the services together once per process. Tests build their own Container with fakes."""

from dataclasses import dataclass

from qdrant_client import QdrantClient
from redis import Redis
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.session import init_db, make_engine, make_session_factory
from app.services.booking import BookingService
from app.services.chat import ChatService
from app.services.embeddings import Embedder, FastEmbedEmbedder
from app.services.ingestion import IngestionService
from app.services.llm import ChatModel, OpenAICompatibleChatModel
from app.services.memory import ChatMemory
from app.services.vector_store import QdrantVectorStore


@dataclass
class Container:
    settings: Settings
    engine: Engine
    session_factory: sessionmaker[Session]
    store: QdrantVectorStore
    memory: ChatMemory
    ingestion: IngestionService
    bookings: BookingService
    chat: ChatService


def build_container(
    settings: Settings,
    *,
    llm: ChatModel | None = None,
    embedder: Embedder | None = None,
    qdrant: QdrantClient | None = None,
    redis: Redis | None = None,
) -> Container:
    engine = make_engine(settings.database_url)
    init_db(engine)
    embedder = embedder or FastEmbedEmbedder(settings.embedding_model)
    store = QdrantVectorStore(
        qdrant or QdrantClient(url=settings.qdrant_url), settings.qdrant_collection, embedder.dimension
    )
    memory = ChatMemory(
        redis or Redis.from_url(settings.redis_url), settings.memory_max_messages, settings.memory_ttl_s
    )
    llm = llm or OpenAICompatibleChatModel(
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        base_url=settings.llm_base_url,
        timeout_s=settings.llm_timeout_s,
    )
    bookings = BookingService(settings.timezone)
    return Container(
        settings=settings,
        engine=engine,
        session_factory=make_session_factory(engine),
        store=store,
        memory=memory,
        ingestion=IngestionService(embedder, store, settings.chunk_size, settings.chunk_overlap),
        bookings=bookings,
        chat=ChatService(
            llm,
            embedder,
            store,
            memory,
            bookings,
            top_k=settings.retrieval_top_k,
            min_score=settings.retrieval_min_score,
        ),
    )
