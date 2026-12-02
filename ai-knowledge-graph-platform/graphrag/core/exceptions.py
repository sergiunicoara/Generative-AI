class GraphRAGError(Exception):
    """Base exception for all GraphRAG errors."""


class EvaluationError(GraphRAGError):
    """Raised when RAGAS evaluation fails."""


class MessagingError(GraphRAGError):
    """Raised when RabbitMQ publish/consume fails."""
