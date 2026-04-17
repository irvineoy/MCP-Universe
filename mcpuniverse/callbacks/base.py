"""
Base classes for callbacks
"""
# pylint: disable=too-few-public-methods,broad-exception-caught
import datetime
from enum import Enum
from typing import List
from pydantic import BaseModel, Field
from mcpuniverse.common.misc import AutodocABCMeta
from mcpuniverse.common.logger import get_logger


class MessageType(str, Enum):
    """
    Callback message types.
    """
    EVENT = "event"
    STATE = "state"
    RESPONSE = "response"
    STATUS = "status"
    REPORT = "report"
    LOG = "log"
    ERROR = "error"
    PROGRESS = "progress"


class Event(str, Enum):
    """
    Callback events.
    """
    BEFORE_CALL = "before_call"
    AFTER_CALL = "after_call"


class Status(str, Enum):
    """
    Running status of LLMs, MCPs and agents.
    """
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNKNOWN = "unknown"


class CallbackMessage(BaseModel):
    """
    The data class for callback messages/parameters.
    """
    source: str = Field(description="The message source ID in the format `project_id:llm/agent/mcp:name`")
    type: MessageType = Field(default="", description="The message type")
    project_id: str = Field(default="", description="The project ID")
    data: str | dict = Field(default="", description="The message data")
    metadata: dict = Field(default_factory=dict, description="The message metadata")
    timestamp: float = Field(default=0, description="The message timestamp")


class BaseCallback(metaclass=AutodocABCMeta):
    """
    The base class for callback functions.
    """

    def __init__(self):
        self._logger = get_logger(self.__class__.__name__)

    def call(self, message: CallbackMessage, **kwargs):
        """Process the input message."""

    async def call_async(self, message: CallbackMessage, **kwargs):
        """Process the input message."""

    def __call__(self, message: CallbackMessage, **kwargs):
        """Process the input message."""
        try:
            self.call(message, **kwargs)
        except Exception as e:
            self._logger.error("Callback error: %s", str(e))


def send_message(callbacks: BaseCallback | List[BaseCallback], message: CallbackMessage):
    """Send a message to all the callbacks"""
    if message.timestamp == 0:
        message.timestamp = datetime.datetime.now(datetime.timezone.utc).timestamp()
    if callbacks is None:
        return
    if isinstance(callbacks, BaseCallback):
        callbacks = [callbacks]
    for callback in callbacks:
        callback(message)
