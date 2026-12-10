"""The web service: GET /health and POST /ask, as API_CONTRACT.md describes."""
import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.assistant import Assistant, AssistantError

load_dotenv(encoding="utf-8")  # read .env before anything needs the settings
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """What a valid request body must look like."""

    question: str = Field(min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value  # unchanged: the contract wants it echoed exactly


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant()  # build the search index once, at startup
    yield


app = FastAPI(title="Company Policy Q&A Assistant", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
def bad_request(request: Request, error: RequestValidationError) -> JSONResponse:
    """Missing, blank, too long, wrong type, or not JSON."""
    message = "question must be a non-blank string of 1 to 1000 characters"
    return JSONResponse(status_code=422, content={"error": message})


@app.exception_handler(AssistantError)
def assistant_failed(request: Request, error: AssistantError) -> JSONResponse:
    return JSONResponse(status_code=500, content={"error": str(error)})


@app.exception_handler(Exception)
def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    log.error("Unexpected error: %r", error)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# A plain "def" lets FastAPI handle several slow requests at the same time.
@app.post("/ask")
def ask(body: AskRequest, request: Request) -> dict:
    result = request.app.state.assistant.ask(body.question)
    return {"question": body.question, **result}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))