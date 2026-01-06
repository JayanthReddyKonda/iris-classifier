from fastapi import FastAPI

from backend.database import Base, engine
from backend import models

app = FastAPI()

Base.metadata.create_all(bind=engine)

@app.get("/health")
def health():
    return {"status": "ok"}
