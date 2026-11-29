"""Authentication endpoints: register, login, and current user."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.db import get_db
from core.user import (
    UserDetail,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from src.models.db_models import User

router = APIRouter(prefix="/auth", tags=["Auth"])


class RegisterRequest(BaseModel):
    username: str
    password: str
    organization_name: str = "default"


class LoginRequest(BaseModel):
    username: str
    password: str


def _auth_payload(user: User) -> dict:
    detail = UserDetail(
        user_id=user.user_id,
        username=user.username,
        role=user.role,
        organization_name=user.organization_name,
    )
    return {
        "access_token": create_access_token(detail),
        "token_type": "bearer",
        "user": detail.model_dump(),
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
):
    username = payload.username.strip().lower()
    org = payload.organization_name.strip()
    if len(username) < 3:
        raise HTTPException(400, "Username must be at least 3 characters.")
    if len(payload.password) < 6:
        raise HTTPException(400, "Password must be at least 6 characters.")
    if not org:
        raise HTTPException(400, "Organization name is required.")

    def _create_user() -> User:
        if db.query(User).filter_by(username=username).first():
            raise HTTPException(409, f"Username '{username}' is already registered.")
        user = User(
            username=username,
            password_hash=hash_password(payload.password),
            role="user",
            organization_name=org,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        return user

    user = await asyncio.to_thread(_create_user)
    return _auth_payload(user)


@router.post("/login")
async def login(
    payload: LoginRequest,
    db: Session = Depends(get_db),
):
    username = payload.username.strip().lower()

    def _authenticate() -> User:
        user = db.query(User).filter_by(username=username).first()
        if not user or not verify_password(payload.password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
            )
        return user

    user = await asyncio.to_thread(_authenticate)
    return _auth_payload(user)


@router.get("/me", response_model=UserDetail)
async def me(current_user: UserDetail = Depends(get_current_user)):
    return current_user

