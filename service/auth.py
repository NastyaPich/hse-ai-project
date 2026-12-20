import os
from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

from service.schemas import Token

oauth2 = OAuth2PasswordBearer(tokenUrl="/token")
ISSUER = "london-house-price"


def secret() -> str:
    key = os.getenv("JWT_SECRET", "")
    if len(key) < 32:
        raise RuntimeError("JWT_SECRET must have at least 32 characters")
    return key


def unauthorized() -> HTTPException:
    return HTTPException(401, "Неверные учётные данные или токен",
                         headers={"WWW-Authenticate": "Bearer"})


def issue_token(form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    expected_user = os.environ["ADMIN_USERNAME"]
    expected_password = os.environ["ADMIN_PASSWORD"]
    user_ok = compare_digest(form.username.encode(), expected_user.encode())
    password_ok = compare_digest(form.password.encode(), expected_password.encode())
    if not (user_ok and password_ok):
        raise unauthorized()
    now = datetime.now(UTC)
    payload = {"sub": expected_user, "iss": ISSUER, "iat": now,
               "exp": now + timedelta(minutes=30)}
    return Token(access_token=jwt.encode(payload, secret(), algorithm="HS256"))


def require_admin(token: Annotated[str, Depends(oauth2)]) -> None:
    try:
        payload = jwt.decode(token, secret(), algorithms=["HS256"], issuer=ISSUER,
                             options={"require": ["exp", "sub", "iat", "iss"]})
    except jwt.InvalidTokenError:
        raise unauthorized() from None
    if payload["sub"] != os.environ["ADMIN_USERNAME"]:
        raise HTTPException(403, "Нет доступа к истории")
