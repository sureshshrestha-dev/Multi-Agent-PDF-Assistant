from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

bearer = HTTPBearer()


class UserDetail(BaseModel):
    user_id: str
    username: str
    role: str = "user"
    organization_name: str


MOCK_USERS = {
    "user-1": UserDetail(user_id="user-1", username="alice", organization_name="acme"),
    "admin-1": UserDetail(user_id="admin-1", username="bob", role="admin", organization_name="acme"),
}


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
) -> UserDetail:
    user = MOCK_USERS.get(credentials.credentials)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user