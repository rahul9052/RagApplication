"""
Security middleware for JWT and API Key authentication.
"""

from typing import Optional, Dict, Any
from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials
import jwt
from datetime import datetime, timedelta

from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

# API Key Security
api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)

# JWT Security
security = HTTPBearer(auto_error=False)


def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> Dict[str, Any]:
    """Verify API key authentication."""
    if api_key is None:
        # Allow requests without API key (optional authentication)
        return {"auth_type": "none"}
    
    # In production, validate against a database or secure store
    # For now, accept any non-empty API key
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API Key",
        )
    
    return {"auth_type": "api_key", "api_key": api_key}


def verify_jwt(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)) -> Dict[str, Any]:
    """Verify JWT authentication."""
    if credentials is None:
        # Allow requests without JWT (optional authentication)
        return {"auth_type": "none"}
    
    try:
        token = credentials.credentials
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
        )
        
        # Check expiration
        exp = payload.get("exp")
        if exp and datetime.utcnow().timestamp() > exp:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token has expired",
            )
        
        return {"auth_type": "jwt", "payload": payload}
    
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )


def create_jwt_token(data: Dict[str, Any]) -> str:
    """Create a JWT token."""
    to_encode = data.copy()
    
    # Add expiration
    expire = datetime.utcnow() + timedelta(minutes=settings.JWT_EXPIRATION_MINUTES)
    to_encode.update({"exp": expire})
    
    encoded_jwt = jwt.encode(
        to_encode,
        settings.JWT_SECRET_KEY,
        algorithm=settings.JWT_ALGORITHM,
    )
    
    return encoded_jwt


def verify_auth(
    api_key_result: Optional[Dict[str, Any]] = None,
    jwt_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify either API key or JWT authentication."""
    if api_key_result and api_key_result.get("auth_type") != "none":
        return api_key_result
    
    if jwt_result and jwt_result.get("auth_type") != "none":
        return jwt_result
    
    # Both authentication methods failed or not provided
    # In production, you might want to require authentication
    return {"auth_type": "none"}
