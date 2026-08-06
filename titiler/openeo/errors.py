"""titiler.openeo errors.

This module implements the OpenEO API error handling specification.
See: https://api.openeo.org/#section/API-Principles/Error-Handling
"""

import logging
from typing import List, Optional

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette import status


class OpenEOException(Exception):
    """Base class for OpenEO API exceptions."""

    def __init__(
        self,
        message: str,
        code: str,
        status_code: int = status.HTTP_400_BAD_REQUEST,
        id: Optional[str] = None,
        url: Optional[str] = None,
    ):
        """Initialize error with required OpenEO error fields.

        Args:
            message: Explains what went wrong and how to fix it
            code: Machine-readable error code
            status_code: HTTP status code
            id: Optional unique error instance identifier
            url: Optional URL with more information about the error
        """
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.id = id
        self.url = url

    def to_dict(self) -> dict:
        """Convert error to OpenEO API compliant dict format."""
        error = {
            "code": self.code,
            "message": self.message,
        }
        if self.id:
            error["id"] = self.id
        if self.url:
            error["url"] = self.url
        return error


class ExceptionHandler:
    """Class to handle all OpenEO API exceptions."""

    def __init__(
        self,
        logger: logging.Logger,
        cors_origins: Optional[List[str]] = None,
        cors_allow_credentials: bool = False,
    ):
        """Initialize exception handler with a logger.

        Args:
            logger: Logger instance to log exceptions
            cors_origins: Origins allowed by CORSMiddleware. Error responses
                mirror this policy; see ``_cors_headers``.
            cors_allow_credentials: Whether CORSMiddleware was configured with
                ``allow_credentials``. Mirrored so the error path answers with
                the same headers the middleware would have sent.
        """
        self.logger = logger
        self.cors_origins = list(cors_origins or [])
        self.cors_allow_credentials = cors_allow_credentials

    def _cors_headers(self, request: Request) -> dict:
        """Build CORS headers for an error response.

        The handler registered against bare ``Exception`` runs in Starlette's
        ``ServerErrorMiddleware``, which sits *outside* ``CORSMiddleware``, so
        its responses never pick up CORS headers. Without them the browser
        rejects the response and the client sees only "NetworkError" instead
        of the openEO error body. The other handlers run inside
        ``CORSMiddleware`` and would be covered already; setting the headers
        for all of them keeps the behaviour uniform.

        The headers mirror what ``CORSMiddleware.send`` would have produced for
        the same request, so the error path neither widens a restricted
        ``cors_origins`` allowlist nor diverges from the policy applied to
        successful responses.
        """
        origin = request.headers.get("origin")
        if not origin or not self.cors_origins:
            return {}

        allow_all_origins = "*" in self.cors_origins
        if not allow_all_origins and origin not in self.cors_origins:
            return {}

        headers = {"access-control-expose-headers": "*"}

        # A wildcard policy answers "*" — except with credentials enabled,
        # where the spec requires an explicit origin. This is exactly the
        # branch CORSMiddleware takes in `allow_explicit_origin`.
        if allow_all_origins and not self.cors_allow_credentials:
            headers["access-control-allow-origin"] = "*"
        else:
            headers["access-control-allow-origin"] = origin
            headers["vary"] = "Origin"

        if self.cors_allow_credentials:
            headers["access-control-allow-credentials"] = "true"

        return headers

    def openeo_exception_handler(
        self, request: Request, exc: OpenEOException
    ) -> JSONResponse:
        """Handle OpenEO exceptions."""
        self.logger.error(f"OpenEO Exception: {exc.message}", exc_info=exc)
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
            headers=self._cors_headers(request),
        )

    def validation_exception_handler(
        self, request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Handle FastAPI validation errors."""
        self.logger.error(f"Validation Error: {str(exc)}", exc_info=exc)
        return JSONResponse(
            status_code=400,
            content={
                "code": "InvalidRequest",
                "message": str(exc),
            },
            headers=self._cors_headers(request),
        )

    def http_exception_handler(
        self, request: Request, exc: HTTPException
    ) -> JSONResponse:
        """Handle HTTP exceptions."""
        self.logger.error(f"HTTP Exception: {exc.detail}", exc_info=exc)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "code": "Internal" if exc.status_code >= 500 else "InvalidRequest",
                "message": exc.detail,
            },
            headers=self._cors_headers(request),
        )

    def general_exception_handler(
        self, request: Request, exc: Exception
    ) -> JSONResponse:
        """Handle general exceptions.

        This is a safety net for exceptions that are not (yet) raised as a
        specific ``OpenEOException`` subclass. ``ValueError``/``TypeError`` are
        treated as client-input errors, since process implementations raise
        them for bad parameter values/types; anything else is a genuine
        server fault, reported with the standardized ``Internal`` code (see
        https://github.com/Open-EO/openeo-api/blob/master/errors.json).
        """
        self.logger.error(f"General Exception: {str(exc)}", exc_info=exc)
        if isinstance(exc, (ValueError, TypeError)):
            return JSONResponse(
                status_code=400,
                content={
                    "code": "InvalidRequest",
                    "message": str(exc),
                },
                headers=self._cors_headers(request),
            )
        return JSONResponse(
            status_code=500,
            content={
                "code": "Internal",
                "message": f"Server error: {exc}",
            },
            headers=self._cors_headers(request),
        )


class ProcessParameterInvalid(OpenEOException):
    """Invalid parameter value or type."""

    def __init__(self, message: str):
        """Initialize error with invalid process parameter."""
        super().__init__(
            message=message,
            code="ProcessParameterInvalid",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class ProcessParameterRequired(OpenEOException):
    """A required process parameter is missing."""

    def __init__(self, parameter: str):
        """Initialize error with missing process parameter."""
        super().__init__(
            message=f"Required process parameter '{parameter}' is missing",
            code="ProcessParameterRequired",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class FeatureUnsupported(OpenEOException):
    """The functionality (process, parameter, ...) is not supported by this back-end."""

    def __init__(self, message: str):
        """Initialize error with the unsupported feature."""
        super().__init__(
            message=message,
            code="FeatureUnsupported",
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
        )


class DigitalElevationModelInvalid(OpenEOException):
    """The specified elevation model is not supported or invalid."""

    def __init__(self, message: str):
        """Initialize error with the invalid elevation model."""
        super().__init__(
            message=message,
            code="DigitalElevationModelInvalid",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class NoDataAvailable(OpenEOException):
    """No data available for the requested extent."""

    def __init__(
        self, message: str = "There is no data available for the given extents"
    ):
        """Initialize error with no data available."""
        super().__init__(
            message=message,
            code="NoDataAvailable",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class InvalidProcessGraph(OpenEOException):
    """The process graph is invalid."""

    def __init__(self, message: str):
        """Initialize error with invalid process graph."""
        super().__init__(
            message=message,
            code="InvalidProcessGraph",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )


class TemporalExtentEmpty(OpenEOException):
    """Invalid temporal extent."""

    def __init__(self):
        """Initialize error with empty temporal extent."""
        super().__init__(
            message="The temporal extent is empty. The second instant in time must be greater/later than the first instant in time",
            code="TemporalExtentEmpty",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        )


class AuthenticationRequired(OpenEOException):
    """Authentication is required."""

    def __init__(self):
        """Initialize error with authentication required."""
        super().__init__(
            message="Authentication is required to access this resource",
            code="AuthenticationRequired",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )


class AuthenticationFailed(OpenEOException):
    """Authentication failed."""

    def __init__(self):
        """Initialize error with authentication failed."""
        super().__init__(
            message="The provided credentials are invalid",
            code="AuthenticationFailed",
            status_code=status.HTTP_401_UNAUTHORIZED,
        )


class AccessDenied(OpenEOException):
    """Access to the resource is forbidden."""

    def __init__(self):
        """Initialize error with access denied."""
        super().__init__(
            message="You don't have permission to access this resource",
            code="AccessDenied",
            status_code=status.HTTP_403_FORBIDDEN,
        )


class ResourceNotFound(OpenEOException):
    """The requested resource was not found."""

    def __init__(self, resource_type: str, resource_id: str):
        """Initialize error with resource not found."""
        super().__init__(
            message=f"The requested {resource_type} with id '{resource_id}' does not exist",
            code="ResourceNotFound",
            status_code=status.HTTP_404_NOT_FOUND,
        )


class ServiceUnavailable(OpenEOException):
    """The service is temporarily unavailable."""

    def __init__(self, detail: str = "The service is temporarily unavailable"):
        """Initialize error with service unavailable."""
        super().__init__(
            message=detail,
            code="ServiceUnavailable",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class OutputLimitExceeded(OpenEOException):
    """The output size exceeds the maximum allowed limit."""

    def __init__(
        self,
        width: int,
        height: int,
        max_pixels: int,
        items_count: Optional[int] = None,
        bands_count: Optional[int] = None,
    ):
        """Initialize error with output size limit exceeded."""
        total_pixels = width * height * (items_count or 1) * (bands_count or 1)
        message = (
            f"Estimated output size too large: {width}x{height} pixels"
            + (f" x {items_count} items" if items_count else "")
            + (f" x {bands_count} bands" if bands_count else "")
            + f" = {total_pixels:,} total pixels (max allowed: {max_pixels:,} pixels)"
        )
        super().__init__(
            message=message,
            code="OutputLimitExceeded",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class MixedCRSError(OpenEOException):
    """The input data contains mixed coordinate reference systems."""

    def __init__(self, found_crs: str, expected_crs: str):
        """Initialize error with mixed CRS details."""
        super().__init__(
            message=f"Mixed CRS in items: found {found_crs} but expected {expected_crs}",
            code="MixedCRSError",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class ItemsLimitExceeded(OpenEOException):
    """The number of items exceeds the maximum allowed limit."""

    def __init__(self, items_count: int, max_items: int):
        """Initialize error with items limit exceeded."""
        super().__init__(
            message=f"Number of items in the workflow pipeline exceeds maximum allowed: {items_count} (max allowed: {max_items})",
            code="ItemsLimitExceeded",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class UnsupportedSTACObject(OpenEOException):
    """The STAC object type is not supported."""

    def __init__(self, object_type: str):
        """Initialize error with unsupported STAC object type."""
        super().__init__(
            message=f"Unsupported STAC object type: {object_type}",
            code="UnsupportedSTACObject",
            status_code=status.HTTP_400_BAD_REQUEST,
        )


class STACLoadError(OpenEOException):
    """Failed to load STAC object from URL."""

    def __init__(self, url: str, error: str):
        """Initialize error with STAC loading failure details."""
        super().__init__(
            message=f"Failed to read STAC from URL: {url}. Error: {error}",
            code="STACLoadError",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
