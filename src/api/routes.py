# Copyright (c) Microsoft. All rights reserved.
# Licensed under the MIT license.
# See LICENSE file in the project root for full license information.

"""
Routes Module for AI Chat Application

This module defines the FastAPI routes for the AI chat application. It handles:
1. HTTP Basic Authentication (optional)
2. Index page rendering
3. Chat streaming endpoints with AI model integration
4. RAG (Retrieval-Augmented Generation) functionality using Azure AI Search

Coming from Java background, think of this as similar to Spring Boot's @RestController
where we define HTTP endpoints and their handlers.
"""

import json
import logging
import os
from typing import Dict

import fastapi
from fastapi import Request, Depends
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from azure.ai.inference.prompts import PromptTemplate
from azure.ai.inference.aio import ChatCompletionsClient

from .util import get_logger, ChatRequest
from .search_index_manager import SearchIndexManager
from azure.core.exceptions import HttpResponseError

from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from typing import Optional
import secrets

# Security configuration - similar to Spring Security's BasicAuth
security = HTTPBasic()

# Environment variables for authentication (similar to application.properties in Spring)
username = os.getenv("WEB_APP_USERNAME")
password = os.getenv("WEB_APP_PASSWORD")
basic_auth = username and password


def authenticate(credentials: Optional[HTTPBasicCredentials] = Depends(security)) -> None:
    """
    Authentication function for HTTP Basic Auth.

    This is similar to Spring Security's authentication mechanism.
    It validates credentials against environment variables.

    Args:
        credentials: HTTP Basic Auth credentials from the request

    Raises:
        HTTPException: If authentication fails (401 Unauthorized)

    Returns:
        None: Authentication successful
    """
    logger.info("🔐 Authentication check started")

    if not basic_auth:
        logger.info("⚠️ Skipping authentication: WEB_APP_USERNAME or WEB_APP_PASSWORD not set.")
        return

    logger.info(f"👤 Authenticating user: {credentials.username}")

    # Using secrets.compare_digest for timing attack protection
    # Similar to Spring Security's password encoder comparison
    correct_username = secrets.compare_digest(credentials.username, username)
    correct_password = secrets.compare_digest(credentials.password, password)

    if not (correct_username and correct_password):
        logger.warning(f"❌ Authentication failed for user: {credentials.username}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )

    logger.info(f"✅ Authentication successful for user: {credentials.username}")
    return


# Conditional dependency - only apply auth if configured
# Similar to Spring's conditional beans based on properties
auth_dependency = Depends(authenticate) if basic_auth else None

# Logger setup - similar to LoggerFactory.getLogger() in Java
logger = get_logger(
    name="azureaiapp_routes",
    log_level=logging.INFO,
    log_file_name=os.getenv("APP_LOG_FILE"),
    log_to_console=True
)

# Router setup - similar to @RestController in Spring Boot
router = fastapi.APIRouter()

# Template engine - similar to Thymeleaf in Spring Boot
templates = Jinja2Templates(directory="api/templates")


# Dependency injection functions - similar to Spring's @Autowired or @Bean
# These extract application state from the FastAPI request context

def get_chat_client(request: Request) -> ChatCompletionsClient:
    """
    Dependency injection for ChatCompletionsClient.
    Similar to Spring's @Autowired annotation.

    Args:
        request: FastAPI Request object containing application state

    Returns:
        ChatCompletionsClient: Azure AI chat client instance
    """
    logger.debug("🤖 Retrieving chat client from application state")
    return request.app.state.chat


def get_chat_model(request: Request) -> str:
    """
    Dependency injection for chat model name.

    Args:
        request: FastAPI Request object containing application state

    Returns:
        str: Name of the AI model to use for chat completions
    """
    logger.debug("📝 Retrieving chat model name from application state")
    return request.app.state.chat_model


def get_search_index_namager(request: Request) -> SearchIndexManager:
    """
    Dependency injection for SearchIndexManager (RAG functionality).

    Args:
        request: FastAPI Request object containing application state

    Returns:
        SearchIndexManager: Manager for Azure AI Search operations
    """
    logger.debug("🔍 Retrieving search index manager from application state")
    return request.app.state.search_index_manager


def serialize_sse_event(data: Dict) -> str:
    """
    Serialize data for Server-Sent Events (SSE) format.

    SSE is used for real-time streaming of chat responses to the frontend.
    This is similar to WebSocket but simpler - one-way communication from server to client.

    Args:
        data: Dictionary containing the data to serialize

    Returns:
        str: SSE formatted string with "data: " prefix and double newline suffix
    """
    logger.debug(f"📤 Serializing SSE event: {data.get('type', 'unknown')}")
    return f"data: {json.dumps(data)}\n\n"


@router.get("/", response_class=HTMLResponse)
async def index_name(request: Request, _=auth_dependency):
    """
    Index page endpoint - serves the main chat interface.

    This is similar to Spring Boot's @GetMapping("/") controller method.
    Returns an HTML response using Jinja2 templating.

    Args:
        request: FastAPI Request object
        _: Authentication dependency (ignored, just for auth check)

    Returns:
        TemplateResponse: Rendered HTML page
    """
    logger.info("🏠 Serving index page")
    logger.debug("📋 Preparing template context for index.html")

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
        }
    )


@router.post("/chat")
async def chat_stream_handler(
        chat_request: ChatRequest,
        chat_client: ChatCompletionsClient = Depends(get_chat_client),
        model_deployment_name: str = Depends(get_chat_model),
        search_index_manager: SearchIndexManager = Depends(get_search_index_namager),
        _=auth_dependency
) -> fastapi.responses.StreamingResponse:
    """
    Main chat endpoint that handles AI conversations with streaming responses.

    This is the core functionality similar to a Spring Boot @PostMapping.
    It processes chat requests and streams AI responses back to the client.

    Features:
    1. RAG (Retrieval-Augmented Generation) - searches knowledge base for context
    2. Streaming responses - real-time response chunks via Server-Sent Events
    3. Error handling with content filtering detection

    Args:
        chat_request: The incoming chat request with messages
        chat_client: Azure AI chat completion client (injected)
        model_deployment_name: Name of the AI model to use (injected)
        search_index_manager: Manager for RAG search functionality (injected)
        _: Authentication dependency (ignored, just for auth check)

    Returns:
        StreamingResponse: SSE stream containing chat response chunks
    """
    logger.info("💬 Starting chat request processing")
    logger.info(f"📨 Request contains {len(chat_request.messages)} messages")

    # Headers for Server-Sent Events streaming
    # Similar to setting response headers in Spring Boot
    headers = {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "Content-Type": "text/event-stream"
    }

    logger.debug(f"🌐 Set SSE headers: {headers}")

    if chat_client is None:
        logger.error("❌ Chat client not initialized - this should not happen")
        raise Exception("Chat client not initialized")

    async def response_stream():
        """
        Async generator function that yields chat response chunks.

        This is the core streaming logic that:
        1. Processes chat messages
        2. Optionally performs RAG search for context
        3. Calls Azure AI model for completion
        4. Streams response chunks back to client
        5. Handles errors gracefully

        Yields:
            str: SSE formatted response chunks
        """
        logger.info("🚀 Starting response stream generation")

        # Convert ChatRequest messages to the format expected by Azure AI
        # Similar to DTO mapping in Spring Boot
        messages = [{"role": message.role, "content": message.content} for message in chat_request.messages]
        logger.debug(f"🔄 Converted {len(messages)} messages for AI processing")

        # Default prompt template - basic helpful assistant
        prompt_messages = PromptTemplate.from_string('You are a helpful assistant').create_messages()
        logger.debug("📝 Using default prompt template: helpful assistant")

        # RAG Implementation: Use search index to find relevant context
        # This is like querying a database for relevant information in Java applications
        if search_index_manager is not None:
            logger.info("🔍 RAG enabled - searching for relevant context")

            context = await search_index_manager.search(chat_request)

            if context:
                logger.info(f"✅ Found context for RAG: {len(str(context))} characters")
                logger.debug(f"📄 Context preview: {str(context)[:200]}...")

                # Create enhanced prompt with retrieved context
                prompt_messages = PromptTemplate.from_string(
                    'You are a helpful assistant that answers some questions '
                    'with the help of some context data.\n\nHere is '
                    'the context data:\n\n{{context}}').create_messages(data=dict(context=context))
                logger.debug(f"🎯 Created enhanced prompt with context: {prompt_messages=}")
            else:
                logger.warning("⚠️ Unable to find the relevant information in the index for the request.")
        else:
            logger.info("🔍 RAG disabled - search index manager not available")

        try:
            logger.info("🤖 Starting AI model completion request")
            logger.debug(f"🏷️ Using model: {model_deployment_name}")

            accumulated_message = ""

            # Call Azure AI model with streaming enabled
            # Similar to calling a REST API in Java but with streaming
            chat_coroutine = await chat_client.complete(
                model=model_deployment_name,
                messages=prompt_messages + messages,
                stream=True
            )

            logger.info("📡 Receiving streaming response from AI model")

            # Process each chunk of the streaming response
            async for event in chat_coroutine:
                if event.choices:
                    first_choice = event.choices[0]
                    if first_choice.delta.content:
                        message = first_choice.delta.content
                        accumulated_message += message

                        logger.debug(f"📝 Streaming chunk: '{message[:50]}{'...' if len(message) > 50 else ''}'")

                        # Send chunk to client via SSE
                        yield serialize_sse_event({
                            "content": message,
                            "type": "message",
                        }
                        )

            logger.info(f"✅ Completed AI response - total length: {len(accumulated_message)} characters")
            logger.debug(f"📄 Full response preview: {accumulated_message[:200]}...")

            # Send final completion event
            yield serialize_sse_event({
                "content": accumulated_message,
                "type": "completed_message",
            })

        except BaseException as e:
            logger.error(f"❌ Error during AI completion: {type(e).__name__}: {str(e)}")

            error_processed = False
            response = "There is an error!"

            # Special handling for Azure AI content filtering errors
            # This is specific to Azure AI services
            try:
                if '(content_filter)' in e.args[0]:
                    logger.warning("🛡️ Content filter triggered - processing safety issues")

                    rai_dict = e.response.json()['error']['innererror']['content_filter_result']
                    errors = []

                    for k, v in rai_dict.items():
                        if v['filtered']:
                            if 'severity' in v:
                                errors.append(f"{k}, severity: {v['severity']}")
                            else:
                                errors.append(k)

                    error_text = f"We have found the next safety issues in the response: {', '.join(errors)}"
                    logger.error(f"🚫 Safety issues detected: {error_text}")
                    response = error_text
                    error_processed = True

            except BaseException as inner_e:
                logger.error(f"⚠️ Error while processing content filter error: {inner_e}")
                pass

            # Generic error handling
            if not error_processed:
                error_text = str(e)
                logger.error(f"💥 Generic error: {error_text}")
                response = error_text

            # Send error response to client
            yield serialize_sse_event({
                "content": response,
                "type": "completed_message",
            })

        # Signal end of stream
        logger.info("🏁 Ending response stream")
        yield serialize_sse_event({
            "type": "stream_end"
        })

    logger.info("📤 Returning streaming response to client")
    return StreamingResponse(response_stream(), headers=headers)
