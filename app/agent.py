# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import google.auth
from pydantic import BaseModel, Field

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.models import Gemini
from google.adk.workflow import Workflow
from google.genai import types

_, project_id = google.auth.default()
os.environ["GOOGLE_CLOUD_PROJECT"] = project_id
os.environ["GOOGLE_CLOUD_LOCATION"] = "global"
os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"


# Define structured output for classification
class Classification(BaseModel):
    is_shipping_related: bool = Field(
        description="True if the user query is related to shipping (rates, tracking, delivery, returns). False otherwise."
    )


# Node to extract query string from user Content and store it in state
def extract_query(node_input: types.Content) -> Event:
    text = ""
    if node_input and node_input.parts:
        text = "".join(part.text for part in node_input.parts if part.text)
    return Event(output=text, state={"user_query": text})  # type: ignore


# Classifier LLM Agent
classifier_agent = LlmAgent(
    name="classifier_agent",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "Analyze the user's query and classify if it is related to shipping "
        "(shipping rates, tracking packages, delivery status, shipping times, return policies, etc.) "
        "or if it is unrelated to shipping."
    ),
    output_schema=Classification,
)


# Router node to redirect based on classification and pass the original query downstream
def router_node(ctx: Context, node_input: dict) -> Event:
    is_related = node_input.get("is_shipping_related", False)
    query = ctx.state.get("user_query", "")
    if is_related:
        return Event(output=query, route="shipping")  # type: ignore
    return Event(output=query, route="unrelated")  # type: ignore


# Shipping FAQ Agent to answer shipping questions
shipping_faq_agent = LlmAgent(
    name="shipping_faq_agent",
    model=Gemini(
        model="gemini-2.5-flash",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You are a helpful customer support representative for a shipping company. "
        "Provide clear, accurate, and polite answers to the customer's shipping questions "
        "regarding rates, tracking, delivery times, or returns."
    ),
)


# Node to politely decline unrelated questions
def decline_node(node_input: str) -> Event:
    message = (
        "I apologize, but I am only able to assist with shipping-related questions "
        "such as rates, tracking, delivery, and returns. How can I help you with your shipping needs today?"
    )
    return Event(
        output=message,
        content=types.Content(role="model", parts=[types.Part.from_text(text=message)]),
    )


# Define the graph workflow topology
root_agent = Workflow(
    name="customer_support_workflow",
    edges=[
        ("START", extract_query),
        (extract_query, classifier_agent),
        (classifier_agent, router_node),
        (router_node, shipping_faq_agent, "shipping"),
        (router_node, decline_node, "unrelated"),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
)
