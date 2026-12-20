from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

# 1. Define your Pydantic schema
class MovieReview(BaseModel):
    title: str = Field(description="The title of the movie")
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        description="Overall sentiment of the review"
    )
    rating: Optional[int] = Field(
        default=None, description="Rating out of 10, if mentioned"
    )
    key_themes: list[str] = Field(description="Main themes discussed")

# 2. Initialize your model (works with OpenAI, Anthropic, Gemini, etc.)
llm = init_chat_model("gpt-4o-mini", model_provider="openai")

# 3. Bind the schema to the model
structured_llm = llm.with_structured_output(MovieReview)

# 4. Invoke and receive a validated MovieReview instance
result = structured_llm.invoke(
    "Inception (2010) was a mind-bending thriller about dreams within dreams. Easy 9/10."
)

print(result.title)      # "Inception"
print(result.sentiment)  # "positive"
print(result.rating)     # 9



from langchain.agents import create_agent

agent = create_agent(model="gpt-4o", tools=[], response_format=MovieReview)
state = agent.invoke({"messages": [{"role": "user", "content": "Review Dune 2: 10/10 sci-fi."}]})
review_obj = state["structured_response"]
