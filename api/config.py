from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PRICING_", env_file=".env", extra="ignore")

    competitor_api_url: str = ""
    redis_url: str = ""
    kafka_bootstrap: str = ""
    kafka_topic_price_updates: str = "price.updates"


settings = Settings()
