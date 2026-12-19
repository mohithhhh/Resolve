from resolve.config import Settings


def test_cors_origins_accepts_comma_separated_list(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "http://a.test, http://b.test")
    assert Settings(_env_file=None).cors_origins == ["http://a.test", "http://b.test"]


def test_langfuse_enabled_needs_both_keys(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    assert Settings(_env_file=None).langfuse_enabled is False
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    assert Settings(_env_file=None).langfuse_enabled is True
