"""Secret scrubbing and redaction: values out, placeholders and docs stay."""
from rag.secrets import is_secret_path, redact, scrub_secrets


def test_scrub_known_key_formats():
    # synthetic fixtures; the Slack-shaped one is built at runtime because a
    # literal xoxb-... pattern trips GitHub push protection (secret scanning)
    # even though the value is fake
    cases = [
        "key sk-1234567890abcdefghij here",
        "ghp_16C7e42F292c6912E7710c838347Ae178B4a",
        "AKIAIOSFODNN7EXAMPLE",
        "xoxb-" + "123456789012-abcdefghijklmnop",
        "-----BEGIN RSA PRIVATE KEY-----",
    ]
    for text in cases:
        out, n = scrub_secrets(text)
        assert n >= 1, f"not scrubbed: {text}"
        assert "[REDACTED]" in out


def test_scrub_dsn_keeps_url_readable():
    out, n = scrub_secrets("postgres://user:secretpass@db.example.com:5432/app")
    assert n == 1
    assert "db.example.com:5432/app" in out
    assert "secretpass" not in out
    assert "[REDACTED]" in out


def test_scrub_basic_auth_in_commands():
    out, n = scrub_secrets("curl -u admin:S3cr3tValue https://example.com")
    assert n == 1
    assert "S3cr3tValue" not in out
    assert "admin:" in out


def test_scrub_placeholders_untouched():
    for text in (
        "password: changeme",
        "api_key = ${DEPLOY_KEY}",
        "token: \"<your-token>\"",
        "password = \"Password\"",
    ):
        out, n = scrub_secrets(text)
        assert out == text, f"placeholder was mangled: {text!r} -> {out!r} (n={n})"


def test_scrub_plain_text_untouched():
    text = "def hello():\n    return 'world'\n"
    out, n = scrub_secrets(text)
    assert out == text and n == 0


def test_is_secret_path():
    assert is_secret_path(".env")
    assert is_secret_path("config/secrets.yaml")
    assert is_secret_path("id_rsa")
    assert is_secret_path("server.pem")
    assert is_secret_path("aws_credentials.json")
    assert is_secret_path(".netrc")
    # working code and documentation are NOT secret stores by name
    assert not is_secret_path(".env.example")
    assert not is_secret_path("src/auth/password-reset.ts")
    assert not is_secret_path("docs/SECRETS.md")
    assert not is_secret_path("src/main.py")


def test_redact_known_values():
    secret = "abc123secretvalue"
    assert redact(f"key {secret} here", [secret]) == "key *** here"
    # short values are skipped — they would mangle ordinary words
    assert redact("short", ["ab"]) == "short"
