"""MQTT credential loading: anonymous by default, file-based password on the device."""

import pytest

from src.utils.config import mqtt_credentials


def test_anonymous_without_username():
    assert mqtt_credentials({}) is None
    assert mqtt_credentials({"MQTT_PASSWORD": "x"}) is None


def test_password_from_env():
    assert mqtt_credentials({"MQTT_USERNAME": "svc", "MQTT_PASSWORD": "pw"}) == ("svc", "pw")


def test_password_file_wins_and_is_stripped(tmp_path):
    f = tmp_path / "pw"
    f.write_text("secret\n")
    env = {"MQTT_USERNAME": "svc", "MQTT_PASSWORD": "ignored", "MQTT_PASSWORD_FILE": str(f)}
    assert mqtt_credentials(env) == ("svc", "secret")


def test_missing_password_file_is_an_error(tmp_path):
    env = {"MQTT_USERNAME": "svc", "MQTT_PASSWORD_FILE": str(tmp_path / "none")}
    with pytest.raises(OSError):
        mqtt_credentials(env)
