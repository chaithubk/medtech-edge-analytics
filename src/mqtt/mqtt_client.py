"""MQTT client for vital subscription and prediction publishing."""

from typing import Callable, Dict, Optional

import paho.mqtt.client as mqtt

from src.utils.config import mqtt_credentials
from src.utils.logger import get_logger

logger = get_logger(__name__)

_RECONNECT_DELAY_MAX_S = 60


class MQTTClient:
    """MQTT client for vital subscription and prediction publishing."""

    def __init__(self, broker_host: str, broker_port: int, client_id: str = "") -> None:
        """Initialize MQTT client with connection parameters.

        Args:
            broker_host: Hostname or IP of the MQTT broker.
            broker_port: TCP port of the MQTT broker.
            client_id: Optional MQTT client identifier.
        """
        self._host = broker_host
        self._port = broker_port
        self._client_id = client_id
        self._connected = False
        self._subscriptions: Dict[str, Callable] = {}
        self._connected_callback: Optional[Callable[[], None]] = None

        self._client = mqtt.Client(client_id=client_id)
        creds = mqtt_credentials()
        if creds:
            self._client.username_pw_set(*creds)
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message

        self._client.reconnect_delay_set(min_delay=1, max_delay=_RECONNECT_DELAY_MAX_S)

    def set_last_will(self, topic: str, payload: str) -> None:
        """Register the retained message the broker publishes if this client vanishes.

        Must be called before :meth:`connect`.
        """
        self._client.will_set(topic, payload, qos=1, retain=True)

    def on_connected(self, callback: Callable[[], None]) -> None:
        """Call ``callback`` after every successful (re)connection to the broker."""
        self._connected_callback = callback

    def connect(self) -> bool:
        """Start connecting to the MQTT broker in the background.

        Returns immediately. The network thread keeps retrying, including when
        the broker is not reachable yet, so start order does not matter.

        Returns:
            True if the network thread was started, False otherwise.
        """
        try:
            self._client.connect_async(self._host, self._port, keepalive=60)
            self._client.loop_start()
            logger.info("Connecting to MQTT broker %s:%d", self._host, self._port)
            return True
        except Exception as exc:
            logger.error("MQTT connect failed: %s", exc)
            return False

    def disconnect(self) -> bool:
        """Gracefully disconnect from the MQTT broker.

        Returns:
            True if disconnected successfully, False otherwise.
        """
        try:
            # Disconnect first: loop_stop() alone joins a thread that waits for
            # unacknowledged messages, which never ends if the broker is frozen.
            self._client.disconnect()
            self._client.loop_stop()
            self._connected = False
            logger.info("Disconnected from MQTT broker")
            return True
        except Exception as exc:
            logger.warning("MQTT disconnect warning: %s", exc)
            return False

    def subscribe(self, topic: str, callback: Callable) -> bool:
        """Subscribe to an MQTT topic with a message callback.

        Args:
            topic: MQTT topic string (supports wildcards).
            callback: Function called with the decoded message payload string.

        Returns:
            True if subscription was registered, False otherwise.
        """
        try:
            self._subscriptions[topic] = callback
            if self._connected:
                result, _ = self._client.subscribe(topic, qos=1)
                if result == mqtt.MQTT_ERR_SUCCESS:
                    logger.info("Subscribed to topic: %s", topic)
                    return True
                logger.warning("Subscription failed for topic: %s (rc=%d)", topic, result)
                return False
            logger.debug("Stored subscription for topic: %s (not yet connected)", topic)
            return True
        except Exception as exc:
            logger.error("Subscribe error: %s", exc)
            return False

    def publish(
        self, topic: str, payload: str, retain: bool = False, wait_s: Optional[float] = None
    ) -> bool:
        """Publish a JSON payload to an MQTT topic.

        Nothing is queued while disconnected: paho would replay the backlog on
        reconnect, and an old score or status must not arrive as a current one.

        Args:
            topic: MQTT topic string.
            payload: JSON-encoded string to publish.
            retain: Ask the broker to retain the message for late subscribers.
            wait_s: Wait up to this long for the broker to acknowledge the message.

        Returns:
            True if publish succeeded, False otherwise.
        """
        if not self._connected:
            logger.warning("Not connected; dropped publish to %s", topic)
            return False
        try:
            result = self._client.publish(topic, payload, qos=1, retain=retain)
            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                if wait_s is not None:
                    result.wait_for_publish(wait_s)
                logger.debug("Published to %s", topic)
                return True
            logger.warning("Publish failed to %s (rc=%d)", topic, result.rc)
            return False
        except Exception as exc:
            logger.warning("Publish error: %s", exc)
            return False

    def is_connected(self) -> bool:
        """Return True if currently connected to the broker."""
        return self._connected

    def process(self, timeout_ms: int = 100) -> None:
        """Process pending MQTT network events (non-blocking).

        Args:
            timeout_ms: Maximum time to wait for network activity in milliseconds.
        """
        try:
            self._client.loop(timeout=timeout_ms / 1000.0)
        except Exception as exc:
            logger.warning("MQTT loop error: %s", exc)

    def _on_connect(self, client: mqtt.Client, userdata: object, flags: dict, rc: int) -> None:
        """Handle successful connection to broker."""
        if rc == 0:
            self._connected = True
            logger.info("MQTT on_connect: connected (rc=0)")
            for topic in self._subscriptions:
                client.subscribe(topic, qos=1)
                logger.debug("Re-subscribed to %s", topic)
            if self._connected_callback is not None:
                self._connected_callback()
        else:
            logger.error("MQTT on_connect: failed with rc=%d", rc)

    def _on_disconnect(self, client: mqtt.Client, userdata: object, rc: int) -> None:
        """Handle disconnection; auto-reconnect is handled by paho."""
        self._connected = False
        if rc != 0:
            logger.warning("Unexpected MQTT disconnect (rc=%d), auto-reconnect enabled", rc)
        else:
            logger.info("MQTT disconnected cleanly")

    def _on_message(self, client: mqtt.Client, userdata: object, msg: mqtt.MQTTMessage) -> None:
        """Dispatch incoming message to all callbacks whose subscription matches the topic.

        Supports MQTT wildcard patterns ('+' and '#') via paho's topic_matches_sub().
        """
        try:
            payload_str = msg.payload.decode("utf-8")
            matched = False
            seen_callbacks: set = set()
            for subscription_topic, callback in self._subscriptions.items():
                if mqtt.topic_matches_sub(subscription_topic, msg.topic):
                    callback_id = id(callback)
                    if callback_id not in seen_callbacks:
                        seen_callbacks.add(callback_id)
                        matched = True
                        callback(payload_str)
            if not matched:
                logger.debug("No callback for topic: %s", msg.topic)
        except Exception as exc:
            logger.error("Error in message callback for %s: %s", msg.topic, exc)
