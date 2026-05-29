from __future__ import annotations

import json
import os
import signal
import time
from dataclasses import dataclass
from datetime import datetime
from threading import Event

from gpiozero import Button, Device, LED
from gpiozero.exc import GPIOZeroError
import paho.mqtt.client as mqtt

TOUCH_PIN = 17
LED_PIN = 22
SOUND_PIN = 27

MQTT_HOST = "localhost"
MQTT_PORT = 1883
MQTT_ENABLED = True
MQTT_USERNAME = ""
MQTT_PASSWORD = ""
MQTT_CLIENT_ID = "raspi_gpio_security"

TOPIC_STATE = "gpio/security/state"
TOPIC_EVENT = "gpio/security/event"
TOPIC_RESULT = "gpio/security/result"
TOPIC_SOUND_COUNT = "gpio/security/sound/count"

AUTH_WINDOW_SEC = 5.0
REQUIRED_CLAPS = 2

TOUCH_BOUNCE_SEC = 0.4
SOUND_BOUNCE_SEC = 0.25
SOUND_ACTIVE_LOW = True
SOUND_POLL_INTERVAL_SEC = 0.01
SOUND_HOLD_OFF_SEC = 0.35
MQTT_LOG_ENABLED = False

COOLDOWN_SEC = 1.0


def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default

    return int(value)


@dataclass
class AuthState:
    waiting_for_touch: bool = True
    authenticating: bool = False
    clap_count: int = 0
    sound_count: int = 0
    auth_started_at: float | None = None


class TouchSoundAuthenticator:
    def __init__(self) -> None:
        self.state = AuthState()
        self.stop_event = Event()
        self.shutdown_complete = False
        self.last_sound_active = False
        self.last_sound_counted_at = 0.0

        if env_bool("IOT_MOCK_GPIO"):
            from gpiozero.pins.mock import MockFactory

            Device.pin_factory = MockFactory()

        try:
            self.led = LED(LED_PIN)

            self.touch = Button(
                TOUCH_PIN,
                pull_up=False,
                bounce_time=TOUCH_BOUNCE_SEC,
            )

            self.sound = Button(
                SOUND_PIN,
                pull_up=env_bool("IOT_SOUND_ACTIVE_LOW", SOUND_ACTIVE_LOW),
                bounce_time=SOUND_BOUNCE_SEC,
            )
        except (GPIOZeroError, OSError) as exc:
            raise RuntimeError(
                "GPIO 초기화에 실패"
            ) from exc

        self.client: mqtt.Client | None = None
        if env_bool("IOT_MQTT_ENABLED", MQTT_ENABLED):
            try:
                client_id = os.getenv("IOT_MQTT_CLIENT_ID", MQTT_CLIENT_ID)
                self.client = mqtt.Client(
                    mqtt.CallbackAPIVersion.VERSION2,
                    client_id=client_id,
                )
                username = os.getenv("IOT_MQTT_USERNAME", MQTT_USERNAME).strip()
                password = os.getenv("IOT_MQTT_PASSWORD", MQTT_PASSWORD)
                if username:
                    self.client.username_pw_set(username, password or None)

                mqtt_host = os.getenv("IOT_MQTT_HOST", MQTT_HOST)
                mqtt_port = env_int("IOT_MQTT_PORT", MQTT_PORT)
                self.client.connect(mqtt_host, mqtt_port, keepalive=60)
                self.client.loop_start()
            except OSError as exc:
                raise RuntimeError(
                    f"MQTT 브로커({mqtt_host}:{mqtt_port})에 연결 실패"
                ) from exc

        self.last_sound_active = self.sound.is_active

        self.touch.when_pressed = self.on_touch

    def now_iso(self) -> str:
        return datetime.now().isoformat(timespec="seconds")

    def publish(self, topic: str, payload: dict) -> None:
        message = {
            "timestamp": self.now_iso(),
            **payload,
        }
        if self.client is not None:
            self.client.publish(topic, json.dumps(message, ensure_ascii=False))
        if env_bool("IOT_MQTT_LOG_ENABLED", MQTT_LOG_ENABLED):
            print(f"[MQTT] {topic}: {message}")

    def on_touch(self) -> None:
        if not self.state.waiting_for_touch:
            print("[TOUCH] ignored: system is not waiting for touch")
            return

        print("[TOUCH] detected")
        self.publish(
            TOPIC_EVENT,
            {
                "event": "touch_detected",
                "touch_pin": TOUCH_PIN,
            },
        )

        self.start_auth_window()

    def start_auth_window(self) -> None:
        self.state.waiting_for_touch = False
        self.state.authenticating = True
        self.state.clap_count = 0
        self.state.auth_started_at = time.monotonic()

        self.led.on()

        print(f"[AUTH] started: {AUTH_WINDOW_SEC:.1f}s window")
        self.publish(
            TOPIC_STATE,
            {
                "state": "auth_window_started",
                "required_claps": REQUIRED_CLAPS,
                "auth_window_sec": AUTH_WINDOW_SEC,
                "led": "on",
            },
        )

    def on_sound(self) -> None:
        self.state.sound_count += 1

        print(f"[SOUND] signal detected: count={self.state.sound_count}")
        self.publish(
            TOPIC_SOUND_COUNT,
            {
                "event": "sound_signal",
                "sound_pin": SOUND_PIN,
                "sound_count": self.state.sound_count,
            },
        )

        if not self.state.authenticating:
            print("[SOUND] ignored: not in auth window")
            return

        elapsed = time.monotonic() - float(self.state.auth_started_at)

        if elapsed > AUTH_WINDOW_SEC:
            print("[SOUND] ignored: auth window already expired")
            return

        self.state.clap_count += 1

        print(f"[SOUND] clap detected: {self.state.clap_count}/{REQUIRED_CLAPS}")
        self.publish(
            TOPIC_EVENT,
            {
                "event": "sound_detected",
                "sound_pin": SOUND_PIN,
                "sound_count": self.state.sound_count,
                "clap_count": self.state.clap_count,
                "required_claps": REQUIRED_CLAPS,
                "elapsed_sec": round(elapsed, 3),
            },
        )

    def poll_sound(self) -> None:
        sound_active = self.sound.is_active

        if sound_active and not self.last_sound_active:
            now = time.monotonic()
            if now - self.last_sound_counted_at >= SOUND_HOLD_OFF_SEC:
                self.last_sound_counted_at = now
                self.on_sound()

        self.last_sound_active = sound_active

    def finish_auth(self, success: bool) -> None:
        result = "success" if success else "failure"

        print(f"[AUTH] {result}")
        self.publish(
            TOPIC_RESULT,
            {
                "result": result,
                "clap_count": self.state.clap_count,
                "required_claps": REQUIRED_CLAPS,
            },
        )

        self.led.off()
        self.publish(
            TOPIC_STATE,
            {
                "state": "idle",
                "led": "off",
            },
        )

        self.state.waiting_for_touch = False
        self.state.authenticating = False
        self.state.auth_started_at = None

        time.sleep(COOLDOWN_SEC)
        self.state.waiting_for_touch = True
        self.state.clap_count = 0

        print("[SYSTEM] waiting for touch")

    def run(self) -> None:
        print("[SYSTEM] Touch-Sound Authenticator started")
        print(f"[GPIO] touch=GPIO{TOUCH_PIN}, led=GPIO{LED_PIN}, sound=GPIO{SOUND_PIN}")
        print(
            "[GPIO] sound_active_low="
            f"{env_bool('IOT_SOUND_ACTIVE_LOW', SOUND_ACTIVE_LOW)}"
        )
        print(f"[GPIO] sound_initial_active={self.last_sound_active}")
        print(f"[GPIO] sound_hold_off_sec={SOUND_HOLD_OFF_SEC}")
        if self.client is None:
            print("[MQTT] disabled")
        else:
            mqtt_host = os.getenv("IOT_MQTT_HOST", MQTT_HOST)
            mqtt_port = env_int("IOT_MQTT_PORT", MQTT_PORT)
            print(f"[MQTT] broker={mqtt_host}:{mqtt_port}")
        print("[SYSTEM] waiting for touch")

        self.publish(
            TOPIC_STATE,
            {
                "state": "idle",
                "led": "off",
                "touch_pin": TOUCH_PIN,
                "sound_pin": SOUND_PIN,
                "led_pin": LED_PIN,
                "sound_count": self.state.sound_count,
                "sound_active_low": env_bool("IOT_SOUND_ACTIVE_LOW", SOUND_ACTIVE_LOW),
            },
        )

        while not self.stop_event.is_set():
            self.poll_sound()

            if self.state.authenticating:
                elapsed = time.monotonic() - float(self.state.auth_started_at)

                if elapsed > AUTH_WINDOW_SEC:
                    self.finish_auth(success=self.state.clap_count == REQUIRED_CLAPS)

            time.sleep(SOUND_POLL_INTERVAL_SEC)

    def shutdown(self) -> None:
        if self.shutdown_complete:
            return

        self.shutdown_complete = True
        print("\n[SYSTEM] shutting down")
        self.led.off()
        if self.client is not None:
            self.client.loop_stop()
            self.client.disconnect()
        self.stop_event.set()


def main() -> None:
    app = TouchSoundAuthenticator()

    def handle_signal(signum, frame) -> None:
        app.shutdown()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        app.run()
    finally:
        app.shutdown()


if __name__ == "__main__":
    main()
