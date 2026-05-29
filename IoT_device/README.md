# IoT Device Runtime

Raspberry Pi GPIO touch/sound authenticator that publishes MQTT telemetry.

Configure broker credentials with environment variables instead of committing
local secrets:

```bash
export IOT_MQTT_HOST=192.168.35.2
export IOT_MQTT_PORT=1883
export IOT_MQTT_USERNAME=your-username
export IOT_MQTT_PASSWORD=your-password
python main.py
```
