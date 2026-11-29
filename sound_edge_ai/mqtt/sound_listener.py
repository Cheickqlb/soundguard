"""Minimal subscriber to check the audio node end to end and to measure
sound-to-server delay. Cheick's server can reuse the parsing part.

    pip install paho-mqtt
    python sound_listener.py                    # broker.emqx.io, same as the server
    python sound_listener.py --host 192.168.1.20 --csv delays.csv
"""
import argparse, csv, json, time
import paho.mqtt.client as mqtt

EVENT_TOPIC = "soundguard/cheick-alberic/events"
NODE_TOPICS = ("soundguard/cheick-alberic/+/status", "soundguard/cheick-alberic/+/heartbeat")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="broker.emqx.io")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--csv", help="append one row per event (for the delay measurement)")
    a = ap.parse_args()

    writer = None
    if a.csv:
        f = open(a.csv, "a", newline="")
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["recv_ms", "node_id", "seq", "event", "confidence", "ts_ms", "delay_ms", "sim_truth"])

    def on_connect(c, *_):
        for t in (EVENT_TOPIC,) + NODE_TOPICS:
            c.subscribe(t)
        print("subscribed to", EVENT_TOPIC, "and node status/heartbeat")

    def on_message(c, u, msg):
        recv = int(time.time() * 1000)
        try:
            p = json.loads(msg.payload)
        except ValueError:
            print("bad JSON on", msg.topic); return
        if msg.topic == EVENT_TOPIC:
            delay = recv - p["ts_ms"] if p.get("ts_ms") else None
            print(f"[EVENT] {p.get('node_id', '?')} #{p.get('seq')} {p.get('class', p.get('event', '?')).upper()} "
                  f"conf={p['confidence']:.2f} delay={delay} ms truth={p.get('sim_truth')}")
            if writer:
                writer.writerow([recv, p.get("node_id"), p.get("seq"), p.get("class", p.get("event")), p["confidence"],
                                 p.get("ts_ms"), delay, p.get("sim_truth", "")])
                f.flush()
        else:
            print(f"[{msg.topic.rsplit('/', 1)[-1]}] {p}")

    try:
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho-mqtt >= 2.0
    except AttributeError:
        c = mqtt.Client()                                   # paho-mqtt 1.x
    c.on_connect = on_connect
    c.on_message = on_message
    c.connect(a.host, a.port, 60)
    c.loop_forever()

if __name__ == "__main__":
    main()
