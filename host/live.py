"""Aeris live server: talks to the ESP32, runs the movement model, and serves the dashboard.
  python live.py                          real ESP32 over USB (the dashboard checklist connects it)
  python live.py --demo                   no hardware: simulated ESP32 + synthetic signal, for testing the software
  python live.py --model models/mlp.json  choose a trained model (default: the first one found in models/)
Open http://localhost:8000"""
import argparse, csv, glob, json, os, queue, re, socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from aeris.config import CLASSES, SLUGS, STARTER_CLASSES, FS, WIN, SMOOTH, MIN_CONFIDENCE, USE, BAUD
from aeris.preprocess import select, hampel, features, deep_input
from aeris.profile import Room
from aeris.lab import NeuralLab
from aeris.train import confidence_decision, vote_probabilities

HERE = os.path.dirname(os.path.abspath(__file__))
subs, FQ, INFO = [], queue.Queue(3000), {}
S = dict(usb=False, port="", wifi=False, ssid="", channel=0, rate=0, internet=False, calibrated=False, calib=0.0,
         calib_run=False, calib_frames=0, calib_error="", power=False, model="", demo=False, untrained=True, recording=False)
CALIBRATION_SECONDS = 20
CALIBRATION_FRAMES = CALIBRATION_SECONDS * FS
CALIBRATION_TIMEOUT_SECONDS = 45
CALIBRATION_START = 0.0
NETS, NETS_DONE, WIFI_EVT, READY_EVT = [], threading.Event(), threading.Event(), threading.Event()
SCAN_LOCK = threading.Lock()
NETS_ERROR = ""
WIFI_ERROR = ""


def _parse_net_line(line):
    fields = line[6:].rsplit(",", 2)
    if len(fields) != 3:
        return None
    try:
        return dict(ssid=fields[0], rssi=int(fields[1]), ch=int(fields[2]))
    except ValueError:
        return None


def _parse_scan_error_line(line):
    if not line.startswith("# SCAN_ERROR,"):
        return None
    code = line.split(",", 1)[1].strip()
    return code or None


def publish(d):
    s = "data: " + json.dumps(d) + "\n\n"
    for q in list(subs):
        try: q.put_nowait(s)
        except queue.Full: pass


RECORD_LABELS = STARTER_CLASSES
RECORD_DIR = os.path.abspath(os.path.join(HERE, "..", "data"))


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.file = None
        self.writer = None
        self.started = 0.0
        self.deadline = 0.0
        self.duration = 0
        self.expected_rate = 0
        self.elapsed = 0.0
        self.rows = 0
        self.label = ""
        self.filename = ""
        self.error = ""
        self.timer = None
        self.correct_predictions = 0
        self.total_predictions = 0

    def start(self, label, person, room, seconds, consent):
        if consent is not True:
            raise ValueError("Confirm the participant agrees to CSI recording.")
        if label not in RECORD_LABELS:
            raise ValueError("Choose one of the five supported starter labels.")
        if not isinstance(person, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,24}", person):
            raise ValueError("Participant ID must be 1–24 letters, numbers, or hyphens.")
        if not isinstance(room, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,24}", room):
            raise ValueError("Room ID must be 1–24 letters, numbers, or hyphens.")
        if isinstance(seconds, bool) or not isinstance(seconds, int) or not 10 <= seconds <= 120:
            raise ValueError("Recording duration must be from 10 to 120 seconds.")
        with self.lock:
            if self.file is not None:
                raise RuntimeError("A recording is already active.")
            os.makedirs(RECORD_DIR, exist_ok=True)
            filename = f"{person}_{room}_{SLUGS[CLASSES.index(label)]}_{int(time.time() * 1000)}.csv"
            path = os.path.join(RECORD_DIR, filename)
            f = open(path, "x", newline="", encoding="utf-8")
            writer = csv.writer(f)
            try:
                writer.writerow(["ts", "rssi"] + [f"a{i}" for i in range(64)])
            except OSError:
                f.close()
                try: os.remove(path)
                except FileNotFoundError: pass
                raise
            self.file, self.writer = f, writer
            self.filename = filename
            self.started = time.monotonic()
            self.duration = seconds
            self.expected_rate = max(1, int(S["rate"]))
            self.deadline = self.started + seconds
            self.elapsed = 0.0
            self.rows = 0
            self.label = label
            self.error = ""
            self.correct_predictions = 0
            self.total_predictions = 0
            self.timer = threading.Timer(seconds, self.stop)
            self.timer.daemon = True
            self.timer.start()
            return self._status_locked()

    def observe_prediction(self, label):
        with self.lock:
            if self.file is None or time.monotonic() - self.started < WIN / FS:
                return
            self.total_predictions += 1
            if label == self.label:
                self.correct_predictions += 1

    def add(self, ms, rssi, amps):
        with self.lock:
            if self.writer is None:
                return
            try:
                self.writer.writerow([ms, rssi, *np.rint(amps).astype(int).tolist()])
                self.rows += 1
                self.elapsed = time.monotonic() - self.started
                if time.monotonic() >= self.deadline:
                    self._finish_locked()
            except OSError as exc:
                self.error = f"Could not write recording: {exc}"
                self._finish_locked(discard=True)

    def stop(self):
        with self.lock:
            if self.file is not None:
                self._finish_locked()
            return self._status_locked()

    def status(self):
        with self.lock:
            return self._status_locked()

    def _status_locked(self):
        elapsed = time.monotonic() - self.started if self.file is not None else self.elapsed
        return dict(recording=self.file is not None, record_label=self.label, record_rows=self.rows,
                    record_elapsed=round(elapsed, 1), record_duration=self.duration,
                    record_file=self.filename, record_error=self.error,
                    prediction_correct=self.correct_predictions,
                    prediction_total=self.total_predictions,
                    prediction_accuracy=round(self.correct_predictions / self.total_predictions, 4)
                    if self.total_predictions else None)

    def _finish_locked(self, discard=False):
        f, path = self.file, os.path.join(RECORD_DIR, self.filename)
        self.elapsed = time.monotonic() - self.started
        self.file = self.writer = None
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
        try:
            f.close()
        except OSError as exc:
            self.error = f"Could not finish recording: {exc}"
            discard = True
        if self.elapsed < 10 and not self.error:
            self.error = "Take was under 10 seconds and was discarded; record for at least 10 seconds."
            discard = True
        elif not self.error and self.rows < int(self.expected_rate * min(self.elapsed, self.duration) * 0.5):
            self.error = "Too few CSI frames arrived; check the ESP32/router link and record this take again."
            discard = True
        if discard:
            try:
                os.remove(path)
                self.filename = ""
            except FileNotFoundError:
                self.filename = ""
            except OSError as exc:
                self.error = f"{self.error} Could not remove incomplete file: {exc}"


REC = Recorder()


# ---------------------------------------------------------------- ESP32 link (real and simulated)
class Esp:
    """Real ESP32 on a serial port. Reads 'CSI,...' lines and '# ...' status lines."""
    ser = None
    lock = threading.Lock()

    def open(s, port):
        import serial
        with s.lock:
            if s.ser and s.ser.is_open and S.get("port") == port and READY_EVT.is_set():
                S["usb"] = True
                return
            previous, s.ser = s.ser, None
            S.update(usb=False, wifi=False, rate=0, port=port)
            READY_EVT.clear()
            if previous and previous.is_open:
                previous.close()
            s.ser = serial.Serial(port, BAUD, timeout=.5)
            S.update(usb=True, port=port)
            threading.Thread(target=s.loop, args=(s.ser,), daemon=True).start()

    def send(s, line):
        with s.lock:
            ser = s.ser
            if ser is None or not ser.is_open:
                S.update(usb=False, wifi=False, rate=0)
                raise RuntimeError("The ESP32 serial port is not open; reconnect it over USB.")
            payload = (line + "\n").encode()
            try:
                written = ser.write(payload)
                if written != len(payload):
                    raise OSError("The ESP32 serial write was incomplete.")
            except Exception as exc:
                write_error = exc
            else:
                return
        try:
            s.disconnect(ser)
        except Exception as close_error:
            raise RuntimeError(f"Serial write failed ({write_error}); closing the stale port also failed ({close_error}).") from write_error
        raise OSError(f"Serial write failed; the stale USB connection was closed: {write_error}") from write_error

    def disconnect(s, ser=None):
        close_error = None
        with s.lock:
            if ser is not None and s.ser is not ser:
                return
            active, s.ser = s.ser, None
            learning_error = "The ESP32 connection was lost during room learning." if S["calib_run"] else ""
            S.update(usb=False, wifi=False, rate=0, calib_run=False, calib=0.0,
                     calib_frames=0, calib_error=learning_error)
            READY_EVT.clear()
            if active and active.is_open:
                try:
                    active.close()
                except Exception as exc:
                    close_error = exc
        REC.stop()
        if close_error:
            raise close_error

    def loop(s, ser):
        global NETS_ERROR, WIFI_ERROR
        n, t0 = 0, time.time()
        while ser.is_open:
            try: line = ser.readline().decode("ascii", "ignore").strip()
            except Exception:
                s.disconnect(ser)
                return
            if line.startswith("CSI,"):
                p = line.split(",")
                try:
                    ms, rssi = int(p[1]), int(p[2])
                    a = np.array(p[3:], dtype=np.float32)
                except (IndexError, ValueError): continue
                if len(a) >= 64:
                    REC.add(ms, rssi, a[:64])
                    if not FQ.full(): FQ.put((a[:64], None, time.monotonic()))
                n += 1
                if time.time() - t0 >= 1: S["rate"], n, t0 = n, 0, time.time()
            elif line.startswith("#"):
                if line == "# Aeris: ready":
                    READY_EVT.set()
                elif "connected, channel" in line:
                    S.update(wifi=True, channel=int(line.split("channel")[1].split(",")[0])); WIFI_EVT.set()
                elif "joining" in line or "WIFI_FAIL" in line:
                    S["wifi"] = False
                    if "WIFI_FAIL" in line:
                        WIFI_ERROR = line.split("WIFI_FAIL", 1)[1].strip() or "The ESP32 could not join this network."
                        WIFI_EVT.set()
                elif line.startswith("# NET,"):
                    network = _parse_net_line(line)
                    if network: NETS.append(network)
                elif line.startswith("# SCAN_ERROR,"):
                    NETS_ERROR = _parse_scan_error_line(line) or ""
                elif "SCAN_DONE" in line: NETS_DONE.set()


class DemoEsp:
    """Simulated ESP32 so the whole software can be tested without hardware."""
    def open(s, port):
        S.update(usb=True, port="DEMO"); threading.Thread(target=s.gen, daemon=True).start()

    def send(s, line):
        if line == "SCAN":
            NETS[:] = [dict(ssid="Home-WiFi", rssi=-48, ch=6), dict(ssid="Office-Net", rssi=-67, ch=11)]; NETS_DONE.set()
        elif line.startswith("WIFI,"):
            def ok(): time.sleep(1.2); S.update(wifi=True, channel=6, ssid=line.split(",")[1]); WIFI_EVT.set()
            threading.Thread(target=ok, daemon=True).start()

    def gen(s):
        from aeris.synth import Gen
        g = Gen(seed=7, room=5); rng = np.random.default_rng(1); k = 0; until = 0; n = 0; nxt = time.time(); cnt, t0 = 0, time.time()
        while True:
            if n >= until:
                k = 0 if k else int(rng.integers(1, len(CLASSES))); until = n + int((rng.uniform(6, 10) if k else rng.uniform(3, 5)) * FS)
            n += 1; nxt += 1 / FS; time.sleep(max(0, nxt - time.time()))
            if S["wifi"] and not FQ.full(): FQ.put((g.frame(k), CLASSES[k], time.monotonic()))
            cnt += 1
            if time.time() - t0 >= 1: S["rate"] = cnt if S["wifi"] else 0; cnt, t0 = 0, time.time()


# ---------------------------------------------------------------- model
class Classifier:
    def __init__(s, meta_path):
        s.checkpoint_path = None
        s.checkpoint_mtime = None
        if meta_path.endswith(".pt"):
            import torch
            s.torch = torch
            s.checkpoint_path = meta_path
            checkpoint = torch.load(meta_path, map_location="cpu")
            s.meta = (checkpoint["metadata"] if "metadata" in checkpoint
                      else json.load(open(meta_path[:-3] + ".json")))
        else:
            s.meta = json.load(open(meta_path))
        base = meta_path[:-5] if meta_path.endswith(".json") else meta_path[:-3]
        s.name = s.meta["model"]
        if s.name == "ensemble":
            model_dir = os.path.dirname(meta_path)
            s.components = [Classifier(os.path.join(model_dir, path)) for path in s.meta["components"]]
            if not s.components or any(c.meta["classes"] != s.meta["classes"] for c in s.components):
                raise ValueError("Ensemble components must use the same non-empty class order.")
        elif s.name == "mlp":
            s.z = np.load(base + ".npz"); s.n = sum(1 for k in s.z.files if k.startswith("W"))
        else:
            import torch; from aeris.models import make
            s.torch = torch; s.make = make
            if s.checkpoint_path is None:
                s.checkpoint_path = base + ".pt"
            s._reload_model()

    def _reload_model(s):
        checkpoint = s.torch.load(s.checkpoint_path, map_location="cpu")
        if "state_dict" in checkpoint and "metadata" in checkpoint:
            metadata = checkpoint["metadata"]
            state_dict = checkpoint["state_dict"]
        else:
            metadata = s.meta
            state_dict = checkpoint
        model = s.make(s.name, len(USE), len(metadata["classes"]))
        model.load_state_dict(state_dict)
        model.eval()
        s.net, s.meta = model, metadata
        s.checkpoint_mtime = os.stat(s.checkpoint_path).st_mtime_ns

    def proba(s, w):                                             # w: [WIN,53], already divided by the room noise floor
        if s.name == "ensemble":
            return vote_probabilities([component.proba(w) for component in s.components])
        w = w[None]
        if s.name == "mlp":
            h = (features(w) - s.z["mu"]) / s.z["sd"]
            for i in range(s.n):
                h = h @ s.z[f"W{i}"] + s.z[f"b{i}"]
                if i < s.n - 1: h = np.maximum(h, 0)
            e = np.exp(h - h.max()); return (e / e.sum())[0]
        if os.stat(s.checkpoint_path).st_mtime_ns != s.checkpoint_mtime:
            s._reload_model()
        with s.torch.no_grad():
            return s.torch.softmax(s.net(s.torch.tensor(deep_input(w, s.meta["gstd"]))), 1)[0].numpy()


def pipeline(clf, room):
    buf, base, probs, last, n, cal, calibration_start = [], None, [], ("Quiet", 0.0), 0, [], 0.0
    labels = clf.meta["classes"] if clf else CLASSES
    while True:
        try: amps, truth, captured_at = FQ.get(timeout=.5)
        except queue.Empty:
            if S["calib_run"] and time.monotonic() - CALIBRATION_START >= CALIBRATION_TIMEOUT_SECONDS:
                S.update(calib_run=False, calib=0.0, calib_frames=0, calib_error="Room learning timed out before enough fresh CSI frames arrived.")
                cal = []; calibration_start = 0.0
            continue
        x = amps[USE]; n += 1; buf = (buf + [x])[-WIN:]
        if S["calib_run"]:
            if calibration_start != CALIBRATION_START:
                cal = []; calibration_start = CALIBRATION_START
            if captured_at < CALIBRATION_START: continue
            cal.append(x); S["calib_frames"] = len(cal); S["calib"] = min(1.0, len(cal) / CALIBRATION_FRAMES)
            if len(cal) >= CALIBRATION_FRAMES:
                room.calibrate(hampel(np.array(cal)))
                S.update(calibrated=True, calib_run=False, calib=1.0, calib_frames=CALIBRATION_FRAMES); cal = []; calibration_start = 0.0
            continue
        cal = []; calibration_start = 0.0
        base = x.copy() if base is None else base * .998 + x * .002
        if not S["power"]: continue
        nf = room.nf
        if n % 7 == 0:                                                       # ~14 updates per second for the dot animation
            dev = x - base; row = np.interp(np.linspace(0, len(dev) - 1, 48), np.arange(len(dev)), np.abs(dev) / (6 * nf))
            moving = last[0] != "Quiet" if clf else float(np.std(np.mean(buf[-FS:], 1))) > .5 * nf if len(buf) > FS else False
            publish(dict(row=np.clip(row, 0, 1.15).round(3).tolist(), sig=float(np.clip(dev.mean() / (6 * nf), -1.2, 1.2)),
                         label=last[0] if clf else None, conf=last[1] if clf else 0.0, moving=bool(moving), untrained=clf is None))
        if clf and len(buf) == WIN and n % (FS // 2) == 0:
            p = clf.proba(hampel(np.array(buf)) / nf); probs = (probs + [p])[-SMOOTH:]
            m = np.mean(probs, 0)
            raw_k, display_k, confidence, _accepted = confidence_decision(m, labels, MIN_CONFIDENCE)
            last = (labels[display_k], confidence)
            REC.observe_prediction(labels[raw_k])


# ---------------------------------------------------------------- HTTP
def internet():
    try: socket.create_connection(("1.1.1.1", 53), 1.5).close(); return True
    except OSError: return False


class H(BaseHTTPRequestHandler):
    esp, room, clf, lab = None, None, None, None
    def log_message(s, *a): pass
    def js(s, d, code=200):
        b = json.dumps(d).encode(); s.send_response(code); s.send_header("Content-Type", "application/json"); s.end_headers(); s.wfile.write(b)
    def body(s):
        n = int(s.headers.get("Content-Length", 0)); return json.loads(s.rfile.read(n) or b"{}") if n else {}

    def do_GET(s):
        p = s.path.split("?")[0]
        if p == "/events":
            q = queue.Queue(50); subs.append(q)
            s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache"); s.end_headers()
            try:
                while True: s.wfile.write(q.get().encode()); s.wfile.flush()
            except Exception: pass
            finally: subs.remove(q)
        elif p == "/api/state":
            S["internet"] = True if S["demo"] else internet(); s.js({**S, **REC.status(), "nf": H.room.nf})
        elif p == "/api/record/state":
            s.js({**REC.status(), "usb": S["usb"], "wifi": S["wifi"], "rate": S["rate"], "demo": S["demo"]})
        elif p == "/api/lab/state":
            if H.lab is None: return s.js(dict(error="The Neural Network Lab is not available."), 503)
            s.js(H.lab.status())
        elif p == "/api/info": s.js(INFO)
        elif p in ("/favicon.svg", "/favicon.ico"):
            path = os.path.join(HERE, "..", "dashboard", "favicon.svg")
            try:
                data = open(path, "rb").read()
                s.send_response(200); s.send_header("Content-Type", "image/svg+xml"); s.send_header("Cache-Control", "no-cache"); s.end_headers(); s.wfile.write(data)
            except OSError:
                s.send_error(404)
        elif p == "/api/ports":
            if S["demo"]: return s.js([dict(port="DEMO", desc="Simulated ESP32", esp=True)])
            try:
                from serial.tools import list_ports
                s.js([dict(port=x.device, desc=x.description, esp=(x.vid in (0x10C4, 0x1A86, 0x303A, 0x0403))) for x in list_ports.comports()])
            except ImportError: s.js([])
        elif p == "/how-it-works":
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "how-it-works.html"), "rb").read())
        elif p in ("/simulation", "/lab"):
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "simulation.html"), "rb").read())
        elif p == "/real":
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "index.html"), "rb").read())
        elif p == "/":
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "landing.html"), "rb").read())
        else:
            s.send_error(404)

    def do_POST(s):
        global CALIBRATION_START, NETS_ERROR
        p, b = s.path, s.body()
        if p == "/api/lab/train":
            if H.lab is None: return s.js(dict(ok=False, error="The Neural Network Lab is not available."), 503)
            try:
                state = H.lab.start(b.get("epochs", 50), b.get("learning_rate", 0.001))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
            s.js(dict(ok=True, state=state))
        elif p == "/api/lab/control":
            if H.lab is None: return s.js(dict(ok=False, error="The Neural Network Lab is not available."), 503)
            try:
                s.js(dict(ok=True, state=H.lab.control(b.get("action"))))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
        elif p == "/api/lab/sample":
            if H.lab is None: return s.js(dict(ok=False, error="The Neural Network Lab is not available."), 503)
            try:
                s.js(dict(ok=True, sample=H.lab.sample(b.get("model", "cnn1d"), b.get("label"))))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
        elif p == "/api/connect":
            try:
                port = b.get("port", "")
                if not port: return s.js(dict(ok=False, error="Choose the ESP32 USB port."), 400)
                H.esp.open(port)
            except Exception as e: return s.js(dict(ok=False, error=str(e)))
            if not READY_EVT.wait(5):
                try: H.esp.disconnect()
                except Exception as e: return s.js(dict(ok=False, error=f"The ESP32 did not send its ready message, and the USB handle could not be closed: {e}"), 503)
                return s.js(dict(ok=False, error="The serial port opened, but the ESP32 did not send its ready message. Check that Aeris V5 firmware is flashed and the board has restarted."), 504)
            s.js(dict(ok=S["usb"], port=S["port"]))
        elif p == "/api/scan":
            if not S["usb"]: return s.js(dict(ok=False, error="Connect the ESP32 by USB before scanning."), 409)
            if not SCAN_LOCK.acquire(blocking=False):
                return s.js(dict(ok=False, error="A Wi-Fi search is already running. Wait for it to finish, then try again."), 409)
            try:
                NETS.clear(); NETS_DONE.clear(); NETS_ERROR = ""
                try: H.esp.send("SCAN")
                except Exception as e: return s.js(dict(ok=False, error=f"Could not request a scan: {e}"), 503)
                if not NETS_DONE.wait(32): return s.js(dict(ok=False, error="The ESP32 did not finish its Wi-Fi scan. Check that the hotspot is on and set to 2.4 GHz, then try again. If it repeats, restart the ESP32 and reflash the V5 firmware."), 504)
                if NETS_ERROR:
                    return s.js(dict(ok=False, error=f"The ESP32 Wi-Fi scan failed (code {NETS_ERROR}). Restart the ESP32, check that the hotspot is on 2.4 GHz, and search again."), 502)
                seen = {}
                for n in NETS: seen[n["ssid"]] = max(seen.get(n["ssid"], n), n, key=lambda q: q["rssi"])
                s.js(dict(ok=True, networks=sorted(seen.values(), key=lambda q: -q["rssi"])))
            finally:
                SCAN_LOCK.release()
        elif p == "/api/wifi":
            global WIFI_ERROR
            if not S["usb"]: return s.js(dict(ok=False, error="Connect the ESP32 by USB first."), 409)
            ssid, password = str(b.get("ssid", "")), str(b.get("password", ""))
            if not ssid.strip(): return s.js(dict(ok=False, error="Choose a Wi-Fi network from the scan."), 400)
            if len(ssid) > 32 or len(password) > 63: return s.js(dict(ok=False, error="The network name or password is too long."), 400)
            WIFI_EVT.clear(); WIFI_ERROR = ""; S["wifi"] = False
            try: H.esp.send(f"WIFI,{ssid},{password}")
            except Exception as e: return s.js(dict(ok=False, error=f"Could not send Wi-Fi settings to the ESP32: {e}"), 503)
            if not WIFI_EVT.wait(25): return s.js(dict(ok=False, error="The ESP32 did not confirm the connection within 25 seconds. Check the password and use a 2.4 GHz network."), 504)
            if S["wifi"]: S["ssid"] = b.get("ssid", "")
            if S["wifi"]: s.js(dict(ok=True, channel=S["channel"]))
            else: s.js(dict(ok=False, error=WIFI_ERROR or "The ESP32 could not join this network. Check the password and select a 2.4 GHz network."), 400)
        elif p == "/api/calibrate":
            if not S["usb"] or not S["wifi"]: return s.js(dict(ok=False, error="Connect the ESP32 to USB and Wi-Fi before learning the room."), 409)
            if S["rate"] < 1: return s.js(dict(ok=False, error="No fresh CSI frames are arriving. Check the router link and try again."), 409)
            if S["calib_run"]: return s.js(dict(ok=False, error="Room learning is already in progress."), 409)
            CALIBRATION_START = time.monotonic()
            S.update(calib_run=True, calib=0.0, calib_frames=0, calib_error="")
            while True:
                try: FQ.get_nowait()
                except queue.Empty: break
            s.js(dict(ok=True, target_frames=CALIBRATION_FRAMES, seconds=CALIBRATION_SECONDS))
        elif p == "/api/power": S["power"] = bool(b.get("on")); s.js(dict(ok=True, power=S["power"]))
        elif p == "/api/record/start":
            if S["demo"]: return s.js(dict(ok=False, error="Recording is disabled in demo mode; it would create synthetic data."), 409)
            if not S["usb"] or not S["wifi"]: return s.js(dict(ok=False, error="Connect the ESP32 to USB and your 2.4 GHz router before recording."), 409)
            if S["rate"] < 1: return s.js(dict(ok=False, error="No CSI frames are arriving yet. Check the Wi-Fi link and try again."), 409)
            try:
                state = REC.start(b.get("label"), b.get("person", "P01"), b.get("room", "roomA"),
                                  b.get("seconds", 30), b.get("consent"))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
            except OSError as e: return s.js(dict(ok=False, error=f"Could not create the data file: {e}"), 500)
            s.js(dict(ok=True, **state))
        elif p == "/api/record/stop":
            state = REC.stop()
            if state["recording"]: return s.js(dict(ok=False, error="Recording is still active."), 409)
            if state["record_error"]: return s.js(dict(ok=False, error=state["record_error"], **state), 400)
            s.js(dict(ok=True, **state))
        else: s.js(dict(ok=False), 404)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--model"); ap.add_argument("--http", type=int, default=8000)
    a = ap.parse_args(); S["demo"] = a.demo
    models = [p for p in sorted(glob.glob(os.path.join(HERE, "models", "*.json")))
              if os.path.basename(p) != "room_profile.json"]
    preferred_path = os.path.join(HERE, "models", "shared_cnn1d.pt")
    if not os.path.exists(preferred_path):
        preferred_path = os.path.join(HERE, "models", "shared_cnn1d.json")
    if not os.path.exists(preferred_path):
        preferred_path = os.path.join(HERE, "models", "cnn1d.json")
    fallback_cnn_path = os.path.join(HERE, "models", "ensemble_cnn1d.json")
    ensemble_path = os.path.join(HERE, "models", "ensemble.json")
    mp = a.model or (preferred_path if os.path.exists(preferred_path)
                     else fallback_cnn_path if os.path.exists(fallback_cnn_path)
                     else ensemble_path if os.path.exists(ensemble_path)
                     else models[0] if models else None)
    clf = Classifier(mp) if mp and os.path.exists(mp) else None
    if clf:
        INFO.update(clf.meta, temporal_smoothing_windows=SMOOTH,
                    minimum_confidence=MIN_CONFIDENCE,
                    confidence_gate_enabled=MIN_CONFIDENCE > 0)
        S.update(model=clf.name, untrained=False)
    room = Room(os.path.join(HERE, "models", "room_profile.json")); S["calibrated"] = room.calibrated
    H.esp, H.room = (DemoEsp() if a.demo else Esp()), room
    H.lab = NeuralLab(os.path.abspath(os.path.join(HERE, "..", "data")))
    srv = ThreadingHTTPServer(("0.0.0.0", a.http), H); srv.daemon_threads = True
    threading.Thread(target=pipeline, args=(clf, room), daemon=True).start()
    print(f"Aeris: http://localhost:{a.http}  ({'DEMO: simulated ESP32' if a.demo else 'real ESP32'}; model: {clf.name if clf else 'none yet, run train.py'})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
