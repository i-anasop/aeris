"""Aeris live server: talks to the ESP32, runs the movement model, and serves the dashboard.
  python live.py                          real ESP32 over USB (the dashboard checklist connects it)
  python live.py --demo                   no hardware: simulated ESP32 + synthetic signal, for testing the software
  python live.py --model models/mlp.json  choose a trained model (default: the first one found in models/)
Open http://localhost:8000"""
import argparse, csv, glob, hashlib, hmac, json, os, queue, re, secrets, socket, threading, time
from urllib.parse import urlsplit
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import SimpleCookie
import numpy as np
from aeris.config import CLASSES, SLUGS, STARTER_CLASSES, FS, WIN, SMOOTH, MIN_CONFIDENCE, USE, BAUD
from aeris.preprocess import select, hampel, features, deep_input
from aeris.profile import Room
from aeris.lab import NeuralLab
from aeris.train import confidence_decision, vote_probabilities

HERE = os.path.dirname(os.path.abspath(__file__))
subs, FQ, INFO = [], queue.Queue(3000), {}
S = dict(usb=False, port="", wifi=False, ssid="", channel=0, rate=0, internet=False, calibrated=False, calib=0.0,
         calib_run=False, calib_frames=0, calib_error="", power=False, model="", demo=False, cloud=False,
         device_online=False, untrained=True, recording=False)
CALIBRATION_SECONDS = 20
CALIBRATION_FRAMES = CALIBRATION_SECONDS * FS
CALIBRATION_TIMEOUT_SECONDS = 45
WIFI_SCAN_TIMEOUT_SECONDS = 15
CALIBRATION_START = 0.0
NETS, NETS_DONE, WIFI_EVT, READY_EVT = [], threading.Event(), threading.Event(), threading.Event()
WIFI_OPERATION_LOCK = threading.Lock()
NETS_ERROR = ""
WIFI_ERROR = ""
CLOUD_LOCK = threading.Lock()
CLOUD_LAST_SEEN = 0.0
CLOUD_FRAME_TIMES = []
CLOUD_ONLINE_SECONDS = 12
CLOUD_MAX_BATCH_FRAMES = 100
CLOUD_MAX_BODY_BYTES = 128 * 1024
DASHBOARD_SESSION_SECONDS = 12 * 60 * 60
DASHBOARD_COOKIE_NAME = "aeris_session"


def _parse_net_line(line):
    fields = line[6:].rsplit(",", 2)
    if len(fields) != 3:
        return None
    try:
        return dict(ssid=fields[0], rssi=int(fields[1]), ch=int(fields[2]))
    except ValueError:
        return None


def _wifi_credentials_error(ssid, password):
    if not ssid:
        return "Choose a Wi-Fi network from the scan."
    try:
        ssid_bytes, password_bytes = ssid.encode("utf-8"), password.encode("utf-8")
    except UnicodeEncodeError:
        return "The Wi-Fi name or password contains invalid text."
    if any(value in ssid_bytes + password_bytes for value in (b"\0", b"\r", b"\n")):
        return "Wi-Fi names and passwords cannot contain line breaks."
    if len(ssid_bytes) > 32:
        return "The Wi-Fi name is longer than 32 bytes."
    if "," in ssid:
        return "Wi-Fi names containing commas are not supported by this ESP32 firmware."
    if password_bytes and not (
        8 <= len(password_bytes) <= 63
        or (len(password_bytes) == 64 and re.fullmatch(rb"[0-9A-Fa-f]{64}", password_bytes))
    ):
        return "Use an 8–63 byte Wi-Fi password, or a 64-digit hexadecimal key."
    return ""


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


def parse_csi_batch(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("frames"), list):
        raise ValueError("Expected a JSON object with a frames array.")
    frames = payload["frames"]
    if not 1 <= len(frames) <= CLOUD_MAX_BATCH_FRAMES:
        raise ValueError(f"Send between 1 and {CLOUD_MAX_BATCH_FRAMES} CSI frames per batch.")
    parsed = []
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"Frame {index} must be an object.")
        ms, rssi, amplitudes = frame.get("ms"), frame.get("rssi"), frame.get("amplitudes")
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
            raise ValueError(f"Frame {index} has an invalid timestamp.")
        if isinstance(rssi, bool) or not isinstance(rssi, int) or not -127 <= rssi <= 0:
            raise ValueError(f"Frame {index} has an invalid RSSI.")
        if not isinstance(amplitudes, list) or len(amplitudes) != 64:
            raise ValueError(f"Frame {index} must contain exactly 64 CSI amplitudes.")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not np.isfinite(value) or not 0 <= value <= 255 for value in amplitudes):
            raise ValueError(f"Frame {index} contains an invalid CSI amplitude.")
        parsed.append((ms, rssi, np.asarray(amplitudes, dtype=np.float32)))
    return parsed


def cloud_device_state():
    global CLOUD_FRAME_TIMES
    now = time.monotonic()
    with CLOUD_LOCK:
        online = bool(S["cloud"] and CLOUD_LAST_SEEN and now - CLOUD_LAST_SEEN < CLOUD_ONLINE_SECONDS)
        CLOUD_FRAME_TIMES = [stamp for stamp in CLOUD_FRAME_TIMES if now - stamp < 1]
        S.update(device_online=online, wifi=online, rate=len(CLOUD_FRAME_TIMES) if online else 0)
    return online


def ingest_cloud_frames(frames):
    global CLOUD_LAST_SEEN
    now = time.monotonic()
    with CLOUD_LOCK:
        CLOUD_LAST_SEEN = now
        CLOUD_FRAME_TIMES.extend([now] * len(frames))
        S.update(device_online=True, wifi=True)
    dropped = 0
    for ms, rssi, amplitudes in frames:
        REC.add(ms, rssi, amplitudes)
        try:
            FQ.put_nowait((amplitudes, None, now))
        except queue.Full:
            dropped += 1
    S["rate"] = max(0, len(CLOUD_FRAME_TIMES))
    return dict(ok=True, received=len(frames), accepted=len(frames) - dropped, dropped=dropped)


def device_ready():
    return S["wifi"] and (S["usb"] or (S["cloud"] and S.get("device_online", False)))


def dashboard_session_value(token):
    issued = str(int(time.time()))
    nonce = secrets.token_urlsafe(18)
    payload = issued + "." + nonce
    signature = hmac.new(token.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return payload + "." + signature


def dashboard_session_valid(cookie_header):
    token = os.environ.get("AERIS_DASHBOARD_TOKEN", "")
    if not token:
        return False
    try:
        cookies = SimpleCookie()
        cookies.load(cookie_header or "")
        value = cookies[DASHBOARD_COOKIE_NAME].value
        issued, nonce, signature = value.split(".", 2)
        age = time.time() - int(issued)
        if age < 0 or age >= DASHBOARD_SESSION_SECONDS or not nonce:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    payload = issued + "." + nonce
    expected = hmac.new(token.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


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
# The v2 model reads about 6 s of the 52 signal-carrying subcarriers at 33 Hz and needs no room calibration.
V2_BINS = list(range(1, 27)) + list(range(38, 64))
V2_FRAMES = 576                                   # 192 readings, every third frame of a 100 Hz stream
V2_PATH = os.path.join(HERE, "pretrained", "aeris_v2.pt")


def v2_input(frames):
    """frames: [576, 52] raw amplitudes -> [1, 192, 52], normalised like research/pipeline.py."""
    x = hampel(np.asarray(frames, np.float32)[::3]).astype(np.float32)
    x = x / (x.mean(1, keepdims=True) + 1e-6)
    x = x - x.mean(0, keepdims=True)
    return (x / (x.std(0, keepdims=True).mean() + 1e-6))[None].astype(np.float32)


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
        v2 = metadata.get("input_version") == 2
        model = s.make(s.name, len(V2_BINS) if v2 else len(USE), len(metadata["classes"]))
        model.load_state_dict(state_dict)
        model.eval()
        s.net, s.meta = model, metadata
        s.checkpoint_mtime = os.stat(s.checkpoint_path).st_mtime_ns

    def proba(s, w):                                             # w: [WIN,53], already divided by the room noise floor
        if s.name == "ensemble":
            return vote_probabilities([component.proba(w) for component in s.components])
        if s.meta.get("input_version") == 2:                               # w: [576,52] raw amplitudes
            with s.torch.no_grad():
                return s.torch.softmax(s.net(s.torch.from_numpy(v2_input(w))), 1)[0].numpy()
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
    v2, long_buf = bool(clf) and clf.meta.get("input_version") == 2, []
    while True:
        try: amps, truth, captured_at = FQ.get(timeout=.5)
        except queue.Empty:
            if S["calib_run"] and time.monotonic() - CALIBRATION_START >= CALIBRATION_TIMEOUT_SECONDS:
                S.update(calib_run=False, calib=0.0, calib_frames=0, calib_error="Room learning timed out before enough fresh CSI frames arrived.")
                cal = []; calibration_start = 0.0
            continue
        x = amps[USE]; n += 1; buf = (buf + [x])[-WIN:]
        if v2: long_buf = (long_buf + [amps[V2_BINS]])[-V2_FRAMES:]
        ready = v2 or S["calibrated"]                       # older models need the room's noise floor first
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
                         label=last[0] if clf and ready and (not v2 or probs) else None, conf=last[1] if clf and ready else 0.0, moving=bool(moving), untrained=clf is None,
                         fill=round(len(long_buf) / V2_FRAMES, 2) if v2 else 1.0,
                         probs=np.mean(probs, 0).round(3).tolist() if probs else None))
        full = len(long_buf) == V2_FRAMES if v2 else len(buf) == WIN
        if clf and ready and full and n % (FS // 2) == 0:
            p = clf.proba(np.array(long_buf) if v2 else hampel(np.array(buf)) / nf); probs = (probs + [p])[-SMOOTH:]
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
    def cors(s):
        origin = s.headers.get("Origin")
        allowed = {value.strip() for value in os.environ.get(
            "AERIS_CORS_ORIGINS", "https://getaeris.vercel.app").split(",") if value.strip()}
        if origin in allowed:
            s.send_header("Access-Control-Allow-Origin", origin)
            s.send_header("Vary", "Origin")
    def js(s, d, code=200, headers=None):
        b = json.dumps(d).encode(); s.send_response(code); s.send_header("Content-Type", "application/json")
        s.cors()
        if headers:
            for name, value in headers:
                s.send_header(name, value)
        s.end_headers(); s.wfile.write(b)
    def body(s):
        n = int(s.headers.get("Content-Length", 0))
        if not 0 <= n <= 1_000_000:          # no request the dashboard sends is near this
            s.close_connection = True; return {}
        return json.loads(s.rfile.read(n) or b"{}") if n else {}

    def do_GET(s):
        p = s.path.split("?")[0]
        if S["cloud"] and p != "/healthz" and (p.startswith("/api/") or p == "/events") \
                and not dashboard_session_valid(s.headers.get("Cookie", "")):
            return s.js(dict(ok=False, error="Dashboard sign-in required."), 401)
        if p == "/healthz":
            s.js(dict(ok=True))
        elif p == "/events":
            q = queue.Queue(50); subs.append(q)
            s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.send_header("Cache-Control", "no-cache")
            s.cors(); s.end_headers()
            try:
                while True: s.wfile.write(q.get().encode()); s.wfile.flush()
            except Exception: pass
            finally: subs.remove(q)
        elif p == "/api/state":
            if S["cloud"]: cloud_device_state()
            S["internet"] = True if S["demo"] or S["cloud"] else internet()
            s.js({**S, **REC.status(), "nf": H.room.nf})
        elif p == "/api/record/state":
            if S["cloud"]: cloud_device_state()
            s.js({**REC.status(), "usb": S["usb"], "wifi": S["wifi"], "rate": S["rate"],
                  "cloud": S["cloud"], "device_online": S["device_online"], "demo": S["demo"]})
        elif p == "/api/lab/state":
            if S["cloud"]:
                return s.js(dict(error="Training and simulation require the local CSI dataset; use the desktop host."), 503)
            if H.lab is None: return s.js(dict(error="The Neural Network Lab is not available."), 503)
            s.js(H.lab.status())
        elif p == "/api/info": s.js(INFO)
        elif p == "/dataset-manifest.json":
            path = os.path.join(HERE, "..", "dashboard", "dataset-manifest.json")
            try:
                with open(path, "rb") as manifest:
                    data = manifest.read()
                s.send_response(200); s.send_header("Content-Type", "application/json; charset=utf-8")
                s.send_header("Cache-Control", "no-cache"); s.end_headers(); s.wfile.write(data)
            except OSError:
                s.send_error(404)
        elif p in ("/favicon.svg", "/favicon.ico"):
            path = os.path.join(HERE, "..", "dashboard", "favicon.svg")
            try:
                data = open(path, "rb").read()
                s.send_response(200); s.send_header("Content-Type", "image/svg+xml"); s.send_header("Cache-Control", "no-cache"); s.end_headers(); s.wfile.write(data)
            except OSError:
                s.send_error(404)
        elif p == "/api/ports":
            if S["cloud"]:
                return s.js(dict(ok=False, error="USB port scanning is only available on the local Aeris host. Open http://localhost:8000/real."), 409)
            if S["demo"]: return s.js([dict(port="DEMO", desc="Simulated ESP32", esp=True)])
            try:
                from serial.tools import list_ports
                s.js([dict(port=x.device, desc=x.description, esp=(x.vid in (0x10C4, 0x1A86, 0x303A, 0x0403))) for x in list_ports.comports()])
            except ImportError:
                s.js(dict(ok=False, error="USB port scanning requires pyserial. Install host/requirements.txt, then restart Aeris."), 503)
        elif p == "/how-it-works":
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "how-it-works.html"), "rb").read())
        elif p in ("/simulation", "/lab"):
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "simulation.html"), "rb").read())
        elif p in ("/neural-view.html", "/aeris-neural-net.html"):
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", p[1:]), "rb").read())
        elif p == "/movement.js":
            s.send_response(200); s.send_header("Content-Type", "text/javascript; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "movement.js"), "rb").read())
        elif p == "/real":
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "real.html"), "rb").read())
        elif p == "/":
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8"); s.end_headers()
            s.wfile.write(open(os.path.join(HERE, "..", "dashboard", "landing.html"), "rb").read())
        else:
            s.send_error(404)

    def do_OPTIONS(s):
        s.send_response(204)
        s.cors()
        s.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        s.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        s.send_header("Access-Control-Max-Age", "600")
        s.end_headers()

    def do_POST(s):
        global CALIBRATION_START, NETS_ERROR
        p = s.path.split("?")[0]
        origin = s.headers.get("Origin")
        if not S["cloud"] and origin and urlsplit(origin).netloc != s.headers.get("Host"):
            return s.js(dict(ok=False, error="Requests from other websites are not allowed."), 403)
        if p in ("/api/csi", "/api/usb/ingest"):
            if not S["cloud"]:
                return s.js(dict(ok=False, error="Cloud CSI ingest is disabled."), 404)
            if p == "/api/csi":
                configured_token = os.environ.get("AERIS_INGEST_TOKEN", "")
                if not configured_token:
                    return s.js(dict(ok=False, error="Cloud CSI ingest is not configured."), 503)
                if not hmac.compare_digest(s.headers.get("Authorization", ""), "Bearer " + configured_token):
                    return s.js(dict(ok=False, error="Unauthorized."), 401)
            else:
                if not dashboard_session_valid(s.headers.get("Cookie", "")):
                    return s.js(dict(ok=False, error="Dashboard sign-in required."), 401)
                origin = s.headers.get("Origin")
                allowed_origins = {value.strip() for value in os.environ.get(
                    "AERIS_CORS_ORIGINS", "https://getaeris.vercel.app").split(",") if value.strip()}
                if origin and origin not in allowed_origins:
                    return s.js(dict(ok=False, error="USB uploads are only accepted from the Aeris dashboard."), 403)
            try:
                length = int(s.headers.get("Content-Length", "0"))
            except ValueError:
                return s.js(dict(ok=False, error="Invalid Content-Length."), 400)
            if length <= 0 or length > CLOUD_MAX_BODY_BYTES:
                return s.js(dict(ok=False, error="CSI batch is empty or too large."), 413)
            try:
                payload = json.loads(s.rfile.read(length))
                frames = parse_csi_batch(payload)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                return s.js(dict(ok=False, error=str(exc)), 400)
            return s.js(ingest_cloud_frames(frames))
        if p == "/api/auth":
            b = s.body()
            configured_token = os.environ.get("AERIS_DASHBOARD_TOKEN", "")
            supplied_token = b.get("token") if isinstance(b, dict) else None
            if not configured_token:
                return s.js(dict(ok=False, error="Dashboard sign-in is not configured."), 503)
            if not isinstance(supplied_token, str) or not hmac.compare_digest(supplied_token, configured_token):
                return s.js(dict(ok=False, error="Invalid dashboard access key."), 401)
            cookie = (f"{DASHBOARD_COOKIE_NAME}={dashboard_session_value(configured_token)}; "
                      f"Max-Age={DASHBOARD_SESSION_SECONDS}; Path=/; HttpOnly; Secure; SameSite=Lax")
            return s.js(dict(ok=True), headers=[("Set-Cookie", cookie)])
        if S["cloud"] and not dashboard_session_valid(s.headers.get("Cookie", "")):
            return s.js(dict(ok=False, error="Dashboard sign-in required."), 401)
        b = s.body()
        if p == "/api/lab/train":
            if S["cloud"]:
                return s.js(dict(ok=False, error="Training requires the local CSI dataset; use the desktop host."), 409)
            if H.lab is None: return s.js(dict(ok=False, error="The Neural Network Lab is not available."), 503)
            try:
                state = H.lab.start(b.get("epochs", 50), b.get("learning_rate", 0.001))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
            s.js(dict(ok=True, state=state))
        elif p == "/api/lab/control":
            if S["cloud"]:
                return s.js(dict(ok=False, error="Simulation training is available through the desktop host."), 409)
            if H.lab is None: return s.js(dict(ok=False, error="The Neural Network Lab is not available."), 503)
            try:
                s.js(dict(ok=True, state=H.lab.control(b.get("action"))))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
        elif p == "/api/lab/sample":
            if S["cloud"]:
                return s.js(dict(ok=False, error="Simulation samples require the local CSI dataset; use the desktop host."), 409)
            if H.lab is None: return s.js(dict(ok=False, error="The Neural Network Lab is not available."), 503)
            try:
                s.js(dict(ok=True, sample=H.lab.sample(b.get("model", "cnn1d"), b.get("label"))))
            except ValueError as e: return s.js(dict(ok=False, error=str(e)), 400)
            except RuntimeError as e: return s.js(dict(ok=False, error=str(e)), 409)
        elif p == "/api/connect":
            if S["cloud"]: return s.js(dict(ok=False, error="USB connection is unavailable in cloud mode."), 409)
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
            if S["cloud"]: return s.js(dict(ok=False, error="Wi-Fi scanning is managed by the ESP32 in cloud mode."), 409)
            if not S["usb"]: return s.js(dict(ok=False, error="Connect the ESP32 by USB before scanning."), 409)
            if not WIFI_OPERATION_LOCK.acquire(blocking=False):
                return s.js(dict(ok=False, error="Another Wi-Fi operation is already running. Wait for it to finish, then try again."), 409)
            try:
                NETS.clear(); NETS_DONE.clear(); NETS_ERROR = ""
                try: H.esp.send("SCAN")
                except Exception as e: return s.js(dict(ok=False, error=f"Could not request a scan: {e}"), 503)
                if not NETS_DONE.wait(WIFI_SCAN_TIMEOUT_SECONDS): return s.js(dict(ok=False, error="The ESP32 did not finish its Wi-Fi scan. Check that the hotspot is on and set to 2.4 GHz, then try again. If it repeats, restart the ESP32 and reflash the V5 firmware."), 504)
                if NETS_ERROR:
                    return s.js(dict(ok=False, error=f"The ESP32 Wi-Fi scan failed (code {NETS_ERROR}). Restart the ESP32, check that the hotspot is on 2.4 GHz, and search again."), 502)
                seen = {}
                for n in NETS: seen[n["ssid"]] = max(seen.get(n["ssid"], n), n, key=lambda q: q["rssi"])
                s.js(dict(ok=True, networks=sorted(seen.values(), key=lambda q: -q["rssi"])))
            finally:
                WIFI_OPERATION_LOCK.release()
        elif p == "/api/wifi":
            global WIFI_ERROR
            if S["cloud"]: return s.js(dict(ok=False, error="Configure the ESP32 Wi-Fi locally before using cloud mode."), 409)
            if not S["usb"]: return s.js(dict(ok=False, error="Connect the ESP32 by USB first."), 409)
            ssid, password = b.get("ssid"), b.get("password", "")
            if not isinstance(ssid, str) or not isinstance(password, str):
                return s.js(dict(ok=False, error="Choose a Wi-Fi network and enter a valid password."), 400)
            validation_error = _wifi_credentials_error(ssid, password)
            if validation_error: return s.js(dict(ok=False, error=validation_error), 400)
            if ssid not in {network.get("ssid") for network in NETS}:
                return s.js(dict(ok=False, error="Search for nearby Wi-Fi networks and select one before connecting."), 409)
            if not WIFI_OPERATION_LOCK.acquire(blocking=False):
                return s.js(dict(ok=False, error="A Wi-Fi search or connection is already running. Wait for it to finish, then try again."), 409)
            try:
                if not S["usb"]: return s.js(dict(ok=False, error="The ESP32 USB connection was lost. Reconnect it and try again."), 409)
                WIFI_EVT.clear(); WIFI_ERROR = ""; S.update(wifi=False, channel=0, ssid="")
                try: H.esp.send(f"WIFI,{ssid},{password}")
                except Exception as e: return s.js(dict(ok=False, error=f"Could not send Wi-Fi settings to the ESP32: {e}"), 503)
                deadline = time.monotonic() + 25
                while S["usb"] and not WIFI_EVT.is_set() and time.monotonic() < deadline:
                    WIFI_EVT.wait(min(0.2, deadline - time.monotonic()))
                if not S["usb"]:
                    return s.js(dict(ok=False, error="The ESP32 USB connection was lost while joining Wi-Fi. Reconnect it and try again."), 409)
                if not WIFI_EVT.is_set():
                    return s.js(dict(ok=False, error="The ESP32 did not confirm the connection within 25 seconds. Check the password and use a 2.4 GHz network."), 504)
                if S["wifi"]:
                    S["ssid"] = ssid
                    return s.js(dict(ok=True, ssid=ssid, channel=S["channel"]))
                return s.js(dict(ok=False, error=WIFI_ERROR or "The ESP32 could not join this network. Check the password and select a 2.4 GHz network."), 400)
            finally:
                WIFI_OPERATION_LOCK.release()
        elif p == "/api/calibrate":
            if S["cloud"]: cloud_device_state()
            if not device_ready(): return s.js(dict(ok=False, error="Connect the ESP32 to Wi-Fi before learning the room."), 409)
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
            if S["cloud"]:
                return s.js(dict(ok=False, error="Cloud recordings are temporary on the free host; record locally to keep your data."), 409)
            if S["demo"]: return s.js(dict(ok=False, error="Recording is disabled in demo mode; it would create synthetic data."), 409)
            if S["cloud"]: cloud_device_state()
            if not device_ready(): return s.js(dict(ok=False, error="Connect the ESP32 to Wi-Fi before recording."), 409)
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
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--model")
    ap.add_argument("--http", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--host", help="address to listen on; default is this computer only (all addresses in cloud mode)")
    a = ap.parse_args(); S["demo"] = a.demo
    S["cloud"] = os.environ.get("AERIS_CLOUD_MODE", "").lower() in ("1", "true", "yes")
    if S["cloud"] and not os.environ.get("AERIS_INGEST_TOKEN"):
        ap.error("AERIS_INGEST_TOKEN is required when AERIS_CLOUD_MODE is enabled.")
    if S["cloud"] and not os.environ.get("AERIS_DASHBOARD_TOKEN"):
        ap.error("AERIS_DASHBOARD_TOKEN is required when AERIS_CLOUD_MODE is enabled.")
    configured_model = a.model or os.environ.get("AERIS_MODEL_PATH")
    if configured_model and not os.path.isfile(configured_model):
        raise FileNotFoundError(f"Configured model file does not exist: {configured_model}")
    models = [p for p in sorted(glob.glob(os.path.join(HERE, "models", "*.json")))
              if os.path.basename(p) != "room_profile.json"]
    preferred_path = os.path.join(HERE, "models", "shared_cnn1d.pt")
    if not os.path.exists(preferred_path):
        preferred_path = os.path.join(HERE, "models", "shared_cnn1d.json")
    if not os.path.exists(preferred_path):
        preferred_path = os.path.join(HERE, "models", "cnn1d.json")
    fallback_cnn_path = os.path.join(HERE, "models", "ensemble_cnn1d.json")
    ensemble_path = os.path.join(HERE, "models", "ensemble.json")
    mp = configured_model or (V2_PATH if os.path.exists(V2_PATH)
                     else preferred_path if os.path.exists(preferred_path)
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
    srv = ThreadingHTTPServer((a.host or ("0.0.0.0" if S["cloud"] else "127.0.0.1"), a.http), H); srv.daemon_threads = True
    threading.Thread(target=pipeline, args=(clf, room), daemon=True).start()
    print(f"Aeris: http://localhost:{a.http}  ({'DEMO: simulated ESP32' if a.demo else 'real ESP32'}; model: {clf.name if clf else 'none yet, run train.py'})")
    srv.serve_forever()


if __name__ == "__main__":
    main()
