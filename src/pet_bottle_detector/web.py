from __future__ import annotations

import base64
import binascii
import json
import re
import tempfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError

if TYPE_CHECKING:
    from ultralytics import YOLO


_MAX_REQUEST_BYTES = 16 * 1024 * 1024
_MAX_IMAGE_BYTES = 12 * 1024 * 1024
_DATA_URL = re.compile(r"data:image/(png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})")

_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PET Bottle Detector</title>
  <style>
    :root { color-scheme: dark; font-family: Segoe UI, sans-serif; background: #101820; color: #eef4f1; }
    body { margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 24px; box-sizing: border-box; }
    main { width: min(760px, 100%); padding: 28px; border: 1px solid #33434b; border-radius: 18px; background: #17232b; box-shadow: 0 20px 60px #0005; }
    h1 { margin: 0 0 8px; font-size: 1.7rem; } p { color: #b6c5c8; line-height: 1.5; }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin: 20px 0; }
    input[type=file] { max-width: 100%; } button { border: 0; border-radius: 8px; padding: 10px 18px; background: #32b67a; color: #07160f; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .5; cursor: wait; } .threshold { display: flex; align-items: center; gap: 8px; color: #b6c5c8; }
    canvas { display: block; width: 100%; height: auto; border-radius: 10px; background: #0c1318; }
    #liveStage { position: relative; width: 100%; overflow: hidden; border-radius: 10px; background: #0c1318; }
    #liveVideo { display: block; width: 100%; height: auto; }
    #liveOverlay { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
    #status { min-height: 1.5em; margin: 14px 0 4px; } #detections { display: flex; flex-wrap: wrap; gap: 8px; }
    .badge { border: 1px solid #32b67a; border-radius: 999px; padding: 5px 10px; color: #a7f3ce; font-size: .9rem; }
    .note { margin-top: 22px; font-size: .85rem; }
  </style>
</head>
<body>
  <main>
    <h1>PET Bottle Detector</h1>
    <p>Choose an image or start the camera for live bottle detection with this local model.</p>
    <div class="controls">
      <input id="image" type="file" accept="image/png,image/jpeg,image/webp">
      <label class="threshold">Confidence <input id="confidence" type="range" min="0.05" max="0.95" step="0.05" value="0.25"><span id="value">0.25</span></label>
      <button id="run" disabled>Detect</button>
      <button id="startCamera" type="button">Start camera</button>
      <button id="stopCamera" type="button" hidden>Stop camera</button>
    </div>
    <canvas id="preview" hidden></canvas>
    <div id="liveStage" hidden><video id="liveVideo" autoplay playsinline muted></video><canvas id="liveOverlay"></canvas></div>
    <p id="status" role="status">Select an image or start the camera to begin.</p>
    <div id="detections"></div>
    <p class="note">The current checkpoint detects generic plastic bottles, not verified PET. Images and camera frames are processed locally; the camera starts only when you click Start camera.</p>
  </main>
  <script>
    const fileInput = document.querySelector("#image");
    const runButton = document.querySelector("#run");
    const startCameraButton = document.querySelector("#startCamera");
    const stopCameraButton = document.querySelector("#stopCamera");
    const confidence = document.querySelector("#confidence");
    const value = document.querySelector("#value");
    const canvas = document.querySelector("#preview");
    const liveStage = document.querySelector("#liveStage");
    const liveVideo = document.querySelector("#liveVideo");
    const liveOverlay = document.querySelector("#liveOverlay");
    const status = document.querySelector("#status");
    const detections = document.querySelector("#detections");
    let imageData = "";
    let cameraStream = null;
    let cameraRunning = false;

    confidence.addEventListener("input", () => value.textContent = Number(confidence.value).toFixed(2));
    fileInput.addEventListener("change", () => {
      imageData = "";
      detections.replaceChildren();
      const file = fileInput.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        imageData = reader.result;
        runButton.disabled = false;
        status.textContent = file.name;
        drawImage([]);
      };
      reader.onerror = () => { status.textContent = "Could not read that image."; };
      reader.readAsDataURL(file);
    });

    function paintBoxes(context, boxes) {
      const fontSize = Math.max(14, context.canvas.width / 45);
      context.lineWidth = Math.max(2, context.canvas.width / 350);
      context.font = `${fontSize}px Segoe UI`;
      for (const box of boxes) {
        const [x1, y1, x2, y2] = box.xyxy;
        const label = `${box.label} ${(box.confidence * 100).toFixed(1)}%`;
        const textY = Math.max(fontSize * 1.2, y1);
        context.strokeStyle = "#32e58f";
        context.fillStyle = "#32e58f";
        context.strokeRect(x1, y1, x2 - x1, y2 - y1);
        context.fillRect(x1, textY - fontSize * 1.2, context.measureText(label).width + 8, fontSize * 1.5);
        context.fillStyle = "#07160f";
        context.fillText(label, x1 + 4, textY - 3);
      }
    }

    function showDetections(boxes) {
      detections.replaceChildren();
      for (const box of boxes) {
        const badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = `${box.label} · ${(box.confidence * 100).toFixed(1)}%`;
        detections.append(badge);
      }
    }

    function describeDetections(boxes, prefix = "") {
      if (!boxes.length) return `${prefix}No bottles detected at this confidence threshold.`;
      return `${prefix}Found ${boxes.length} detection${boxes.length === 1 ? "" : "s"}.`;
    }

    async function predict(data, threshold = Number(confidence.value)) {
      const response = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: data, confidence: threshold })
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Detection failed.");
      return result;
    }

    function drawImage(boxes) {
      const image = new Image();
      image.onload = () => {
        liveStage.hidden = true;
        canvas.hidden = false;
        canvas.width = image.naturalWidth;
        canvas.height = image.naturalHeight;
        const context = canvas.getContext("2d");
        context.drawImage(image, 0, 0);
        paintBoxes(context, boxes);
      };
      image.src = imageData;
    }

    runButton.addEventListener("click", async () => {
      if (!imageData) return;
      runButton.disabled = true;
      startCameraButton.disabled = true;
      status.textContent = "Running detection…";
      detections.replaceChildren();
      try {
        const result = await predict(imageData);
        drawImage(result.detections);
        showDetections(result.detections);
        status.textContent = describeDetections(result.detections);
      } catch (error) {
        status.textContent = error.message;
      } finally {
        runButton.disabled = !imageData;
        startCameraButton.disabled = false;
      }
    });

    async function processCameraFrame() {
      if (!cameraRunning) return;
      const width = liveVideo.videoWidth;
      const height = liveVideo.videoHeight;
      if (!width || !height) {
        setTimeout(processCameraFrame, 100);
        return;
      }
      const scale = Math.min(1, 640 / width, 640 / height);
      const frame = document.createElement("canvas");
      frame.width = Math.round(width * scale);
      frame.height = Math.round(height * scale);
      frame.getContext("2d").drawImage(liveVideo, 0, 0, frame.width, frame.height);
      try {
        const result = await predict(frame.toDataURL("image/jpeg", 0.82));
        if (!cameraRunning) return;
        liveOverlay.width = frame.width;
        liveOverlay.height = frame.height;
        paintBoxes(liveOverlay.getContext("2d"), result.detections);
        showDetections(result.detections);
        status.textContent = describeDetections(result.detections, "Live: ");
      } catch (error) {
        if (cameraRunning) status.textContent = `Live detection error: ${error.message}`;
      }
      if (cameraRunning) setTimeout(processCameraFrame, 150);
    }

    startCameraButton.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        status.textContent = "This browser does not support camera access.";
        return;
      }
      startCameraButton.disabled = true;
      status.textContent = "Waiting for camera permission…";
      try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: "environment" } },
          audio: false
        });
        liveVideo.srcObject = cameraStream;
        await liveVideo.play();
        cameraRunning = true;
        fileInput.disabled = true;
        runButton.disabled = true;
        canvas.hidden = true;
        liveStage.hidden = false;
        startCameraButton.hidden = true;
        stopCameraButton.hidden = false;
        detections.replaceChildren();
        processCameraFrame();
      } catch (error) {
        cameraRunning = false;
        if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
        liveVideo.srcObject = null;
        startCameraButton.disabled = false;
        status.textContent = `Camera unavailable: ${error.message}`;
      }
    });

    stopCameraButton.addEventListener("click", () => {
      cameraRunning = false;
      if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
      cameraStream = null;
      liveVideo.srcObject = null;
      liveStage.hidden = true;
      startCameraButton.hidden = false;
      startCameraButton.disabled = false;
      stopCameraButton.hidden = true;
      fileInput.disabled = false;
      runButton.disabled = !imageData;
      detections.replaceChildren();
      status.textContent = "Camera stopped.";
    });
  </script>
</body>
</html>
"""


def _create_handler(
    model: YOLO,
    default_confidence: float,
    iou: float,
    image_size: int,
) -> type[BaseHTTPRequestHandler]:
    class DetectorHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                body = _PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json(200, {"status": "ready"})
            else:
                self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if self.path != "/predict":
                self._send_json(404, {"error": "Not found."})
                return
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "Send a JSON request."})
                return
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length."})
                return
            if content_length <= 0 or content_length > _MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request is empty or too large."})
                return
            try:
                payload = json.loads(self.rfile.read(content_length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send_json(400, {"error": "Invalid JSON request."})
                return
            if not isinstance(payload, dict):
                self._send_json(400, {"error": "Request must be a JSON object."})
                return

            data_url = payload.get("image")
            match = _DATA_URL.fullmatch(data_url) if isinstance(data_url, str) else None
            if match is None:
                self._send_json(400, {"error": "Upload a PNG, JPEG, or WebP image."})
                return
            try:
                image_bytes = base64.b64decode(match.group(2), validate=True)
            except binascii.Error:
                self._send_json(400, {"error": "Image data is not valid base64."})
                return
            if not image_bytes or len(image_bytes) > _MAX_IMAGE_BYTES:
                self._send_json(413, {"error": "Image is empty or exceeds the 12 MB limit."})
                return

            expected_format = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}[match.group(1)]
            try:
                with Image.open(BytesIO(image_bytes)) as image:
                    if image.format != expected_format:
                        self._send_json(400, {"error": "Image data does not match its declared format."})
                        return
                    width, height = image.size
                    image.verify()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                self._send_json(400, {"error": f"Invalid image: {exc}"})
                return

            confidence = payload.get("confidence", default_confidence)
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not 0.0 <= confidence <= 1.0
            ):
                self._send_json(400, {"error": "Confidence must be between 0 and 1."})
                return

            suffix = {"png": ".png", "jpeg": ".jpg", "webp": ".webp"}[match.group(1)]
            try:
                with tempfile.TemporaryDirectory(prefix="pet-bottle-web-") as directory:
                    image_path = Path(directory) / f"upload{suffix}"
                    image_path.write_bytes(image_bytes)
                    results = model.predict(
                        source=str(image_path),
                        conf=float(confidence),
                        iou=iou,
                        imgsz=image_size,
                        save=False,
                        verbose=False,
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                self._send_json(500, {"error": f"Inference failed: {exc}"})
                return

            detected = []
            if results and results[0].boxes is not None:
                result = results[0]
                for index in range(len(result.boxes)):
                    class_id = int(result.boxes.cls[index].item())
                    names = result.names
                    if isinstance(names, dict):
                        label = names.get(class_id, str(class_id))
                    else:
                        label = names[class_id] if class_id < len(names) else str(class_id)
                    detected.append(
                        {
                            "xyxy": [float(value) for value in result.boxes.xyxy[index].tolist()],
                            "label": str(label),
                            "confidence": float(result.boxes.conf[index].item()),
                        }
                    )
            self._send_json(
                200,
                {"width": width, "height": height, "detections": detected},
            )

        def _send_json(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return DetectorHandler


def serve(
    weights: str,
    host: str,
    port: int,
    confidence: float,
    iou: float,
    image_size: int,
) -> None:
    from ultralytics import YOLO

    model = YOLO(weights)
    server = HTTPServer((host, port), _create_handler(model, confidence, iou, image_size))
    print(f"Model loaded: {weights}")
    print(f"Open http://{host}:{port} in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBrowser detector stopped.")
    finally:
        server.server_close()
