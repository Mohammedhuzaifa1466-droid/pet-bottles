import base64
import json
import threading
from http.server import HTTPServer
from io import BytesIO
from urllib.request import Request, urlopen

from PIL import Image

from pet_bottle_detector.web import _create_handler


class _Tensor:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return _Tensor(self.value[index])

    def item(self):
        return self.value

    def tolist(self):
        return self.value


class _Boxes:
    def __init__(self):
        self.xyxy = _Tensor([[1.0, 2.0, 6.0, 7.0]])
        self.cls = _Tensor([0.0])
        self.conf = _Tensor([0.9])

    def __len__(self):
        return 1


class _Result:
    names = {0: "plastic_bottle"}
    boxes = _Boxes()


class _Model:
    def __init__(self):
        self.options = None

    def predict(self, **options):
        self.options = options
        return [_Result()]


def test_browser_page_and_prediction_endpoint() -> None:
    model = _Model()
    server = HTTPServer(
        ("127.0.0.1", 0),
        _create_handler(model, default_confidence=0.25, iou=0.45, image_size=320),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base_url) as response:
            assert response.status == 200
            page = response.read()
            assert b"PET Bottle Detector" in page
            assert b"Start camera" in page
            assert b"processCameraFrame" in page
            assert b"not verified PET" in page

        image_buffer = BytesIO()
        Image.new("RGB", (8, 8), "white").save(image_buffer, format="PNG")
        image_data = base64.b64encode(image_buffer.getvalue()).decode("ascii")
        request = Request(
            f"{base_url}/predict",
            data=json.dumps(
                {
                    "image": f"data:image/png;base64,{image_data}",
                    "confidence": 0.35,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.loads(response.read())

        assert result["width"] == 8
        assert result["height"] == 8
        assert result["detections"] == [
            {"xyxy": [1.0, 2.0, 6.0, 7.0], "label": "plastic_bottle", "confidence": 0.9}
        ]
        assert model.options["conf"] == 0.35
        assert model.options["save"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
