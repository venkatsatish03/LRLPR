import easyocr
from pathlib import Path

backend_dir = Path(r"c:\Projects\LRLPR\backend")
model_dir = backend_dir / ".easyocr" / "model"
user_net_dir = backend_dir / ".easyocr" / "user_network"
model_dir.mkdir(parents=True, exist_ok=True)
user_net_dir.mkdir(parents=True, exist_ok=True)

print("Downloading and initializing EasyOCR models into:", model_dir)
reader = easyocr.Reader(["en"], gpu=False, model_storage_directory=str(model_dir), user_network_directory=str(user_net_dir))
print("EasyOCR successfully downloaded and initialized!")
