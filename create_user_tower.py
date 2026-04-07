import torch
import torch.nn as nn
import torch.onnx
import os

print("🚀 Создаём User Tower (Two-Tower) для Rust-бэкенда...")

class UserTower(nn.Module):
    def __init__(self, input_dim: int = 64, hidden_dim: int = 128, emb_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, emb_dim),
            # Можно добавить nn.Tanh() если хотите точно как в старой модели
        )

    def forward(self, x):
        # x.shape = (batch_size, input_dim)
        return self.net(x)  # выход: (batch_size, emb_dim)


# Создаём модель
model = UserTower(input_dim=64, emb_dim=64)
model.eval()  # режим инференса

# Dummy input для экспорта (должен совпадать с prepare_user_features)
dummy_input = torch.randn(1, 64, dtype=torch.float32)

# Путь к файлу
onnx_path = "models/user_tower.onnx"
os.makedirs("models", exist_ok=True)

# Экспорт в ONNX
torch.onnx.export(
    model,                                      # модель
    dummy_input,                                # пример входа
    onnx_path,                                  # куда сохраняем
    export_params=True,                         # сохраняем веса
    opset_version=17,                           # современный opset
    do_constant_folding=True,                   # оптимизация
    input_names=["input"],                      # ← имя, которое ожидает Rust
    output_names=["embedding"],                 # ← имя, которое ожидает Rust
    dynamic_axes={
        "input": {0: "batch_size"},             # поддержка batch > 1
        "embedding": {0: "batch_size"}
    }
)

print(f"✅ User Tower успешно создан: {onnx_path}")
print(f"   • Input shape  : (batch, 64)")
print(f"   • Output shape : (batch, 64)")
print(f"   • Имена тензоров совпадают с Rust-кодом")

# Проверка (опционально)
import onnxruntime as ort
session = ort.InferenceSession(onnx_path)
print("✅ ONNX-файл валиден и готов к использованию в Rust!")