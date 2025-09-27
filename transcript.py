from faster_whisper import WhisperModel
import os

# https://developer.nvidia.com/cuda-toolkit-archive
# Instalado a versão 12.9.1
# Adicionado no Path: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin

# https://developer.nvidia.com/cudnn-downloads
# Instalado a última versão
# Adicionado no Path: C:\Program Files\NVIDIA\CUDNN\v9.13\bin\12.9

# Caminhos das pastas
input_folder = "audios_entrada"
output_folder = "transcricoes_saida"

# carrega o modelo
model = WhisperModel("large-v3", device="cuda", compute_type="float16")

for audio_file in os.listdir(input_folder):
    if audio_file.endswith((".mp3", ".wav", ".m4a")):
        input_path = os.path.join(input_folder, audio_file)
        print(f"Transcrevendo {audio_file}...")

        base_name, _ = os.path.splitext(audio_file)
        output_file = os.path.join(output_folder, base_name + ".txt")

        segments, _ = model.transcribe(input_path)

        with open(output_file, "w", encoding="utf-8") as f:
            for segment in segments:
                f.write(segment.text + " ")

        print(f"✔ Transcrição salva em {output_file}")
