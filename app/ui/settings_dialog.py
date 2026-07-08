# app/ui/settings_dialog.py
from tkinter import filedialog

import customtkinter as ctk

from app.config import save_config


class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, parent, cfg: dict, on_save):
        super().__init__(parent)
        self.cfg = cfg
        self.on_save = on_save
        self.title("Settings")
        self.geometry("460x340")
        self.grab_set()  # modal

        ctk.CTkLabel(self, text="Notes root folder").pack(anchor="w", padx=12, pady=(12, 0))
        row = ctk.CTkFrame(self, fg_color="transparent")
        row.pack(fill="x", padx=12)
        self.root_entry = ctk.CTkEntry(row)
        self.root_entry.insert(0, cfg["root_dir"])
        self.root_entry.pack(side="left", fill="x", expand=True)
        ctk.CTkButton(row, text="Browse", width=70, command=self._browse).pack(
            side="right", padx=(6, 0)
        )

        ctk.CTkLabel(self, text="Whisper model").pack(anchor="w", padx=12, pady=(10, 0))
        self.whisper_menu = ctk.CTkOptionMenu(self, values=["medium", "large-v3"])
        self.whisper_menu.set(cfg["whisper_model"])
        self.whisper_menu.pack(fill="x", padx=12)

        ctk.CTkLabel(self, text="Ollama model").pack(anchor="w", padx=12, pady=(10, 0))
        self.ollama_entry = ctk.CTkEntry(self)
        self.ollama_entry.insert(0, cfg["ollama_model"])
        self.ollama_entry.pack(fill="x", padx=12)

        self.keep_audio_var = ctk.BooleanVar(value=cfg["keep_audio"])
        ctk.CTkCheckBox(
            self, text="Keep audio after transcription", variable=self.keep_audio_var
        ).pack(anchor="w", padx=12, pady=(12, 0))

        ctk.CTkLabel(self, text="Default audio source").pack(anchor="w", padx=12, pady=(10, 0))
        self.source_menu = ctk.CTkOptionMenu(self, values=["mic", "system"])
        self.source_menu.set(cfg["default_source"])
        self.source_menu.pack(fill="x", padx=12)

        ctk.CTkButton(self, text="Save", command=self._save).pack(pady=14)

    def _browse(self):
        chosen = filedialog.askdirectory(initialdir=self.root_entry.get())
        if chosen:
            self.root_entry.delete(0, "end")
            self.root_entry.insert(0, chosen)

    def _save(self):
        self.cfg["root_dir"] = self.root_entry.get().strip()
        self.cfg["whisper_model"] = self.whisper_menu.get()
        self.cfg["ollama_model"] = self.ollama_entry.get().strip()
        self.cfg["keep_audio"] = self.keep_audio_var.get()
        self.cfg["default_source"] = self.source_menu.get()
        save_config(self.cfg)
        self.on_save()
        self.destroy()
