# app/ui/app_window.py
import threading
from datetime import datetime
from pathlib import Path

import customtkinter as ctk

from app.queue_worker import Session
from app.storage import (
    list_topics,
    list_recent_sessions,
    session_paths,
    atomic_write,
    find_orphaned_recordings,
)
from app.ui.settings_dialog import SettingsDialog

NEW_TOPIC = "New topic..."
INVALID_TOPIC_CHARS = '\\/:*?"<>|'


class AppWindow(ctk.CTk):
    def __init__(self, cfg, worker, recorder, backend):
        super().__init__()
        self.cfg = cfg
        self.worker = worker
        self.recorder = recorder
        self.backend = backend
        self.current_session: Session | None = None
        self.session_rows: dict[int, ctk.CTkFrame] = {}
        self.sessions: list[Session] = []

        self.title("Audio Notes")
        self.geometry("1200x720")
        ctk.set_appearance_mode("dark")
        self.grid_columnconfigure(2, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_controls()
        self._build_sessions_panel()
        self._build_detail_pane()
        self._load_recent_from_disk()
        self._check_backend_async()

    # ----- left column -----
    def _build_controls(self):
        left = ctk.CTkFrame(self, width=260)
        left.grid(row=0, column=0, sticky="nsw", padx=8, pady=8)

        ctk.CTkLabel(left, text="Topic").pack(anchor="w", padx=10, pady=(10, 0))
        topics = list_topics(Path(self.cfg["root_dir"])) + [NEW_TOPIC]
        self.topic_menu = ctk.CTkOptionMenu(
            left, values=topics or [NEW_TOPIC], command=self._on_topic_choice
        )
        self.topic_menu.pack(fill="x", padx=10, pady=4)
        self.new_topic_entry = ctk.CTkEntry(left, placeholder_text="Type new topic name")
        if not topics or topics == [NEW_TOPIC]:
            self.topic_menu.set(NEW_TOPIC)
            self.new_topic_entry.pack(fill="x", padx=10, pady=4)

        ctk.CTkLabel(left, text="Audio source").pack(anchor="w", padx=10, pady=(12, 0))
        self.source_seg = ctk.CTkSegmentedButton(
            left, values=["Microphone", "System audio"]
        )
        self.source_seg.set(
            "Microphone" if self.cfg["default_source"] == "mic" else "System audio"
        )
        self.source_seg.pack(fill="x", padx=10, pady=4)

        self.record_btn = ctk.CTkButton(
            left, text="● Record", height=44, command=self._on_record_stop
        )
        self.record_btn.pack(fill="x", padx=10, pady=(16, 4))

        self.status_label = ctk.CTkLabel(left, text="Ready", wraplength=230)
        self.status_label.pack(anchor="w", padx=10, pady=8)

        self.settings_btn = ctk.CTkButton(
            left, text="Settings", fg_color="gray30", command=self.open_settings
        )
        self.settings_btn.pack(side="bottom", fill="x", padx=10, pady=10)

    def _on_topic_choice(self, choice):
        if choice == NEW_TOPIC:
            self.new_topic_entry.pack(fill="x", padx=10, pady=4)
        else:
            self.new_topic_entry.pack_forget()

    def _selected_topic(self) -> str | None:
        choice = self.topic_menu.get()
        if choice == NEW_TOPIC:
            name = self.new_topic_entry.get().strip()
            if not name:
                return None
        else:
            name = choice
        if any(c in name for c in INVALID_TOPIC_CHARS):
            self._set_status(
                'Topic name can\'t contain \\ / : * ? " < > |'
            )
            return None
        return name

    # ----- record / stop -----
    def _on_record_stop(self):
        if self.recorder.is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self):
        topic = self._selected_topic()
        if not topic:
            self._set_status("Pick a topic (or type a new one) first.")
            return
        source = "mic" if self.source_seg.get() == "Microphone" else "system"
        when = datetime.now()
        paths = session_paths(Path(self.cfg["root_dir"]), topic, when)
        try:
            self.recorder.start(source, paths.wav)
        except RuntimeError as e:
            self._set_status(str(e))
            return
        self.current_session = Session(
            topic=topic, when=when, source=source, paths=paths, status="Recording"
        )
        self._add_session_row(self.current_session)
        self.record_btn.configure(text="■ Stop", fg_color="#b03030")
        self._set_status(f"Recording {topic}...")
        self._refresh_topics(topic)

    def _stop_recording(self):
        session = self.current_session
        self.current_session = None
        self.record_btn.configure(text="● Record", fg_color=["#3B8ED0", "#1F6AA5"])
        try:
            self.recorder.stop()
        except RuntimeError as e:
            self._set_status(str(e))
            return
        self._set_status("Ready")
        if session is not None:
            self.worker.enqueue(session)

    def _refresh_topics(self, ensure: str):
        topics = list_topics(Path(self.cfg["root_dir"]))
        if ensure not in topics:
            topics.append(ensure)
        self.topic_menu.configure(values=sorted(topics) + [NEW_TOPIC])
        self.topic_menu.set(ensure)
        self.new_topic_entry.pack_forget()

    # ----- sessions panel -----
    def _build_sessions_panel(self):
        self.sessions_frame = ctk.CTkScrollableFrame(self, width=320, label_text="Sessions")
        self.sessions_frame.grid(row=0, column=1, sticky="nsw", padx=(0, 8), pady=8)

    def _add_session_row(self, session: Session):
        row = ctk.CTkFrame(self.sessions_frame)
        row.pack(fill="x", pady=2)
        name = ctk.CTkLabel(row, text=session.label, anchor="w")
        name.pack(side="left", padx=6, fill="x", expand=True)
        status = ctk.CTkLabel(row, text=session.status, width=110, anchor="e")
        status.pack(side="right", padx=6)
        row.status_label = status
        row.retry_btn = None
        for widget in (row, name):
            widget.bind("<Button-1>", lambda e, s=session: self._open_session(s))
        self.sessions.append(session)
        self.session_rows[id(session)] = row

    def on_session_update(self, session: Session):
        """Called from the worker thread — marshal to the UI thread."""
        self.after(0, self._apply_session_update, session)

    def _apply_session_update(self, session: Session):
        row = self.session_rows.get(id(session))
        if row is None:
            self._add_session_row(session)
            row = self.session_rows[id(session)]
        row.status_label.configure(text=session.status)
        if session.status == "Failed":
            row.status_label.configure(text_color="#e05050")
            self._set_status(f"{session.label} failed: {session.error}")
            if row.retry_btn is None:
                row.retry_btn = ctk.CTkButton(
                    row, text="Retry", width=54,
                    command=lambda s=session: self._retry(s),
                )
                row.retry_btn.pack(side="right", padx=4)
        elif session.status == "Done":
            row.status_label.configure(text_color="#50c878")
            if row.retry_btn is not None:
                row.retry_btn.destroy()
                row.retry_btn = None

    def _retry(self, session: Session):
        row = self.session_rows[id(session)]
        row.status_label.configure(text_color=("gray10", "gray90"))
        self.worker.enqueue(session)

    def _load_recent_from_disk(self):
        for recent in list_recent_sessions(Path(self.cfg["root_dir"])):
            row = ctk.CTkFrame(self.sessions_frame)
            row.pack(fill="x", pady=2)
            name = ctk.CTkLabel(row, text=recent.label, anchor="w")
            name.pack(side="left", padx=6, fill="x", expand=True)
            status = ctk.CTkLabel(
                row, text="Done" if recent.notes else "No notes",
                width=110, anchor="e",
            )
            status.pack(side="right", padx=6)
            for widget in (row, name):
                widget.bind(
                    "<Button-1>",
                    lambda e, r=recent: self._open_files(r.transcript, r.notes),
                )
        # Deferred via `after`: enqueueing here runs on_update synchronously,
        # and main.py's on_update closure isn't bound to a real window until
        # after AppWindow() returns from __init__. Scheduling it lets the
        # constructor finish first and the callback fire once mainloop starts.
        self.after(0, self._recover_orphaned_recordings)

    def _recover_orphaned_recordings(self):
        """WAVs left behind by an app-quit-mid-queue: not transcribed yet, so
        list_recent_sessions never sees them. Reconstruct a Session and
        resume processing automatically."""
        root = Path(self.cfg["root_dir"])
        for wav in find_orphaned_recordings(root):
            topic = wav.parent.parent.name
            date = wav.parent.name
            time = wav.name.removesuffix("_audio.wav")
            try:
                when = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H-%M")
            except ValueError:
                continue
            paths = session_paths(root, topic, when)
            session = Session(topic=topic, when=when, source="mic", paths=paths)
            self._add_session_row(session)
            self.worker.enqueue(session)

    # ----- detail pane -----
    def _build_detail_pane(self):
        right = ctk.CTkFrame(self)
        right.grid(row=0, column=2, sticky="nsew", padx=(0, 8), pady=8)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)
        right.grid_rowconfigure(3, weight=2)

        ctk.CTkLabel(right, text="Transcript").grid(row=0, column=0, sticky="w", padx=8)
        self.transcript_box = ctk.CTkTextbox(right, state="disabled", wrap="word")
        self.transcript_box.grid(row=1, column=0, sticky="nsew", padx=8, pady=4)

        ctk.CTkLabel(right, text="Notes (editable)").grid(row=2, column=0, sticky="w", padx=8)
        self.notes_box = ctk.CTkTextbox(right, wrap="word")
        self.notes_box.grid(row=3, column=0, sticky="nsew", padx=8, pady=4)

        self.save_btn = ctk.CTkButton(right, text="Save notes", command=self._save_notes)
        self.save_btn.grid(row=4, column=0, sticky="e", padx=8, pady=(0, 8))
        self._open_notes_path: Path | None = None

    def _open_session(self, session: Session):
        self._open_files(
            session.paths.transcript if session.paths.transcript.exists() else None,
            session.paths.notes if session.paths.notes.exists() else None,
        )

    def _open_files(self, transcript: Path | None, notes: Path | None):
        self.transcript_box.configure(state="normal")
        self.transcript_box.delete("1.0", "end")
        if transcript and transcript.exists():
            self.transcript_box.insert("1.0", transcript.read_text(encoding="utf-8"))
        self.transcript_box.configure(state="disabled")

        self.notes_box.delete("1.0", "end")
        self._open_notes_path = notes
        if notes and notes.exists():
            self.notes_box.insert("1.0", notes.read_text(encoding="utf-8"))

    def _save_notes(self):
        if self._open_notes_path is None:
            self._set_status("No notes file open.")
            return
        atomic_write(self._open_notes_path, self.notes_box.get("1.0", "end-1c"))
        self._set_status(f"Saved {self._open_notes_path.name}")

    # ----- misc -----
    def _set_status(self, msg: str):
        self.status_label.configure(text=msg)

    def _check_backend_async(self):
        def check():
            try:
                self.backend.ensure_model(
                    lambda msg: self.after(0, self._set_status, msg)
                )
            except Exception as e:
                self.after(0, self._set_status, str(e))

        threading.Thread(target=check, daemon=True).start()

    def open_settings(self):
        SettingsDialog(self, self.cfg, on_save=self._on_settings_saved)

    def _on_settings_saved(self):
        # New root dir / model names take effect via cfg, which every closure reads live.
        self.backend.model = self.cfg["ollama_model"]
        self._refresh_topics_from_disk()
        self._set_status("Settings saved.")

    def _refresh_topics_from_disk(self):
        # Path and list_topics are already imported at the top of app_window.py
        topics = list_topics(Path(self.cfg["root_dir"]))
        self.topic_menu.configure(values=(sorted(topics) + [NEW_TOPIC]) if topics else [NEW_TOPIC])
        if topics:
            self.topic_menu.set(topics[0])
