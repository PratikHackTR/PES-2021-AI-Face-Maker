from __future__ import annotations

import traceback

from PySide6.QtCore import QThread, Signal

from core.job_manager import PipelineManager
from core.schemas import JobConfig


class FullPipelineWorker(QThread):
    log_line = Signal(str)
    finished_job = Signal(object)
    failed = Signal(str)

    def __init__(self, manager: PipelineManager, job: JobConfig) -> None:
        super().__init__()
        self.manager = manager
        self.job = job

    def run(self) -> None:
        try:
            result = self.manager.run_full_pipeline(self.job, log=self.log_line.emit)
            self.finished_job.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class RepackTextureWorker(QThread):
    log_line = Signal(str)
    finished_job = Signal(object)
    failed = Signal(str)

    def __init__(self, manager: PipelineManager, job: JobConfig) -> None:
        super().__init__()
        self.manager = manager
        self.job = job

    def run(self) -> None:
        try:
            result = self.manager.repack_texture_and_fpk(self.job, log=self.log_line.emit)
            self.finished_job.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ApplyMiniEditsWorker(QThread):
    log_line = Signal(str)
    finished_job = Signal(object)
    failed = Signal(str)

    def __init__(self, manager: PipelineManager, job: JobConfig) -> None:
        super().__init__()
        self.manager = manager
        self.job = job

    def run(self) -> None:
        try:
            result = self.manager.apply_mini_edits_and_pack(self.job, log=self.log_line.emit)
            self.finished_job.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())
