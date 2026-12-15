from typing import Optional, List
from datetime import datetime
from pydantic import BaseModel, field_validator


class LabProject(BaseModel):
    id: int
    project_name: str


class Computer(BaseModel):
    computer_name: str


class Sample(BaseModel):
    name: str


class LabEquipment(BaseModel):
    samples_list: List[Sample] = []


class LabInformation(BaseModel):
    id: int
    lab_name: str
    computer: Optional[Computer] = None
    lab_equipment: Optional[LabEquipment] = None

    def get_sample_names(self) -> List[str]:
        """Get list of sample names from lab equipment."""
        if not self.lab_equipment or not self.lab_equipment.samples_list:
            return []
        return [sample.name for sample in self.lab_equipment.samples_list]


class TimeSlot(BaseModel):
    """Represents a time slot with start and end times."""

    start: datetime
    end: datetime

    @field_validator("start", "end")
    @classmethod
    def normalize_dates(cls, v: datetime) -> datetime:
        """Strip timezone for consistent comparison."""
        return v.replace(tzinfo=None) if v.tzinfo else v
