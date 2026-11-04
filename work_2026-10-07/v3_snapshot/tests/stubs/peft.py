"""CPU-only test stub for the two peft helpers used by arc_solver.worker."""
import torch


def get_peft_model_state_dict(model, adapter_name="default"):
    return {"w": torch.zeros(1)}


def set_peft_model_state_dict(model, state_dict, adapter_name="default"):
    return None
