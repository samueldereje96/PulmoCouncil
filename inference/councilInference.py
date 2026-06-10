import os
import librosa
import numpy as np
import torch
from rich.console import Console

from inference.pannInference import PannMember
from inference.pannKanInference import KanMember
from inference.yamnetInference import YamnetMember

console = Console()

class CouncilOrchestrator:
    SR = 16000
    MAX_LEN = 69651
    
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        console.print(f"[bold cyan]Initializing Council Orchestrator on {self.device}...[/bold cyan]")
        
        # Dynamically initialize members
        self.members = {
            "pann": PannMember(device=self.device),
            "pann-kan": KanMember(device=self.device),
            "yamnet": YamnetMember(device=self.device)
        }
        
    def _prepare_audio(self, audio_path):
        audio, _ = librosa.load(audio_path, sr=self.SR)
        if len(audio) > self.MAX_LEN:
            return audio[:self.MAX_LEN]
        return np.pad(audio, (0, self.MAX_LEN - len(audio)))

    def run_inference(self, audio_path):
        if not os.path.exists(audio_path):
            return {"error": "File not found"}

        # 1. Standardize Audio once for all members
        audio = self._prepare_audio(audio_path)
        
        # 2. Collect Individual Reports
        individual_reports = []
        for key, member in self.members.items():
            report = member.deliberate(audio)
            individual_reports.append(report)
            
        # 3. Calculate Final Council Verdict (Mean Average Fusion)
        # We'll average all raw_scores from all members
        all_classes = list(individual_reports[0]["raw_scores"].keys())
        fused_scores = {cls: 0.0 for cls in all_classes}
        
        for report in individual_reports:
            for cls in all_classes:
                fused_scores[cls] += report["raw_scores"][cls] / len(individual_reports)
        
        final_prediction = max(fused_scores, key=fused_scores.get)
        
        # 4. Final Response Structure (Perfect for React)
        response = {
            "council_verdict": final_prediction,
            "council_confidence": round(fused_scores[final_prediction], 5),
            "individual_reports": individual_reports,
            "metadata": {
                "active_members": len(individual_reports),
                "member_names": [m["name"] for m in individual_reports],
                "sample_rate": self.SR,
                "input_length": self.MAX_LEN,
                "device": self.device
            }
        }
        return response

if __name__ == "__main__":
    orchestrator = CouncilOrchestrator()
    result = orchestrator.run_inference("data/Test Audios/COPD.wav")
    console.print_json(data=result)