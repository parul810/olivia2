"""
Workflow Registry for OLIVIA V2

Manages versioned, clinician-approved workflow JSON files.
Workflows are data, not code - hot-swappable without redeployment.
"""

import json
import os
from typing import Optional, Dict, Any
from pathlib import Path


class WorkflowRegistry:
    """Registry for loading and managing workflow JSON files."""
    
    def __init__(self, workflows_dir: str = "workflows"):
        """
        Initialize the workflow registry.
        
        Args:
            workflows_dir: Directory containing workflow JSON files
        """
        self.workflows_dir = Path(workflows_dir)
        self._workflows: Dict[str, Dict[str, Any]] = {}
        self._load_all_workflows()
    
    def _load_all_workflows(self):
        """Load all workflow JSON files from the workflows directory."""
        if not self.workflows_dir.exists():
            self.workflows_dir.mkdir(parents=True, exist_ok=True)
            return
        
        for json_file in self.workflows_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    workflow = json.load(f)
                    workflow_id = workflow.get("workflow_id")
                    if workflow_id:
                        # Store by workflow_id, support versioning
                        version_key = f"{workflow_id}_{workflow.get('version', '1.0')}"
                        self._workflows[version_key] = workflow
                        # Also store without version for latest lookup
                        base_id = workflow_id.rsplit('_V', 1)[0] if '_V' in workflow_id else workflow_id
                        if base_id not in self._workflows or self._is_newer_version(
                            workflow.get('version', '1.0'),
                            self._workflows[base_id].get('version', '1.0')
                        ):
                            self._workflows[base_id] = workflow
            except Exception as e:
                print(f"Error loading workflow {json_file}: {e}")
    
    def _is_newer_version(self, v1: str, v2: str) -> bool:
        """Compare version strings (simple numeric comparison)."""
        try:
            return float(v1) > float(v2)
        except ValueError:
            return v1 > v2
    
    def get_workflow(self, workflow_id: str, version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Get a workflow by ID and optionally version.
        
        Args:
            workflow_id: Workflow identifier (e.g., "US_ABDOMEN" or "US_ABDOMEN_V1")
            version: Optional version string (e.g., "1.0")
        
        Returns:
            Workflow dictionary or None if not found
        """
        if version:
            # Try with version suffix
            key = f"{workflow_id}_V{version}"
            if key in self._workflows:
                return self._workflows.get(key)
            # Also try with underscore separator
            key = f"{workflow_id}_{version}"
            if key in self._workflows:
                return self._workflows.get(key)
        
        # Try exact match first
        if workflow_id in self._workflows:
            return self._workflows.get(workflow_id)
        
        # Try to find by workflow_id field in stored workflows
        for key, workflow in self._workflows.items():
            if workflow.get("workflow_id") == workflow_id:
                return workflow
        
        # Try with version suffix patterns
        for key in self._workflows.keys():
            if key.startswith(workflow_id + "_") or key.startswith(workflow_id + "V"):
                return self._workflows.get(key)
        
        return None
    
    def list_workflows(self) -> list:
        """List all available workflows."""
        workflows = []
        seen = set()
        for key, workflow in self._workflows.items():
            if '_V' in key:
                base_id = key.rsplit('_V', 1)[0]
                if base_id not in seen:
                    workflows.append({
                        "workflow_id": workflow.get("workflow_id"),
                        "modality": workflow.get("modality"),
                        "study": workflow.get("study"),
                        "version": workflow.get("version"),
                        "status": workflow.get("status", "active")
                    })
                    seen.add(base_id)
        return workflows
    
    def get_exams_by_modality(self) -> Dict[str, list]:
        """
        Get all available exams grouped by modality.
        
        Returns:
            Dictionary mapping modality to list of exam names
            Example: {"MRI": ["MRI - Brain"], "Ultrasound": ["Ultrasound - Abdomen", ...]}
        """
        exams_by_modality = {}
        seen = set()
        
        for key, workflow in self._workflows.items():
            if '_V' in key:
                base_id = key.rsplit('_V', 1)[0]
                if base_id not in seen:
                    modality = workflow.get("modality", "Other")
                    study = workflow.get("study", "")
                    
                    if modality not in exams_by_modality:
                        exams_by_modality[modality] = []
                    
                    # Format exam name: "Modality - Study" or just "Study" if modality is in study name
                    if study:
                        if modality.lower() in study.lower():
                            exam_name = study
                        else:
                            exam_name = f"{modality} - {study}"
                        exams_by_modality[modality].append(exam_name)
                    
                    seen.add(base_id)
        
        return exams_by_modality
    
    def get_all_exams_list(self) -> str:
        """
        Get a formatted list of all available exams for display.
        
        Returns:
            Formatted string listing all exams grouped by modality
        """
        exams_by_modality = self.get_exams_by_modality()
        
        if not exams_by_modality:
            return "No exams are currently available."
        
        lines = []
        for modality, exams in sorted(exams_by_modality.items()):
            lines.append(f"**{modality}:**")
            for exam in sorted(exams):
                lines.append(f"• {exam}")
            lines.append("")  # Empty line between modalities
        
        return "\n".join(lines)
    
    def reload(self):
        """Reload all workflows from disk (hot-swap support)."""
        self._workflows.clear()
        self._load_all_workflows()


# Global registry instance
_registry: Optional[WorkflowRegistry] = None


def get_registry(workflows_dir: str = "workflows") -> WorkflowRegistry:
    """Get or create the global workflow registry instance."""
    global _registry
    if _registry is None:
        _registry = WorkflowRegistry(workflows_dir)
    return _registry
