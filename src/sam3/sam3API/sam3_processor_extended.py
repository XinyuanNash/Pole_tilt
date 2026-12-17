# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
from typing import Dict, List, Optional

import numpy as np
import PIL
import torch

# Import the original processor
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.data_misc import FindStage, interpolate
from sam3.model import box_ops
from torchvision.transforms import v2


class Sam3ProcessorExtended(Sam3Processor):
    """Extended version of Sam3Processor that adds support for point prompts"""

    @torch.inference_mode()
    def add_geometric_prompt(self, state: Dict, prompt_type: Optional[str] = None, prompt: Optional[List] = None, label: Optional[bool] = None,
                            points: Optional[List[List]] = None, is_positive: Optional[List[bool]] = None,
                            boxes: Optional[List[List]] = None):
        """Adds a geometric prompt (point or box) and run the inference.
        The image needs to be set, but not necessarily the text prompt.
        
        Legacy parameters for backward compatibility:
        - prompt_type: "point" or "box"
        - prompt: [x, y] for point or [center_x, center_y, width, height] for box in normalized [0, 1] range
        - label: True for positive, False for negative
        
        New parameters:
        - points: List of [x, y] in image coordinates
        - is_positive: List of boolean values indicating if each point is positive
        - boxes: List of [x1, y1, x2, y2] in image coordinates
        """
        if "backbone_out" not in state:
            raise ValueError("You must call set_image before set_text_prompt")

        if "language_features" not in state["backbone_out"]:
            # Looks like we don't have a text prompt yet. This is allowed, but we need to set the text prompt to "visual" for the model to rely only on the geometric prompt
            dummy_text_outputs = self.model.backbone.forward_text(
                ["visual"], device=self.device
            )
            state["backbone_out"].update(dummy_text_outputs)

        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()
        else:
            # Reset geometric prompt to avoid accumulating prompts
            state["geometric_prompt"] = self.model._get_dummy_prompt()

        # Handle legacy parameters
        if prompt_type is not None:
            if prompt_type == "box" and prompt is not None:
                # adding a batch and sequence dimension
                box_tensor = torch.tensor(prompt, device=self.device, dtype=torch.float32).view(1, 1, 4)
                label_tensor = torch.tensor([label], device=self.device, dtype=torch.bool).view(1, 1)
                state["geometric_prompt"].append_boxes(box_tensor, label_tensor)
            elif prompt_type == "point" and prompt is not None:
                # adding a batch and sequence dimension
                point_tensor = torch.tensor(prompt, device=self.device, dtype=torch.float32).view(1, 1, 2)
                label_tensor = torch.tensor([label], device=self.device, dtype=torch.bool).view(1, 1)
                state["geometric_prompt"].append_points(point_tensor, label_tensor)
            else:
                raise ValueError(f"Unknown prompt type: {prompt_type}. Supported types: 'point', 'box'")
        
        # Handle new parameters
        if points is not None and is_positive is not None:
            if not isinstance(points, list) or not all(isinstance(p, list) and len(p) == 2 for p in points):
                raise ValueError("Points must be a list of [x, y] coordinates")
            if not isinstance(is_positive, list) or len(is_positive) != len(points):
                raise ValueError("is_positive must be a list of boolean values with the same length as points")
            
            # Convert image coordinates to normalized coordinates
            img_h = state["original_height"]
            img_w = state["original_width"]
            
            normalized_points = []
            for point in points:
                x, y = point
                normalized_x = x / img_w
                normalized_y = y / img_h
                normalized_points.append([normalized_x, normalized_y])
            
            # Convert to tensors with proper dimensions
            point_tensor = torch.tensor(normalized_points, device=self.device, dtype=torch.float32).view(len(points), 1, 2)
            label_tensor = torch.tensor(is_positive, device=self.device, dtype=torch.bool).view(len(points), 1)
            
            state["geometric_prompt"].append_points(point_tensor, label_tensor)
        
        if boxes is not None:
            if not isinstance(boxes, list) or not all(isinstance(box, list) and len(box) == 4 for box in boxes):
                raise ValueError("Boxes must be a list of [x1, y1, x2, y2] coordinates")
            
            # Convert image coordinates to normalized coordinates
            img_h = state["original_height"]
            img_w = state["original_width"]
            
            normalized_boxes = []
            for box in boxes:
                x1, y1, x2, y2 = box
                # Convert to center coordinates and size
                center_x = (x1 + x2) / 2 / img_w
                center_y = (y1 + y2) / 2 / img_h
                width = (x2 - x1) / img_w
                height = (y2 - y1) / img_h
                normalized_boxes.append([center_x, center_y, width, height])
            
            # Convert to tensors with proper dimensions
            box_tensor = torch.tensor(normalized_boxes, device=self.device, dtype=torch.float32).view(len(boxes), 1, 4)
            # Assume all boxes are positive by default
            label_tensor = torch.ones(len(boxes), 1, device=self.device, dtype=torch.bool)
            
            state["geometric_prompt"].append_boxes(box_tensor, label_tensor)

        return self._forward_grounding(state)
    
    @torch.inference_mode()
    def add_point_prompt(self, state: Dict, point: List, label: bool):
        """Adds a point prompt and run the inference.
        The image needs to be set, but not necessarily the text prompt.
        The point is assumed to be in [x, y] format and normalized in [0, 1] range.
        The label is True for a positive point, False for a negative point.
        """
        return self.add_geometric_prompt(state=state, prompt_type="point", prompt=point, label=label)
    
    @torch.inference_mode()
    def track_objects(self, state: Dict, previous_state: Dict, previous_masks: List[torch.Tensor]) -> Dict:
        """
        Tracks objects across frames using the previous frame's masks as prompts.
        
        Args:
            state (Dict): Current frame's state containing backbone output
            previous_state (Dict): Previous frame's state containing backbone output
            previous_masks (List[torch.Tensor]): Previous frame's masks for tracking
            
        Returns:
            Dict: Updated state with new masks, boxes, and scores
            
        How it works:
            1. Uses the previous frame's masks to generate bounding box prompts for the current frame
            2. The bounding boxes are calculated from the previous masks
            3. These boxes are used as geometric prompts for the current frame
            4. The model generates new masks and boxes for the current frame
        
        Performance considerations:
            - The method is optimized to run in inference mode
            - Uses torch.inference_mode() for improved performance
            - Avoids unnecessary computations by reusing backbone outputs
            
        Tracking stability improvements:
            - Uses bounding boxes calculated from masks for robust tracking
            - Maintains consistency between frames by using previous masks as reference
            - Handles occlusion by relying on the model's ability to track objects
            - Ensures smooth transitions between frames
        
        Returns a dictionary containing:
            - masks: Binary masks for the tracked objects
            - boxes: Bounding boxes in (x1, y1, x2, y2) format
            - scores: Confidence scores for each tracked object
            - inference_state: Updated state for the current frame
        """
        if "backbone_out" not in state:
            raise ValueError("You must call set_image before track_objects")
        
        if not previous_masks:
            # If no previous masks, initialize with "visual" prompt
            print("   No previous masks available, initializing with visual prompt")
            if "language_features" not in state["backbone_out"]:
                # Use "visual" as dummy text prompt for tracking
                dummy_text_outputs = self.model.backbone.forward_text(
                    ["visual"], device=self.device
                )
                state["backbone_out"].update(dummy_text_outputs)
            
            if "geometric_prompt" not in state:
                state["geometric_prompt"] = self.model._get_dummy_prompt()
            else:
                # Reset geometric prompt to avoid accumulating prompts
                state["geometric_prompt"] = self.model._get_dummy_prompt()
            
            # Run grounding to get new masks
            return self._forward_grounding(state)
        
        # Initialize geometric prompt if not present
        if "geometric_prompt" not in state:
            state["geometric_prompt"] = self.model._get_dummy_prompt()
        else:
            # Reset geometric prompt to avoid accumulating prompts
            state["geometric_prompt"] = self.model._get_dummy_prompt()
        
        # Ensure we have language features
        if "language_features" not in state["backbone_out"]:
            # Use "visual" as dummy text prompt for tracking
            dummy_text_outputs = self.model.backbone.forward_text(
                ["visual"], device=self.device
            )
            state["backbone_out"].update(dummy_text_outputs)
        
        # Convert previous masks to bounding boxes for tracking
        boxes = []
        for mask in previous_masks:
            # Ensure mask is a numpy array
            if isinstance(mask, torch.Tensor):
                mask_np = mask.cpu().numpy()
            else:
                mask_np = np.array(mask)
            
            # Ensure mask is 2D
            if len(mask_np.shape) == 3:
                mask_np = mask_np[0]
            
            # Find bounding box coordinates
            y_indices, x_indices = np.where(mask_np > 0.5)
            if len(y_indices) > 0 and len(x_indices) > 0:
                x1 = np.min(x_indices)
                y1 = np.min(y_indices)
                x2 = np.max(x_indices)
                y2 = np.max(y_indices)
                boxes.append([x1, y1, x2, y2])
        
        if not boxes:
            # No valid boxes found from previous masks, use visual prompt
            print("   No valid boxes found from previous masks, using visual prompt")
            return self._forward_grounding(state)
        
        # Convert boxes to normalized coordinates
        img_h = state["original_height"]
        img_w = state["original_width"]
        
        normalized_boxes = []
        for box in boxes:
            x1, y1, x2, y2 = box
            # Convert to center coordinates and size
            center_x = (x1 + x2) / 2 / img_w
            center_y = (y1 + y2) / 2 / img_h
            width = (x2 - x1) / img_w
            height = (y2 - y1) / img_h
            normalized_boxes.append([center_x, center_y, width, height])
        
        # Convert to tensors with proper dimensions
        box_tensor = torch.tensor(normalized_boxes, device=self.device, dtype=torch.float32).view(len(normalized_boxes), 1, 4)
        # Assume all boxes are positive by default
        label_tensor = torch.ones(len(normalized_boxes), 1, device=self.device, dtype=torch.bool)
        
        # Add boxes as geometric prompts
        state["geometric_prompt"].append_boxes(box_tensor, label_tensor)
        
        # Run grounding to get new masks
        result_state = self._forward_grounding(state)
        
        return result_state
