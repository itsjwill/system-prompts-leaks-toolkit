#!/usr/bin/env python3
"""
Advanced Chains Example

This module demonstrates advanced usage patterns for chaining system prompts,
creating complex prompt workflows, and building sophisticated AI interactions.

Part of the system-prompts-leaks toolkit.
"""

import asyncio
import logging
from typing import Dict, List, Optional, Union, Any, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import sys
import json
from datetime import datetime

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.prompts import SystemPromptManager, PromptTemplate
from src.templates import TemplateEngine
from src.utils import validate_prompt, sanitize_input

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ChainStepType(Enum):
    """Types of chain steps."""
    PROMPT = "prompt"
    VALIDATION = "validation"
    TRANSFORMATION = "transformation"
    CONDITION = "condition"
    PARALLEL = "parallel"
    LOOP = "loop"


@dataclass
class ChainStep:
    """Represents a single step in a prompt chain."""
    name: str
    step_type: ChainStepType
    prompt_template: Optional[str] = None
    validation_func: Optional[Callable[[str], bool]] = None
    transform_func: Optional[Callable[[str], str]] = None
    condition_func: Optional[Callable[[str], bool]] = None
    next_steps: List[str] = field(default_factory=list)
    parallel_steps: List[str] = field(default_factory=list)
    loop_condition: Optional[Callable[[str, int], bool]] = None
    max_iterations: int = 5
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ChainResult:
    """Result of a chain execution."""
    success: bool
    final_output: str
    step_outputs: Dict[str, str]
    execution_path: List[str]
    errors: List[str]
    execution_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class PromptChainBuilder:
    """Builder for creating complex prompt chains."""
    
    def __init__(self, prompt_manager: SystemPromptManager):
        self.prompt_manager = prompt_manager
        self.template_engine = TemplateEngine()
        self.steps: Dict[str, ChainStep] = {}
        self.start_step: Optional[str] = None
        self.context: Dict[str, Any] = {}
    
    def add_prompt_step(
        self,
        name: str,
        prompt_template: str,
        next_steps: Optional[List[str]] = None
    ) -> "PromptChainBuilder":
        """Add a prompt step to the chain."""
        step = ChainStep(
            name=name,
            step_type=ChainStepType.PROMPT,
            prompt_template=prompt_template,
            next_steps=next_steps or []
        )
        self.steps[name] = step
        
        if self.start_step is None:
            self.start_step = name
            
        return self
    
    def add_validation_step(
        self,
        name: str,
        validation_func: Callable[[str], bool],
        success_step: str,
        failure_step: Optional[str] = None
    ) -> "PromptChainBuilder":
        """Add a validation step to the chain."""
        next_steps = [success_step]
        if failure_step:
            next_steps.append(failure_step)
            
        step = ChainStep(
            name=name,
            step_type=ChainStepType.VALIDATION,
            validation_func=validation_func,
            next_steps=next_steps
        )
        self.steps[name] = step
        return self
    
    def add_transformation_step(
        self,
        name: str,
        transform_func: Callable[[str], str],
        next_steps: Optional[List[str]] = None
    ) -> "PromptChainBuilder":
        """Add a transformation step to the chain."""
        step = ChainStep(
            name=name,
            step_type=ChainStepType.TRANSFORMATION,
            transform_func=transform_func,
            next_steps=next_steps or []
        )
        self.steps[name] = step
        return self
    
    def add_conditional_step(
        self,
        name: str,
        condition_func: Callable[[str], bool],
        true_step: str,
        false_step: str
    ) -> "PromptChainBuilder":
        """Add a conditional step to the chain."""
        step = ChainStep(
            name=name,
            step_type=ChainStepType.CONDITION,
            condition_func=condition_func,
            next_steps=[true_step, false_step]
        )
        self.steps[name] = step
        return self
    
    def add_parallel_step(
        self,
        name: str,
        parallel_steps: List[str],
        next_steps: Optional[List[str]] = None
    ) -> "PromptChainBuilder":
        """Add a parallel execution step to the chain."""
        step = ChainStep(
            name=name,
            step_type=ChainStepType.PARALLEL,
            parallel_steps=parallel_steps,
            next_steps=next_steps or []
        )
        self.steps[name] = step
        return self
    
    def add_loop_step(
        self,
        name: str,
        loop_step: str,
        loop_condition: Callable[[str, int], bool],
        max_iterations: int = 5,
        next_steps: Optional[List[str]] = None
    ) -> "PromptChainBuilder":
        """Add a loop step to the chain."""
        step = ChainStep(
            name=name,
            step_type=ChainStepType.LOOP,
            next_steps=[loop_step] + (next_steps or []),
            loop_condition=loop_condition,
            max_iterations=max_iterations
        )
        self.steps[name] = step
        return self
    
    def set_context(self, context: Dict[str, Any]) -> "PromptChainBuilder":
        """Set the execution context."""
        self.context.update(context)
        return self
    
    def build(self) -> "PromptChain":
        """Build the prompt chain."""
        if not self.start_step:
            raise ValueError("No start step defined")
        
        return PromptChain(
            steps=self.steps.copy(),
            start_step=self.start_step,
            context=self.context.copy(),
            prompt_manager=self.prompt_manager,
            template_engine=self.template_engine
        )


class PromptChain:
    """Executes complex prompt chains with advanced flow control."""
    
    def __init__(
        self,
        steps: Dict[str, ChainStep],
        start_step: str,
        context: Dict[str, Any],
        prompt_manager: SystemPromptManager,
        template_engine: TemplateEngine
    ):
        self.steps = steps
        self.start_step = start_step
        self.context = context
        self.prompt_manager = prompt_manager
        self.template_engine = template_engine
        self.step_outputs: Dict[str, str] = {}
        self.execution_path: List[str] = []
        self.errors: List[str] = []
    
    async def execute(self, initial_input: str = "") -> ChainResult:
        """Execute the prompt chain."""
        start_time = datetime.now()
        
        try:
            current_input = initial_input
            current_step = self.start_step
            
            while current_step:
                if current_step not in self.steps:
                    error = f"Step '{current_step}' not found"
                    self.errors.append(error)
                    logger.error(error)
                    break
                
                step = self.steps[current_step]
                self.execution_path.append(current_step)
                
                try:
                    result = await self._execute_step(step, current_input)
                    self.step_outputs[current_step] = result
                    current_input = result
                    
                    # Determine next step
                    current_step = self._get_next_step(step, result)
                    
                except Exception as e:
                    error = f"Error in step '{current_step}': {str(e)}"
                    self.errors.append(error)
                    logger.error(error)
                    break
            
            execution_time = (datetime.now() - start_time).total_seconds()
            
            return ChainResult(
                success=len(self.errors) == 0,
                final_output=current_input,
                step_outputs=self.step_outputs.copy(),
                execution_path=self.execution_path.copy(),
                errors=self.errors.copy(),
                execution_time=execution_time,
                metadata={"context": self.context}
            )
            
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            error = f"Chain execution failed: {str(e)}"
            self.errors.append(error)
            logger.error(error)
            
            return ChainResult(
                success=False,
                final_output="",
                step_outputs=self.step_outputs.copy(),
                execution_path=self.execution_path.copy(),
                errors=self.errors.copy(),
                execution_time=execution_time
            )
    
    async def _execute_step(self, step: ChainStep, input_data: str) -> str:
        """Execute a single step in the chain."""
        logger.info(f"Executing step: {step.name} ({step.step_type.value})")
        
        if step.step_type == ChainStepType.PROMPT:
            return await self._execute_prompt_step(step, input_data)
        elif step.step_type == ChainStepType.VALIDATION:
            return await self._execute_validation_step(step, input_data)
        elif step.step_type == ChainStepType.TRANSFORMATION:
            return await self._execute_transformation_step(step, input_data)
        elif step.step_type == ChainStepType.CONDITION:
            return await self._execute_condition_step(step, input_data)
        elif step.step_type == ChainStepType.PARALLEL:
            return await self._execute_parallel_step(step, input_data)
        elif step.step_type == ChainStepType.LOOP:
            return await self._execute_loop_step(step, input_data)
        else:
            raise ValueError(f"Unknown step type: {step.step_type}")
    
    async def _execute_prompt_step(self, step: ChainStep, input_data: str) -> str:
        """Execute a prompt step."""
        if not step.prompt_template:
            raise ValueError("Prompt template is required for prompt steps")
        
        # Render the prompt template with context and input
        context = {**self.context, "input": input_data, "previous_outputs": self.step_outputs}
        rendered_prompt = self.template_engine.render_template(step.prompt_template, context)
        
        # Simulate AI response (in real implementation, this would call an AI service)
        await asyncio.sleep(0.1)  # Simulate processing time
        
        # For demonstration, we'll return a modified version of the input
        return f"AI Response to: {rendered_prompt[:100]}..."
    
    async def _execute_validation_step(self, step: ChainStep, input_data: str) -> str:
        """Execute a validation step."""
        if not step.validation_func:
            raise ValueError("Validation function is required for validation steps")
        
        is_valid = step.validation_func(input_data)
        
        if is_valid:
            return input_data
        else:
            raise ValueError(f"Validation failed for step {step.name}")
    
    async def _execute_transformation_step(self, step: ChainStep, input_data: str) -> str:
        """Execute a transformation step."""
        if not step.transform_func:
            raise ValueError("Transform function is required for transformation steps")
        
        return step.transform_func(input_data)
    
    async def _execute_condition_step(self, step: ChainStep, input_data: str) -> str:
        """Execute a condition step."""
        # Condition steps don't modify the data, just determine flow
        return input_data
    
    async def _execute_parallel_step(self, step: ChainStep, input_data: str) -> str:
        """Execute parallel steps."""
        if not step.parallel_steps:
            return input_data
        
        # Execute all parallel steps concurrently
        tasks = []
        for parallel_step_name in step.parallel_steps:
            if parallel_step_name in self.steps:
                parallel_step = self.steps[parallel_step_name]
                task = self._execute_step(parallel_step, input_data)
                tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Combine results (simple concatenation for demo)
        combined_result = " | ".join(
            str(result) for result in results 
            if not isinstance(result, Exception)
        )
        
        return combined_result or input_data
    
    async def _execute_loop_step(self, step: ChainStep, input_data: str) -> str:
        """Execute a loop step."""
        if not step.loop_condition or not step.next_steps:
            return input_data
        
        current_data = input_data
        iteration = 0
        
        while (iteration < step.max_iterations and 
               step.loop_condition(current_data, iteration)):
            
            loop_step_name = step.next_steps[0]
            if loop_step_name in self.steps:
                loop_step = self.steps[loop_step_name]
                current_data = await self._execute_step(loop_step, current_data)
            
            iteration += 1
        
        return current_data
    
    def _get_next_step(self, step: ChainStep, result: str) -> Optional[str]:
        """Determine the next step based on the current step and result."""
        if not step.next_steps:
            return None
        
        if step.step_type == ChainStepType.CONDITION:
            if step.condition_func:
                condition_result = step.condition_func(result)
                return step.next_steps[0] if condition_result else step.next_steps[1]
        
        elif step.step_type == ChainStepType.VALIDATION:
            # Validation passed if we got here, so take the success path
            return step.next_steps[0] if step.next_steps else None
        
        elif step.step_type == ChainStepType.LOOP:
            # Loop logic is handled in the execute step
            return step.next_steps[1] if len(step.next_steps) > 1 else None
        
        # Default: take the first next step
        return step.next_steps[0] if step.next_steps else None


class AdvancedChainExamples:
    """Collection of advanced chain examples."""
    
    def __init__(self):
        self.prompt_manager = SystemPromptManager()
        self.setup_sample_prompts()
    
    def setup_sample_prompts(self):
        """Setup sample prompts for examples."""
        prompts = {
            "analyzer": "Analyze the following content: