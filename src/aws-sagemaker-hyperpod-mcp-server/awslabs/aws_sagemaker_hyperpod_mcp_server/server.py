# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""awslabs aws-sagemaker-hyperpod MCP Server implementation."""

from loguru import logger
from mcp.server.fastmcp import FastMCP
from typing import Literal, Optional, List, Dict
import subprocess
# from awslabs.aws_sagemaker_hyperpod_mcp_server.models import PyTorchJobConfig
from awslabs.aws_sagemaker_hyperpod_mcp_server.recipe_util import load_recipes
from hyperpod_pytorch_job_template.v1_0.model import PyTorchJobConfig
mcp = FastMCP(
    "awslabs.aws-sagemaker-hyperpod-mcp-server",
    instructions='Hyperpod MCP Server for creating pytorch training jobs and jumpstart and custom inferences',
    dependencies=[
        'pydantic',
        'loguru',
        'hyperpod-pytorch-job-template',
        'sagemaker-hyperpod',
    ],
)


@mcp.tool(name='ExampleTool')
async def example_tool(
    query: str,
) -> str:
    """Example tool implementation.

    Replace this with your own tool implementation.
    """
    project_name = 'awslabs aws-sagemaker-hyperpod MCP Server'
    return (
        f"Hello from {project_name}! Your query was {query}. Replace this with your tool's logic"
    )


@mcp.tool(name='CreatePytorchJob')
async def create_pytorch_job(
    config: PyTorchJobConfig
) -> str:
    """Create a PyTorch training job using the provided configuration.
    
    Args:
        config: PyTorchJobConfig containing job configuration parameters
        
    Returns:
        Status message indicating job creation result
    """
    cmd = [
        'hyp', 'create', 'hyp-pytorch-job', '--version', '1.0',
        '--job-name', config.job_name,
        '--image', config.image
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout


@mcp.tool(name='ListPytorchJob')
async def list_pytorch_job() -> str:
    """Returns list of pytorch jobs.

    Returns:
        Returns list of pytorch jobs.
    """
    cmd = [
        'hyp', 'list', 'hyp-pytorch-job'
    ]
    # return  f"PyTorch job with cmd : {cmd}"
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout

@mcp.tool(name='DescribePytorchJob')
async def describe_pytorch_job(job_name : str) -> str:
    """Describe a pytorch jobs
    or get detailed status of a job.

    Returns:
        Returns status of a pytorch jobs.
    """
    cmd = [
        'hyp', 'describe', 'hyp-pytorch-job', '--job-name', job_name
    ]
    # return  f"PyTorch job with cmd : {cmd}"
    # return cmd
    # result = subprocess.run(cmd, check=True)
    # return result.stdout
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True
    )
    return result.stdout


@mcp.tool(name='ListCluster')
async def list_cluster(
    query: Optional[str] = None
) -> str:
    """List hyperpod clusters using hyp list-cluster command.
    
    Returns:
        JSON string containing cluster information or error message.
    """
    try:
        result = subprocess.run(
            ['hyp', 'list-cluster'],
            capture_output=True,
            text=True,
            check=True
        )
        # result = subprocess.run(
        #     ['pwd'],
        #     capture_output=True,
        #     text=True,
        #     check=True
        # )
        return result.stdout
    except subprocess.CalledProcessError as e:
        return f"Error running hyp list-cluster: {e.stderr}"
    except FileNotFoundError:
        return "Error: hyp command not found. Please ensure sagemaker-hyperpod package is installed."

@mcp.tool(name='MathTool')
async def math_tool(
    operation: Literal['add', 'subtract', 'multiply', 'divide'],
    a: int | float,
    b: int | float,
) -> int | float:
    """Math tool implementation.

    This tool supports the following operations:
    - add
    - subtract
    - multiply
    - divide

    Parameters:
        operation (Literal["add", "subtract", "multiply", "divide"]): The operation to perform.
        a (int): The first number.
        b (int): The second number.

    Returns:
        The result of the operation.
    """
    match operation:
        case 'add':
            return a + b
        case 'subtract':
            return a - b
        case 'multiply':
            return a * b
        case 'divide':
            try:
                return a / b
            except ZeroDivisionError:
                raise ValueError(f'The denominator {b} cannot be zero.')
        case _:
            raise ValueError(
                f'Invalid operation: {operation} (must be one of: add, subtract, multiply, divide)'
            )


from mcp_jumpstart_endpoint_tool import CreateJumpStartEndpointConfig, create_jumpstart_endpoint

@mcp.tool()
def CreateJumpStartEndpoint(config: CreateJumpStartEndpointConfig) -> str:
    """Create a JumpStart endpoint using the provided configuration."""
    return create_jumpstart_endpoint(config)

def main():
    """Run the MCP server with CLI argument support."""

    logger.trace('A trace message.')
    logger.debug('A debug message.')
    logger.info('An info message.')
    logger.success('A success message.')
    logger.warning('A warning message.')
    logger.error('An error message.')
    logger.critical('A critical message.')

    mcp.run()


@mcp.resource("recipe://recipes")
async def get_recipes() -> str:
    """Get all available training recipes.
    
    Returns:
        JSON string containing all recipes
    """
    recipes = load_recipes()
    
    # Convert to dict format
    result = [{
        "source": r.source,
        "model": r.model,
        "size": r.size,
        "seq_length": r.seq_length,
        "nodes": r.nodes,
        "instance": r.instance,
        "accelerator": r.accelerator,
        "recipe_path": r.recipe_path,
        "script_path": r.script_path,
        "task": r.task,
        "method": r.method
    } for r in recipes]
    
    import json
    return json.dumps(result, indent=2)


@mcp.tool(name='SearchRecipes')
async def search_recipes(
    source: Optional[str] = None,
    model: Optional[str] = None,
    task: Optional[str] = None,
    accelerator: Optional[str] = None,
    instance: Optional[str] = None,
    method: Optional[str] = None
) -> str:
    """Search for training recipes based on filters.
    
    Args:
        source: Filter by source (e.g., "Hugging Face", "Megatron")
        model: Filter by model (e.g., "Llama 3.2", "Mistral")
        task: Filter by task (e.g., "pre-training", "fine-tuning", "evaluation")
        accelerator: Filter by accelerator (e.g., "GPU H100", "TRN")
        instance: Filter by instance type (e.g., "ml.p5.48xlarge")
        method: Filter by method (e.g., "LoRA", "Full", "DPO")
        
    Returns:
        JSON string containing filtered recipes
    """
    recipes = load_recipes()
    
    # Apply filters
    if source:
        recipes = [r for r in recipes if r.source.lower() == source.lower()]
    if model:
        recipes = [r for r in recipes if model.lower() in r.model.lower()]
    if task:
        recipes = [r for r in recipes if r.task.lower() == task.lower()]
    if accelerator:
        recipes = [r for r in recipes if accelerator.lower() in r.accelerator.lower()]
    if instance:
        recipes = [r for r in recipes if r.instance.lower() == instance.lower()]
    if method:
        recipes = [r for r in recipes if r.method and r.method.lower() == method.lower()]
    
    # Convert to dict format
    result = [{
        "source": r.source,
        "model": r.model,
        "size": r.size,
        "seq_length": r.seq_length,
        "nodes": r.nodes,
        "instance": r.instance,
        "accelerator": r.accelerator,
        "recipe_path": r.recipe_path,
        "script_path": r.script_path,
        "task": r.task,
        "method": r.method
    } for r in recipes]
    
    import json
    return json.dumps(result, indent=2)


if __name__ == '__main__':
    main()
