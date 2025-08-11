#!/usr/bin/env python3

from typing import Optional
from pydantic import BaseModel, Field
import json


class CreateJumpStartEndpointConfig(BaseModel):
    """Configuration for creating a JumpStart endpoint"""
    model_id: str = Field(description="JumpStart model ID")
    model_version: Optional[str] = Field(default=None, description="Model version")
    instance_type: str = Field(description="Instance type for the endpoint")
    endpoint_name: str = Field(description="Name for the SageMaker endpoint")
    tls_certificate_output_s3_uri: Optional[str] = Field(default=None, description="S3 URI for TLS certificate output")
    name: Optional[str] = Field(default=None, description="Metadata name for the resource")
    namespace: Optional[str] = Field(default=None, description="Kubernetes namespace")
    debug: bool = Field(default=False, description="Enable debug logging")


def create_jumpstart_endpoint(config: CreateJumpStartEndpointConfig) -> str:
    """
    Create a JumpStart endpoint using the provided configuration.

    Args:
        config: CreateJumpStartEndpointConfig containing endpoint configuration parameters

    Returns:
        Status message indicating endpoint creation result
    """
    try:
        from sagemaker.hyperpod.inference.hp_jumpstart_endpoint import HPJumpStartEndpoint
        from sagemaker.hyperpod.inference.config.hp_jumpstart_endpoint_config import (
            Model, Server, SageMakerEndpoint, TlsConfig
        )

        # Create model configuration
        model_config = Model(
            model_id=config.model_id,
            model_version=config.model_version
        )

        # Create server configuration
        server_config = Server(
            instance_type=config.instance_type
        )

        # Create endpoint configuration
        endpoint_config = SageMakerEndpoint(
            name=config.endpoint_name
        )

        # Create TLS configuration if provided
        tls_config = None
        if config.tls_certificate_output_s3_uri:
            tls_config = TlsConfig(
                tls_certificate_output_s3_uri=config.tls_certificate_output_s3_uri
            )

        # Create the JumpStart endpoint object
        endpoint_kwargs = {
            "model": model_config,
            "server": server_config,
            "sage_maker_endpoint": endpoint_config
        }

        if tls_config:
            endpoint_kwargs["tls_config"] = tls_config

        js_endpoint = HPJumpStartEndpoint(**endpoint_kwargs)

        # Create the endpoint
        js_endpoint.create(
            name=config.name,
            namespace=config.namespace,
            debug=config.debug
        )

        return f"Successfully initiated creation of JumpStart endpoint '{config.endpoint_name}'"

    except ImportError as e:
        return f"Error: Required modules not available - {str(e)}"
    except Exception as e:
        return f"Error creating JumpStart endpoint: {str(e)}"


# MCP Tool Definition
def get_mcp_tool_definition():
    """Returns the MCP tool definition for creating JumpStart endpoints"""
    return {
        "name": "CreateJumpStartEndpoint",
        "description": "Create a JumpStart endpoint using the provided configuration.",
        "parameters": {
            "type": "object",
            "properties": {
                "config": {
                    "$ref": "#/$defs/CreateJumpStartEndpointConfig"
                },
                "explanation": {
                    "type": "string",
                    "description": "One sentence explanation as to why this tool is being used, and how it contributes to the goal."
                }
            },
            "required": ["config"],
            "$defs": {
                "CreateJumpStartEndpointConfig": {
                    "type": "object",
                    "properties": {
                        "model_id": {
                            "type": "string",
                            "description": "JumpStart model ID"
                        },
                        "model_version": {
                            "type": "string",
                            "description": "Model version",
                            "default": None
                        },
                        "instance_type": {
                            "type": "string",
                            "description": "Instance type for the endpoint"
                        },
                        "endpoint_name": {
                            "type": "string",
                            "description": "Name for the SageMaker endpoint"
                        },
                        "tls_certificate_output_s3_uri": {
                            "type": "string",
                            "description": "S3 URI for TLS certificate output",
                            "default": None
                        },
                        "name": {
                            "type": "string",
                            "description": "Metadata name for the resource",
                            "default": None
                        },
                        "namespace": {
                            "type": "string",
                            "description": "Kubernetes namespace",
                            "default": None
                        },
                        "debug": {
                            "type": "boolean",
                            "description": "Enable debug logging",
                            "default": False
                        }
                    },
                    "required": ["model_id", "instance_type", "endpoint_name"]
                }
            }
        }
    }


# Example usage function for testing
def example_usage():
    """Example of how to use the MCP tool"""
    config = CreateJumpStartEndpointConfig(
        model_id="deepseek-llm-r1-distill-qwen-1-5b",
        model_version="2.0.4",
        instance_type="ml.g5.8xlarge",
        endpoint_name="my-jumpstart-endpoint",
        tls_certificate_output_s3_uri="s3://my-bucket/tls-certs/",
        debug=True
    )

    result = create_jumpstart_endpoint(config)
    print(result)


if __name__ == "__main__":
    # Print the MCP tool definition
    print("MCP Tool Definition:")
    print(json.dumps(get_mcp_tool_definition(), indent=2))

    print("\nExample usage:")
    example_usage()