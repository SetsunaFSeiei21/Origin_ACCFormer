from dataclasses import dataclass, field
from typing import List, Dict, Union, Tuple

class CircuitDescription:
    
    _opamp_5t_netlist: List[List[int]] = field(
        
        default_factory= lambda: [
            [1,1,1,1,1,0,0],
            [1,1,0,1,1,0,0],
            [1,0,1,1,0,0,0],
            [0,1,1,1,0,0,0],
            [1,1,0,0,1,1,1],
            [0,0,0,0,1,1,1],
            [0,0,0,0,1,1,1]
            ],
        
        metadata={
            "description": "netlist of 5t_opamp"
        })
        
    _opamp_5t_device_function: Dict[str, Dict[str, Union[str, List[str]]]] = field(
        
        default_factory= lambda: {
            "X1": {
                "device_type":"nmos",
                "device_function": ["input differential pair"]
            },
            "X2": {
                "device_type":"nmos",
                "device_function": ["input differential pair"]
            },
            "X3": {
                "device_type":"pmos",
                "device_function": ["current mirror", "current mirror bias mos"]
            },
            "X4": {
                "device_type":"pmos",
                "device_function": ["current mirror"]
            },
            "X5": {
                "device_type": "nmos",
                "device_function": ["current mirror", "tail current"]
            },
            "X6":{
                "device_type": "nmos",
                "device_function": ["current mirror", "current mirror bias mos"]
            },
            "IBIAS": {
                "device_type": "current source",
                "device_function": ["bias current"]
            }
        },
        
        metadata={
            "description": "device type and device function"
        }
    )
    
    _two_stage_opamp_netlist: List[List[int]] = field(
        
        default_factory = lambda: [
            [1,1,1,1,1,0,0,0,0,0,0],
            [1,1,0,1,1,1,0,0,0,1,0],
            [1,0,1,1,0,0,0,0,0,0,0],
            [0,1,1,1,0,1,0,0,0,1,0],
            [1,1,0,0,1,0,1,1,0,0,1],
            [0,1,0,1,0,1,1,0,1,1,0],
            [0,0,0,0,0,1,1,1,1,0,1],
            [0,0,0,0,1,0,1,1,0,0,1],
            [0,0,0,0,0,1,1,0,1,1,0],
            [0,1,0,1,0,1,0,0,1,1,0],
            [0,0,0,0,1,0,1,1,0,0,1]
        ],
        
        metadata={
            "description": "netlist of two-stage opamp"
        }
    )
    
    _two_stage_opamp_device_function = field(
        
        default_factory= lambda: {
            "X1": {
                'device_type': 'nmos',
                'device_function': ['input differential pair']
            },
            "X2": {
                'device_type': 'nmos',
                'device_function': ['input differential pair']
            },
            "X3": {
                'device_type': 'pmos',
                'device_function': ['current mirror', 'current mirror bias mos']
            },
            "X4": {
                'device_type': 'pmos',
                'device_function': ['current mirror']
            },
            "X5": {
                'device_type': 'nmos',
                'device_function': ['current mirror', 'tail current']
            },
            "X6": {
                'device_type': 'pmos',
                'device_function': ['input transistor']
            },
            "X7": {
                'device_type': 'nmos',
                'device_function': ['current mirror']
            },
            "X8": {
                'device_type': 'pmos',
                'device_function': ['current mirror', 'current mirror bias mos']
            },
            "CAP": {
                'device_type': 'capacitor',
                'device_function': ['Cc']
            },
            "RES": {
                'device_type': 'resistor',
                'device_function': ['Cr']
            },
            "IBIAS": {
                'device_type': 'current source',
                'device_function': ['bias current']
            }
        }
        
    )
    
    @staticmethod
    def get_circuit_description(circuit_name: str) -> Tuple[List[List[int]], Dict[str, Dict[str, Union[str, List[str]]]]]:
        if circuit_name == "5t-opamp":
            return CircuitDescription._opamp_5t_netlist, CircuitDescription._opamp_5t_device_function
        elif circuit_name == "two-stage-opamp":
            return CircuitDescription._two_stage_opamp_netlist, CircuitDescription._two_stage_opamp_device_function
        else:
            raise ValueError(f"circuit_name {circuit_name} not found")
