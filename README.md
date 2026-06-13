# Robodog Quadruped Robot

A fully functional 8-DOF quadruped robot inspired by Boston Dynamics robots, designed and built from the ground up for locomotion research, simulation, and embedded robotics development.

## Overview

Robodog is a custom-designed quadruped robot capable of walking forward, backward, and turning. The project combines mechanical design, simulation, embedded systems, and reinforcement learning to create a robust robotic platform for experimenting with legged locomotion.

The robot was designed in Fusion, simulated using MuJoCo, and controlled through Python running on an Orange Pi. The system utilizes eight ST3215 serial servos to actuate its four legs.

## Features

* Forward and backward locomotion
* Custom-designed 3D printed chassis and leg assemblies
* 8-DOF articulated leg system
* Real-time servo control using Python
* URDF-based robot model
* Physics simulation and testing in MuJoCo
* Currently developing reinforcement learning integration using PPO (Proximal Policy Optimization)

## Hardware

### Computing

* Orange Pi running Linux
* Python control software

### Actuation

* 8 × ST3215 serial bus servos
* 2 servos per leg:

  * Hip joint
  * Knee joint

### Mechanical Design

* Designed in Fusion
* Custom lightweight quadruped frame
* Inspired by Boston Dynamics Spot-style architecture

## Software Stack

| Component              | Technology |
| ---------------------- | ---------- |
| Robot Modeling         | URDF       |
| Simulation             | MuJoCo     |
| Control Software       | Python     |
| Reinforcement Learning | PPO        |
| CAD Design             | Fusion     |
| Operating System       | Linux      |

## Simulation Pipeline

1. Design robot geometry in Fusion.
2. Export and construct robot model using URDF.
3. Import URDF into MuJoCo for physics simulation.
4. Train locomotion policies using PPO.
5. Deploy learned control strategies to the physical robot through Python running on the Orange Pi.

## Results

The completed robot successfully demonstrates:

* Stable walking gait generation
* Forward locomotion
* Reverse locomotion
* Turning maneuvers
* Sim-to-real testing workflow

## Future Improvements

* IMU-based balance control
* Dynamic trotting and running gaits
* Terrain adaptation
* Autonomous navigation
* Vision-based obstacle avoidance

## Author

**Ryan Shin**

Designed, manufactured, programmed, and tested as a full-stack robotics project integrating mechanical engineering, embedded systems, simulation, and machine learning.
