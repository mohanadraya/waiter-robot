# Waiter Robot – Mechatronics Graduation Project

## Overview
An autonomous waiter robot designed to deliver orders within a restaurant environment.  
The system uses a **Raspberry Pi 4 Model B** as the main processing unit and an **Arduino UNO** for motion control.  
The Raspberry Pi handles image processing through a **USB webcam**, while the Arduino drives the robot’s servo motors based on serial communication commands received from the Raspberry Pi.

## Features
- Line following using **three IR sensors**
- Obstacle avoidance using **one ultrasonic sensor**
- Image processing via **OpenCV** on Raspberry Pi
- Real-time control commands sent to Arduino via **serial communication**
- Smooth movement using **360° MG995 servo motors** with wheel attachments
- Powered by a compact battery for approximately 30 minutes of operation

## Hardware Components
- Raspberry Pi 4 Model B
- Arduino UNO
- USB Webcam
- 3x Infrared Sensors
- 1x Ultrasonic Sensor
- 2x Servo Motors (MG995, 360° continuous rotation)
- Wheels (attached to servo motors)
- Custom lightweight chassis

## Software
- OS: Raspberry Pi OS (Bullseye)
- Programming Language: Python 3.11 (for Raspberry Pi), Arduino C++ (for motion control)
- Libraries: OpenCV, NumPy, PySerial, RPi.GPIO

## System Architecture
- **Raspberry Pi:** Captures and processes images, detects visual cues, and sends movement commands through serial communication.
- **Arduino UNO:** Receives serial commands from the Raspberry Pi and controls servo motors and sensors accordingly.

## Team Members
- Mouhanad Raya – System Design, Programming & Integration

## Demo Video
[Watch demo on Google Drive](https://drive.google.com/file/d/1CAdCmwzDQ2KgDpwri3LmADdrAQ9L69sZ/view?usp=sharing)

## License
MIT
