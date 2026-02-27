#!/usr/bin/env python3
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uvicorn
from core.config import settings


if __name__ == "__main__":
    print("""
    ███╗   ██╗██╗   ██╗██████╗  █████╗ 
    ████╗  ██║╚██╗ ██╔╝██╔══██╗██╔══██╗
    ██╔██╗ ██║ ╚████╔╝ ██████╔╝███████║
    ██║╚██╗██║  ╚██╔╝  ██╔══██╗██╔══██║
    ██║ ╚████║   ██║   ██║  ██║██║  ██║
    ╚═╝  ╚═══╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝
    
    Neural Youth Reasoning Agent v0.0.1
    Una IA que aprende como un niño 🧠
    """)

    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level="info"
    )
