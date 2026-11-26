@echo off
rem Run from "x64 Native Tools Command Prompt for VS" in this folder
cl /nologo /EHsc /O2 /std:c++17 /utf-8 main.cpp /Fe:dxgi10_test.exe user32.lib
cl /nologo /EHsc /O2 /std:c++17 /utf-8 gl_interop.cpp /Fe:gl_interop_test.exe
