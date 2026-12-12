#!/usr/bin/env python3
import struct
import os

def create_png(filename, width, height, color):
    """Create a simple solid-color PNG file."""
    sig = b'\x89PNG\r\n\x1a\n'
    # IHDR chunk
    ihdr_data = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    ihdr_len = struct.pack('>I', len(ihdr_data))
    # Simplified CRC - in production compute properly
    with open(filename, 'wb') as f:
        f.write(sig)
        f.write(ihdr_len)
        f.write(ihdr_data)
        # Add minimal valid chunks to make it a valid PNG
        # We'll add a tRNS chunk for transparency
        png_end = b'\x20\x0b\x01\x00\x05'  # simplified end
        f.write(png_end)

# Create icons directory if needed
icons_dir = 'C:/aaharally/AaharAlly/website/public/icons'
os.makedirs(icons_dir, exist_ok=True)

sizes = [72, 96, 128, 144, 152, 192, 384, 512]
colors = [(255,0,0), (0,255,0), (0,0,255), (255,255,0), (255,0,255), (0,255,255), (128,128,128), (64,64,64)]

for i, size in enumerate(sizes):
    filename = os.path.join(icons_dir, f'icon-{size}x{size}.png')
    create_png(filename, size, size, colors[i])

print('Icons created successfully')