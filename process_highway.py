import requests
import os

print('='*60)
print('🚗 HIGHWAY VEHICLE DETECTION WITH BOUNDING BOXES')
print('='*60)

# Use existing video
video_path = 'highway.mp4'

if not os.path.exists(video_path):
    # Try to copy from Downloads
    import shutil
    downloads = r'c:\Users\Sherry\Downloads\WhatsApp Video 2026-09-05 at 6.51.07 PM.mp4'
    if os.path.exists(downloads):
        shutil.copy(downloads, 'highway.mp4')
        print('✅ Copied video from Downloads')
    else:
        print('❌ Video not found')
        exit()

print(f'\n📹 Processing: {video_path}')
print('⏳ Detecting EVERY vehicle and drawing boxes with labels...\n')

with open(video_path, 'rb') as f:
    r = requests.post('http://localhost:8000/predict/video', files={'file': f})

if r.status_code == 200:
    output = 'highway_detected.mp4'
    with open(output, 'wb') as f:
        f.write(r.content)
    print(f'✅ Saved: {output}')
    print(f'📹 Open {output} to see EVERY vehicle with bounding boxes and labels!')
    print(f'📂 Full path: {os.path.abspath(output)}')
    
    # Auto-open the video
    os.startfile(output)
else:
    print(f'❌ Error: {r.text}')
