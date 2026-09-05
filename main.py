import argparse
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

def main():
    parser = argparse.ArgumentParser(description='Vehicle Recognition System')
    parser.add_argument('--mode', choices=['api', 'webcam', 'video', 'image'],
                       default='api', help='Run mode')
    parser.add_argument('--input', help='Input file path')
    parser.add_argument('--output', help='Output file path')
    parser.add_argument('--host', default='0.0.0.0', help='API host')
    parser.add_argument('--port', type=int, default=8000, help='API port')
    
    args = parser.parse_args()
    
    if args.mode == 'api':
        from api.app import app
        import uvicorn
        print(f'🚀 Starting API at http://{args.host}:{args.port}')
        uvicorn.run(app, host=args.host, port=args.port)

if __name__ == '__main__':
    main()
