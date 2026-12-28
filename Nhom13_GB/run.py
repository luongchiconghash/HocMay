"""Chạy đầy đủ từ CSV. Có thể chạy từng tệp theo thứ tự này."""
from pathlib import Path
import subprocess,sys
if __name__=='__main__':
    for name in ['train','stability','analyse','explain','figures','tables','export','verify']:
        print('>>>',name,flush=True)
        subprocess.run([sys.executable,name+'.py'],check=True,cwd=Path(__file__).resolve().parent)

