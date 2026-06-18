import os
import sys
import subprocess
import requests
import tarfile
from tqdm import tqdm
from pathlib import Path
import shutil

def run_command(cmd, description):
    print(f"\n=== {description} ===")
    print(f"Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
        print("Success.")
    except subprocess.CalledProcessError as e:
        print(f"Error executing command: {e}")
        sys.exit(1)

def download_file(url, filename):
    response = requests.get(url, stream=True)
    total_size_in_bytes = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte
    progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)
    
    with open(filename, 'wb') as file:
        for data in response.iter_content(block_size):
            progress_bar.update(len(data))
            file.write(data)
    progress_bar.close()
    if total_size_in_bytes != 0 and progress_bar.n != total_size_in_bytes:
        print("ERROR, something went wrong")
        sys.exit(1)

def main():
    base_dir = Path(__file__).parent.absolute()
    data_dir = base_dir / "data"
    models_dir = base_dir / "models"
    
    data_dir.mkdir(exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    # 1. Download LibriSpeech train-clean-100 (Commented out as per user request)
    # librispeech_dir = data_dir / "LibriSpeech"
    # librispeech_dir.mkdir(exist_ok=True)
    # 
    # train_tar = librispeech_dir / "train-clean-100.tar.gz"
    # train_extract_dir = librispeech_dir / "train-clean-100"
    # 
    # print("\n[1/3] Step skipped: Checking LibriSpeech train-clean-100...")
    # if train_extract_dir.exists():
    #     print(f"Directory {train_extract_dir} already exists. Skipping download.")
    # else:
    #     if not train_tar.exists():
    #         print(f"Downloading train-clean-100.tar.gz to {train_tar}...")
    #         url = "https://www.openslr.org/resources/12/train-clean-100.tar.gz"
    #         download_file(url, train_tar)
    #     else:
    #         print(f"File {train_tar} already exists. Skipping download.")
    #         
    #     print("Extracting train-clean-100.tar.gz...")
    #     # Use tar -xzf for speed if available, else python tarfile
    #     try:
    #         # Try system tar first (usually faster)
    #         subprocess.run(["tar", "-xzf", str(train_tar), "-C", str(data_dir / "LibriSpeech")], check=True)
    #     except (subprocess.CalledProcessError, FileNotFoundError):
    #         print("System 'tar' failed or not found, using Python tarfile...")
    #         with tarfile.open(train_tar, "r:gz") as tar:
    #             tar.extractall(path=data_dir / "LibriSpeech")
    #     print("Extraction complete.")

    # 2. Clone CosyVoice Code Repository (Commented out as per user request)
    # cosyvoice_code_dir = models_dir / "CosyVoice"
    # print("\n[2/3] Step skipped: Checking CosyVoice Code Repository...")
    # if cosyvoice_code_dir.exists():
    #      print(f"Directory {cosyvoice_code_dir} already exists. Skipping clone.")
    # else:
    #     print("Cloning CosyVoice repository from GitHub...")
    #     # Try cloning from Gitee if in China for speed, or GitHub
    #     # Using GitHub as verified source
    #     try:
    #         run_command(["git", "clone", "https://github.com/FunAudioLLM/CosyVoice.git", str(cosyvoice_code_dir)], 
    #                    "Cloning CosyVoice Repo")
    #         
    #         # Install CosyVoice requirements
    #         print("Installing CosyVoice requirements...")
    #         req_file = cosyvoice_code_dir / "requirements.txt"
    #         if req_file.exists():
    #             subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req_file)], check=False)
    #     except Exception as e:
    #         print(f"Failed to clone or setup CosyVoice repo: {e}")

    # 3. Download CosyVoice-300M Model
    cosyvoice_model_dir = models_dir / "CosyVoice-300M"
    print("\n[3/3] Checking CosyVoice-300M Model...")
    if cosyvoice_model_dir.exists():
        print(f"Directory {cosyvoice_model_dir} already exists. Skipping download.")
    else:
        print("Downloading CosyVoice-300M model from ModelScope (recommended for China)...")
        
        # Check if git lfs is installed
        try:
            subprocess.run(["git", "lfs", "version"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            has_git_lfs = True
        except (subprocess.CalledProcessError, FileNotFoundError):
            has_git_lfs = False
            print("Warning: git-lfs not found. 'git clone' might fail for large files.")
            print("Trying to install modelscope library for download instead...")
        
        # Method A: Use ModelScope Library (Best if no git-lfs)
        try:
            try:
                import modelscope
            except ImportError:
                print("Installing modelscope library...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "modelscope"])
                import modelscope
            
            from modelscope import snapshot_download
            print("Starting snapshot_download...")
            
            # Use local cache to AVOID C DRIVE usage
            local_cache_dir = models_dir / "temp_dl_cache"
            local_cache_dir.mkdir(parents=True, exist_ok=True)
            print(f"Using temporary local cache dir: {local_cache_dir}")
            
            # Download to a temporary cache
            cache_path = snapshot_download('iic/CosyVoice-300M', cache_dir=str(local_cache_dir))
            print(f"Model downloaded to cache: {cache_path}")
            
            # Move to target directory
            print(f"Moving to {cosyvoice_model_dir}...")
            if cosyvoice_model_dir.exists():
                shutil.rmtree(cosyvoice_model_dir)
            
            # Sometimes shutil.copytree fails if dest exists, but we removed it.
            # Also cache_path is typically local_cache_dir/iic/CosyVoice-300M
            # Just to be safe, copy the contents.
            shutil.copytree(cache_path, cosyvoice_model_dir)
            
            # Clean up cache
            try:
                print("Cleaning up temporary cache...")
                shutil.rmtree(local_cache_dir)
            except Exception as e:
                print(f"Warning: could not delete temp cache: {e}")

            print("Model setup complete.")
            
        except Exception as e:
            print(f"ModelScope download failed: {e}")
            if has_git_lfs:
                print("Attempting git clone from ModelScope as fallback (might use C drive git config?)...")
                # To be safe against C drive usage, we should probably stick to the python method or warn user.
                # But if git is used, it downloads to current dir, so it's safe for C drive space.
                run_command(["git", "clone", "https://www.modelscope.cn/iic/CosyVoice-300M.git", str(cosyvoice_model_dir)],
                           "Cloning CosyVoice-300M Model")
            else:
                print("Error: Could not download model. Please install git-lfs or check internet connection.")

    print("\nAll resources check/download steps finished.")
    print("Please verify the 'models' and 'data' directories.")

if __name__ == "__main__":
    main()
