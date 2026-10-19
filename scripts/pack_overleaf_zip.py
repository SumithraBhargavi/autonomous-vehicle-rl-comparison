import os
import pathlib
import zipfile

def pack_zip():
    zip_path = pathlib.Path("RL_Final_Project_Report_Team_14_Overleaf.zip")
    src_dir = pathlib.Path("overleaf_project")
    
    if zip_path.exists():
        zip_path.unlink()
        
    print(f"Packaging {src_dir} into {zip_path}...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(src_dir):
            for file in files:
                full_path = pathlib.Path(root) / file
                rel_path = full_path.relative_to(src_dir)
                zipf.write(full_path, rel_path)
                
    print(f"Successfully created {zip_path} ({zip_path.stat().st_size} bytes).")
    with zipfile.ZipFile(zip_path, "r") as zipf:
        namelist = zipf.namelist()
        print(f"Total files in zip: {len(namelist)}")
        print("\nFiles in root:")
        for f in sorted(namelist):
            if "/" not in f and "\\" not in f:
                print(f"  {f}")
        print("\nDirectories included:")
        dirs = set(pathlib.Path(f).parts[0] for f in namelist if len(pathlib.Path(f).parts) > 1)
        for d in sorted(dirs):
            count = sum(1 for f in namelist if pathlib.Path(f).parts[0] == d)
            print(f"  {d}/ ({count} files)")

if __name__ == "__main__":
    pack_zip()
