import json
import sys

def main():
    nb_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    
    with open(out_path, "w", encoding="utf-8") as out:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                source = cell.get("source", [])
                if isinstance(source, list):
                    out.write("".join(source) + "\n\n")
                else:
                    out.write(source + "\n\n")

if __name__ == "__main__":
    main()
