"""Verify or re-download the two public inputs. Never replace an unrecognised file."""
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from .data import DATA, check_bytes


def main():
    DATA.mkdir(exist_ok=True, parents=True)
    files={"biodeg.csv":"https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip",
           "ijerph-17-09322-s001.zip":
           "https://mdpi-res.com/d_attachment/ijerph/ijerph-17-09322/article_deploy/ijerph-17-09322-s001.zip"}
    for name,url in files.items():
        target=DATA/name
        if not target.exists():
            with urlopen(url,timeout=90) as response:
                content=response.read()
            if name=="biodeg.csv":
                with ZipFile(BytesIO(content)) as archive:
                    content=archive.read("biodeg.csv")
            check_bytes(name,content)
            with target.open("xb") as f:
                f.write(content)
        check_bytes(name,target.read_bytes())
        print("Verified",target.name)


if __name__=="__main__":
    main()
