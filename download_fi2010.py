import hashlib, json, time, urllib.request
from pathlib import Path

DATASET = '73eb48d7-4dbc-4a10-a52a-da745b47a649'
MEMBER = '/published/BenchmarkDatasets/BenchmarkDatasets.zip'
SIZE = 1864361899
SHA256 = 'cea93692a270724fa91e8f124da641db727d757e5e0f0bb85067709e9932f664'
DEST = Path(__file__).resolve().parent / 'data/external/fi2010/BenchmarkDatasets.zip'

def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    part = DEST.with_suffix('.zip.part')
    payload = json.dumps({'cr_id': DATASET, 'file': MEMBER}).encode()
    request = urllib.request.Request('https://etsin.fairdata.fi/api/download/authorize', payload, {'Content-Type': 'application/json'})
    url = json.load(urllib.request.urlopen(request, timeout=30))['url']
    previous = part.stat().st_size if part.exists() else 0
    headers = {'Range': f'bytes={previous}-'} if previous else {}
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
    if response.status not in (200, 206):
        raise ValueError(f'unexpected HTTP status: {response.status}')
    if response.status == 206 and not response.headers.get('Content-Range', '').startswith(f'bytes {previous}-'):
        raise ValueError('unexpected byte range')
    digest, count, started, reported = hashlib.sha256(), 0, time.monotonic(), previous
    with response as source, part.open('a+b') as target:
        target.seek(0)
        if response.status == 206:
            while chunk := target.read(8 * 1024 * 1024):
                digest.update(chunk)
                count += len(chunk)
        else:
            with part.open('rb') as old:
                while count < previous:
                    chunk = source.read(min(8 * 1024 * 1024, previous - count))
                    if not chunk or chunk != old.read(len(chunk)):
                        raise ValueError('downloaded prefix differs from saved part')
                    digest.update(chunk)
                    count += len(chunk)
        target.seek(0, 2)
        while chunk := source.read(8 * 1024 * 1024):
            target.write(chunk)
            digest.update(chunk)
            count += len(chunk)
            if count - reported >= 64 * 1024 * 1024:
                seconds = time.monotonic() - started
                print(f'{count / 1e9:.2f}/{SIZE / 1e9:.2f} GB, {(count - previous) / seconds / 1e6:.2f} MB/s', flush=True)
                reported = count
    if count != SIZE or digest.hexdigest() != SHA256:
        raise ValueError(f'file mismatch: bytes={count}, sha256={digest.hexdigest()}')
    part.rename(DEST)
    print(f'OK: {DEST}', flush=True)

if __name__ == '__main__':
    main()
