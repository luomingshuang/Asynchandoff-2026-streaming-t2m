"""Preview the static project page with seekable MP4 byte ranges."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse

class MediaHandler(SimpleHTTPRequestHandler):
    def send_head(self):
        self.remaining = None
        path = Path(self.translate_path(self.path))
        request = self.headers.get('Range', '')
        if path.is_file() and request.startswith('bytes=') and ',' not in request:
            size = path.stat().st_size
            try:
                a, b = request[6:].split('-', 1)
                start = int(a) if a else max(0, size-int(b))
                end = min(int(b) if b and a else size-1, size-1)
                if not 0 <= start <= end < size:
                    raise ValueError
            except ValueError:
                self.send_error(416, 'Invalid byte range')
                return None
            file = path.open('rb'); file.seek(start)
            self.remaining = end-start+1
            self.send_response(206)
            self.send_header('Content-Type', self.guess_type(str(path)))
            self.send_header('Content-Length', str(self.remaining))
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Accept-Ranges', 'bytes')
            self.end_headers()
            return file
        return super().send_head()

    def copyfile(self, source, outputfile):
        if self.remaining is None:
            return super().copyfile(source, outputfile)
        while self.remaining:
            chunk = source.read(min(65536, self.remaining))
            if not chunk: break
            outputfile.write(chunk); self.remaining -= len(chunk)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parents[1] / 'project'
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(MediaHandler, directory=str(directory)))
    print(f'Project preview: http://127.0.0.1:{args.port}', flush=True)
    server.serve_forever()
