"""Local read-only camera preview using the existing Windows installation."""
import os
import secrets
import subprocess
import sys
from pathlib import Path

from run_oracle import legacy_settings


def serve(service):
    from flask import abort, request

    if service == 'web':
        import app as module

        @module.app.after_request
        def banner(response):
            if request.path == '/' and response.status_code == 200:
                response.set_data(response.get_data().replace(
                    b'</body>', b'<div style="position:fixed;top:0;left:30%;background:#922;color:white;'
                    b'z-index:99999;padding:6px">CH&#7840;Y TH&#7916; - KH&#212;NG GHI '
                    b'CH&#7844;M C&#212;NG</div></body>'))
            return response
    else:
        import recognizer as module
        module.face.Recognizer._log = lambda *args: None

    @module.app.before_request
    def read_only():
        if request.method not in ('GET', 'HEAD'):
            abort(405)

    module.main()


if __name__ == '__main__':
    if len(sys.argv) == 3:
        serve(sys.argv[2])
    else:
        os.environ.update(legacy_settings(Path(sys.argv[1]).resolve()))
        os.environ['SECRET_KEY'] = secrets.token_urlsafe(48)
        children = []
        try:
            for service in ('web', 'camera'):
                children.append(subprocess.Popen([sys.executable, __file__, sys.argv[1], service]))
            while all(child.poll() is None for child in children):
                try:
                    children[0].wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                child.wait()
