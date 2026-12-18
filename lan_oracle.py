"""Serve the FaceID web app on a dedicated private IPv4 address alongside the local kiosk."""
import argparse
import os
import secrets
import time
from ipaddress import ip_address, ip_interface
from pathlib import Path

from flask import abort, redirect, request, session

from run_oracle import legacy_settings


def protect_lan(app, interface, tls=False, camera_https=False, https_client=None):
    network = interface.network
    host = f"{interface.ip}:{5443 if tls else 5001}"
    origin = ("https://" if tls else "http://") + host
    app.config.update(SESSION_COOKIE_NAME="faceid_tls" if tls else "faceid_lan", SESSION_COOKIE_SECURE=tls,
                      SESSION_COOKIE_SAMESITE="Strict",
                      PERMANENT_SESSION_LIFETIME=8 * 3600)

    @app.before_request
    def require_login():
        client_ip = ip_address(request.remote_addr)
        if request.host != host or (client_ip not in network and not (tls and client_ip == https_client)):
            abort(403)
        if request.method not in ("GET", "HEAD") and request.headers.get("Origin") != origin:
            abort(403)
        if camera_https and not tls and request.path == "/admin":
            return redirect(f"https://{interface.ip}:5443/admin")
        if camera_https and not tls and request.endpoint == "api_capture":
            abort(403)
        if request.endpoint == "login":
            if request.values.get("next", "/report") not in ("/", "/report", "/admin"):
                abort(400)
            return
        if request.endpoint == "static" or session.get("admin"):
            return
        if request.path in ("/", "/report", "/admin"):
            return redirect("/login?next=" + request.path)
        abort(401)

    @app.after_request
    def private_response(response):
        # Windows may register .js as text/plain. Browsers correctly reject that with nosniff.
        if request.endpoint == "static" and request.path.endswith(".js") and response.status_code in (200, 206):
            response.mimetype = "text/javascript"
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response


def main():
    from waitress import serve

    parser = argparse.ArgumentParser()
    parser.add_argument("legacy", type=Path)
    parser.add_argument("address", help="LAN IPv4 with prefix length")
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--camera-https", action="store_true")
    parser.add_argument("--https-client", type=ip_address)
    args = parser.parse_args()
    interface = ip_interface(args.address)
    if interface.version != 4 or not interface.network.is_private or interface.ip.is_loopback:
        raise ValueError("Expected a private LAN address")
    os.environ.update(legacy_settings(args.legacy.resolve()), SECRET_KEY=secrets.token_urlsafe(48))
    import config
    from app import app, db

    if config.ADMIN_PASSWORD in ("", "admin", "doi-mat-khau"):
        raise ValueError("Configure an admin password first")
    protect_lan(app, interface, args.tls, args.camera_https, args.https_client)
    for attempt in range(60):
        try:
            db.init()
            break
        except Exception:
            if attempt == 59:
                raise
            time.sleep(5)
    with app.test_client() as client:
        url = f"https://{interface.ip}:5443" if args.tls else f"http://{interface.ip}:5001"
        opts = dict(base_url=url, environ_overrides={"REMOTE_ADDR": str(interface.ip)})
        assert client.get("/api/recent", **opts).status_code == 401
        assert client.post("/login", data=dict(username=config.ADMIN_USER, password=config.ADMIN_PASSWORD),
                           headers={"Origin": url}, **opts).status_code == 302
        for route in ("/", "/report", "/api/report"):
            assert client.get(route, **opts).status_code == 200
    print("Login and report OK", flush=True)
    for attempt in range(60):
        try:
            if args.tls:
                from cheroot.ssl.builtin import BuiltinSSLAdapter
                from cheroot.wsgi import Server
                from lan_certificate import certificate

                server = Server((str(interface.ip), 5443), app, numthreads=16)
                server.ssl_adapter = BuiltinSSLAdapter(*certificate(interface.ip))
                server.start()
                return
            serve(app, host=str(interface.ip), port=5001, threads=16, max_request_body_size=16777216)
            break
        except OSError as e:
            if e.errno != 10049 or attempt == 59:
                raise
            time.sleep(5)


if __name__ == "__main__":
    main()
