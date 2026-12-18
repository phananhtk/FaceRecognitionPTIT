from ipaddress import ip_interface

from flask import Flask

from lan_oracle import protect_lan


def test_lan_access():
    web = Flask(__name__)
    web.secret_key = 'test'
    web.add_url_rule('/login', 'login', lambda: 'login', methods=['POST', 'GET'])
    web.add_url_rule('/', 'camera', lambda: 'camera')
    protect_lan(web, ip_interface('192.168.5.58/24'))
    client = web.test_client()
    url = 'http://192.168.5.58:5001'
    opts = dict(base_url=url, environ_overrides={'REMOTE_ADDR': '192.168.5.104'})
    assert client.get('/', **opts).status_code == 302
    for path in ['/video_feed', '/api/recent', '/api/report', '/logs/test.jpg']:
        assert client.get(path, **opts).status_code == 401
    assert client.post('/login', headers={'Origin': 'http://example.com'}, **opts).status_code == 403
    assert client.get('/login', **opts).status_code == 200
    with client.session_transaction(**opts) as sess:
        sess['admin'] = True
    assert client.get('/', **opts).status_code == 200
    opts['environ_overrides']['REMOTE_ADDR'] = '192.168.6.104'
    assert client.get('/', headers={'X-Forwarded-For': '192.168.5.104'}, **opts).status_code == 403


def test_windows_javascript_mime(tmp_path, monkeypatch):
    import mimetypes

    (tmp_path / 'app.js').write_text('const x = 1;')
    web = Flask(__name__, static_folder=str(tmp_path), static_url_path='/static')
    protect_lan(web, ip_interface('192.168.5.58/24'))
    mimetypes.init()
    monkeypatch.setitem(mimetypes.types_map, '.js', 'text/plain')
    client = web.test_client()
    opts = dict(base_url='http://192.168.5.58:5001', environ_overrides={'REMOTE_ADDR': '192.168.5.104'})
    response = client.get('/static/app.js', **opts)
    assert response.mimetype == 'text/javascript'
    assert response.headers['X-Content-Type-Options'] == 'nosniff'
    assert client.get('/static/missing.js', **opts).status_code == 404


def test_redirect_to_client_camera_https():
    web = Flask(__name__)
    protect_lan(web, ip_interface('192.168.5.58/24'), camera_https=True)
    client = web.test_client()
    r = client.get('/admin', base_url='http://192.168.5.58:5001', environ_overrides={'REMOTE_ADDR': '192.168.5.104'})
    assert r.location == 'https://192.168.5.58:5443/admin'


def test_vpn_https_only():
    from ipaddress import ip_address

    for tls, url in [(True, 'https://192.168.5.58:5443'), (False, 'http://192.168.5.58:5001')]:
        web = Flask(__name__)
        protect_lan(web, ip_interface('192.168.5.58/24'), tls=tls, https_client=ip_address('192.168.10.6'))
        client = web.test_client()
        for ip, status in [('192.168.10.6', 401 if tls else 403), ('192.168.10.7', 403)]:
            assert client.get('/api/recent', base_url=url, environ_overrides={'REMOTE_ADDR': ip}).status_code == status
