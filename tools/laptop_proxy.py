#!/usr/bin/env python3
"""Tiny HTTPS (CONNECT) proxy on the laptop, so the robot can reach Gemini through it.

Use when the robot has no internet but the laptop does:
    Mac:    python3 laptop_proxy.py                       # keep running
    Mac:    ssh -R 8888:127.0.0.1:8888 ubuntu@<robot-ip>  # robot's localhost:8888 -> this proxy
    Robot (in that ssh session):
            export HTTPS_PROXY=http://127.0.0.1:8888
            curl -m 10 -sI https://generativelanguage.googleapis.com | head -1   # should print HTTP/...
            ros2 run project llm --voice
Standard library only. Listens on 127.0.0.1 so nothing else on the Wi-Fi can use it.
"""
import socket
import sys
import threading

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8888


def pipe(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def handle(client):
    try:
        head = b''
        while b'\r\n\r\n' not in head:
            data = client.recv(4096)
            if not data:
                client.close()
                return
            head += data
        method, target, _ = head.split(b'\r\n', 1)[0].decode().split(' ', 2)
        if method != 'CONNECT':
            client.sendall(b'HTTP/1.1 405 Only CONNECT (https) is supported\r\n\r\n')
            client.close()
            return
        host, port = target.rsplit(':', 1)
        remote = socket.create_connection((host, int(port)), timeout=15)
        remote.settimeout(None)
        client.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
        print(f'[proxy] -> {host}:{port}', flush=True)
        threading.Thread(target=pipe, args=(remote, client), daemon=True).start()
        pipe(client, remote)
    except Exception as e:
        print(f'[proxy] error: {e}', flush=True)
        try:
            client.sendall(b'HTTP/1.1 502 Bad Gateway\r\n\r\n')
        except OSError:
            pass
        client.close()


def main():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(('127.0.0.1', PORT))
    srv.listen(50)
    print(f'[proxy] listening on 127.0.0.1:{PORT} (Ctrl+C to stop)', flush=True)
    try:
        while True:
            client, _ = srv.accept()
            threading.Thread(target=handle, args=(client,), daemon=True).start()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
