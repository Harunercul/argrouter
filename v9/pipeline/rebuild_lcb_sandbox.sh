#!/bin/bash
# Rebuild the LCB grading sandbox (macOS cleans /private/tmp). Runs model code with no network, no reads under
# /Users, /Volumes or the Claude scratchpad, and writes only to tmp/ and out/.
set -e
W=/private/tmp/lcbgrade
mkdir -p $W/tmp $W/home $W/out
cd ~/Desktop/thriftllm-lab
cp bench/v4/lcb_grade_v4.py route_data/v4src/data/livecodebench.jsonl route_data/v4src/data/livecodebench_tests.jsonl.gz $W/
cat > $W/profile.sb <<'EOF'
(version 1)
(allow default)
(deny network*)
(deny file-read* (subpath "/Users") (subpath "/Volumes") (subpath "/private/tmp/claude-502"))
(deny file-write*)
(allow file-write* (subpath "/private/tmp/lcbgrade/tmp") (subpath "/private/tmp/lcbgrade/out") (literal "/dev/null") (literal "/dev/dtracehelper"))
EOF
cat > $W/sb.sh <<'EOF'
#!/bin/bash
# run python inside the sandbox: no network, no reads under /Users, writes only to tmp/ and out/
W=/private/tmp/lcbgrade
cd "$W" && exec sandbox-exec -f "$W/profile.sb" env -i HOME="$W/home" TMPDIR="$W/tmp" PATH=/usr/bin:/bin /opt/homebrew/bin/python3 -I "$@"
EOF
chmod +x $W/sb.sh
cd $W
echo "net: $(./sb.sh -c "import urllib.request;urllib.request.urlopen('https://example.com',timeout=5)" 2>&1 | tail -1 | cut -c1-80)"
echo "read home: $(./sb.sh -c "open('/Users/harun.ercul/Desktop/thriftllm-lab/.env').read()" 2>&1 | tail -1 | cut -c1-80)"
echo "write outside: $(./sb.sh -c "open('/private/tmp/lcbgrade/x','w')" 2>&1 | tail -1 | cut -c1-80)"
echo "tmp: $(./sb.sh -c "import tempfile;f=tempfile.NamedTemporaryFile();print('tmp ok')" 2>&1 | tail -1)"
