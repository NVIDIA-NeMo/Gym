#!/bin/sh
# Rootless k3s in a default OpenSandbox box (no privileged flag, no added capabilities, no host mounts). Run as box
# root from a session that keeps background processes. Returns 0 once k3s is Ready, else prints diagnostics and fails.
# k3s keeps running in its own user, mount, network and cgroup namespaces. Run commands there with enter.sh.
# Args: $1 k3s binary, $2 k3s airgap image tarball, $3 pyroute2 tarball, $4 helm binary, $5 task image bundle tar,
# $6 CNI plugins tarball (ptp, host-local, portmap, loopback).
set -u
S=/tmp/sre
install -m 0755 "$1" /usr/local/bin/k3s && ln -sf k3s /usr/local/bin/kubectl && install -m 0755 "$4" /usr/local/bin/helm \
  || { echo KIT_INSTALL_FAILED; exit 1; }
mkdir -p /var/lib/rancher/k3s/agent/images $S/pyroute2 $S/registry /opt/cni/bin && cp "$2" /var/lib/rancher/k3s/agent/images/ \
  && tar xzf "$3" -C $S/pyroute2 && tar xf "$5" -C $S/registry && tar xzf "$6" -C /opt/cni/bin || { echo KIT_STAGE_FAILED; exit 1; }
rm -f $S/mapped $S/k3s.state
setsid unshare --user --mount --net --cgroup sh -c "while [ ! -e $S/mapped ]; do sleep 0.2; done; exec sh $S/kit/inner.sh" \
  > $S/inner.log 2>&1 < /dev/null &
pid=$!
me=$(readlink /proc/self/ns/user)
for i in $(seq 1 50); do [ "$(readlink /proc/$pid/ns/user 2>/dev/null)" != "$me" ] && break; sleep 0.1; done
# One id short of the full range: runc, containerd and kubelet read exactly '0 0 4294967295' as the initial user
# namespace and skip their user-namespace handling. Box root may write any map (it holds CAP_SETUID/SETGID).
echo '0 0 4294967294' > /proc/$pid/uid_map && echo '0 0 4294967294' > /proc/$pid/gid_map || { echo KIT_MAP_FAILED; exit 1; }
echo $pid > $S/inner.pid
touch $S/mapped
deadline=$(( $(date +%s) + ${K3S_WAIT_S:-600} ))
while :; do
  st=$(cat $S/k3s.state 2>/dev/null || true)
  case "$st" in READY) echo K3S_READY; exit 0 ;; FAILED*) echo "K3S_$st"; tail -60 $S/inner.log; exit 2 ;; esac
  kill -0 $pid 2>/dev/null || { echo K3S_INNER_EXITED; tail -60 $S/inner.log; exit 2; }
  [ "$(date +%s)" -lt $deadline ] || { echo K3S_TIMEOUT; tail -60 $S/inner.log; exit 2; }
  sleep 2
done
