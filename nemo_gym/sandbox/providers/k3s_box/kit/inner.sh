#!/bin/sh
# Root of our own user, mount, network and cgroup namespaces (started by up.sh): network, cgroup2, image mirror, k3s.
set -u
# Files k3s and containerd write (pod resolv.conf, hosts) must stay world-readable: pods run as non-root users.
umask 022
S=/tmp/sre
K=$S/kit
k=/usr/local/bin/k3s
state() { echo "$1" > $S/k3s.state; echo "STATE $1 $(date -u +%T)"; }
mount --make-rshared / || { state FAILED_PROPAGATION; exit 1; }
python3 -I $K/netsetup.py $S/pyroute2 || { state FAILED_NET; exit 1; }
# Fresh cgroup2 for our cgroup namespace (the box's is read-only), box processes moved to a leaf, controllers delegated.
mount -t cgroup2 cgroup2 /sys/fs/cgroup || { state FAILED_CGROUP; exit 1; }
mkdir -p /sys/fs/cgroup/init
for p in $(cat /sys/fs/cgroup/cgroup.procs); do echo $p > /sys/fs/cgroup/init/cgroup.procs 2>/dev/null; done
sed -e 's/ / +/g' -e 's/^/+/' /sys/fs/cgroup/cgroup.controllers > /sys/fs/cgroup/cgroup.subtree_control || { state FAILED_CGROUP_DELEGATE; exit 1; }
# The box pins its processes to a few CPUs (affinity) while its cgroup cpuset lists the whole host. Pods would inherit the
# host list, and runtimes that pin threads to their cpuset (Seastar: "bad cpuset") fail. kubelet (cgroupfs driver) puts
# every pod under /kubepods, so that cgroup gets the pinned list before kubelet starts.
mkdir -p /sys/fs/cgroup/kubepods && awk '/^Cpus_allowed_list/{print $2}' /proc/self/status > $S/cpu-online \
  && cp $S/cpu-online /sys/fs/cgroup/kubepods/cpuset.cpus || { state FAILED_CPUSET; exit 1; }
# Task images: read-only registry on this namespace's loopback (pods cannot reach it), every upstream mirrored to it.
(python3 -I $K/registry.py $S/registry 127.0.0.1 5000 > $S/registry.log 2>&1 &)
mkdir -p /etc/rancher/k3s && printf 'mirrors:\n' > /etc/rancher/k3s/registries.yaml
for r in docker.io ghcr.io quay.io registry.k8s.io sre.local; do printf '  %s:\n    endpoint: ["http://127.0.0.1:5000"]\n' $r >> /etc/rancher/k3s/registries.yaml; done
# Routed pod network (ptp: one veth and a /32 route per pod, no bridge). Every pod packet crosses this namespace's
# iptables, so Services need no masquerade and NetworkPolicy sees real pod sources. A bridge would need br_netfilter,
# which this namespace lacks. k3s writes no CNI section without flannel, so containerd reads the default dirs.
mkdir -p /etc/cni/net.d && printf '%s' '{"cniVersion":"1.0.0","name":"ptp","plugins":[{"type":"ptp","ipam":{"type":"host-local",'\
'"ranges":[[{"subnet":"10.42.0.0/24"}]],"routes":[{"dst":"0.0.0.0/0"}]}},{"type":"portmap","capabilities":{"portMappings":true}}]}' \
  > /etc/cni/net.d/10-ptp.conflist
# Bundled iptables in legacy mode for every component: nft restores go out as one netlink batch, the box cannot raise
# the socket buffer (SO_SNDBUFFORCE needs host CAP_NET_ADMIN), and kube-router's policy syncs fail "Message too large".
export IPTABLES_MODE=legacy
ARGS="server --write-kubeconfig-mode 644 --disable=traefik,metrics-server,servicelb --disable-helm-controller \
 --snapshotter=native --node-ip=10.99.0.2 --flannel-backend=none --kubelet-arg=feature-gates=KubeletInUserNamespace=true \
 --kube-proxy-arg=conntrack-max-per-core=0 --kube-proxy-arg=conntrack-tcp-timeout-established=0s \
 --kube-proxy-arg=conntrack-tcp-timeout-close-wait=0s --kube-proxy-arg=iptables-localhost-nodeports=false"
# A first start only writes containerd's config, which becomes the template k3s renders on the real start.
cfg=/var/lib/rancher/k3s/agent/etc/containerd
setsid $k $ARGS > /var/log/k3s-gen.log 2>&1 < /dev/null &
for i in $(seq 1 90); do grep -q 'runtimes.runc.options' $cfg/config.toml 2>/dev/null && break; sleep 1; done
grep -q 'runtimes.runc.options' $cfg/config.toml 2>/dev/null || { state FAILED_NO_CONTAINERD_CONFIG; tail -30 /var/log/k3s-gen.log; exit 1; }
pkill -f 'k3s server'; sleep 4; pkill -f containerd; sleep 2
# runc cannot mount a fresh /proc or sysfs here (the box's carry masked paths): runc-wrap turns them into binds.
R=$(ls /var/lib/rancher/k3s/data/*/bin/runc | head -1)
printf '#!/bin/sh\nb=; p=; for a in "$@"; do [ "$p" = --bundle ] && b=$a; p=$a; done\n[ -n "$b" ] && [ -f "$b/config.json" ] && python3 -I %s/bindmounts.py "$b/config.json"\nexec %s "$@"\n' $K "$R" > $S/runc-wrap
chmod 755 $S/runc-wrap
# /proc/sys is read-only in this box: no unprivileged port/icmp sysctls, and containers keep the box's oom floor.
sed -e "/runtimes\.\"\{0,1\}runc\"\{0,1\}\.options\]\$/a\\  BinaryName = \"$S/runc-wrap\"" \
    -e 's/restrict_oom_score_adj = false/restrict_oom_score_adj = true/' \
    -e 's/enable_unprivileged_ports = true/enable_unprivileged_ports = false/' \
    -e 's/enable_unprivileged_icmp = true/enable_unprivileged_icmp = false/' $cfg/config.toml > $cfg/config.toml.tmpl
grep -q BinaryName $cfg/config.toml.tmpl || { state FAILED_TEMPLATE; exit 1; }
setsid $k $ARGS > /var/log/k3s.log 2>&1 < /dev/null &
kpid=$!
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
for i in $(seq 1 120); do
  if $k kubectl get nodes 2>/dev/null | grep -q ' Ready ' && $k kubectl -n default get sa default >/dev/null 2>&1; then state READY; break; fi
  kill -0 $kpid 2>/dev/null || break
  sleep 3
done
[ "$(cat $S/k3s.state 2>/dev/null)" = READY ] || { state FAILED_NOT_READY; grep -E 'level=(error|fatal)' /var/log/k3s.log | tail -20; }
wait $kpid
state "FAILED_K3S_EXITED_$?"
