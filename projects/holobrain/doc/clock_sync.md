# Robot/client clock synchronization

Active robot control checks ROS feedback and control-ownership source timestamps against the inference client's ROS clock. Keep the robot's wired NTP server as the single time reference; do not mix independent time servers or run multiple time-synchronization daemons on the inference computer.

## Configure `systemd-timesyncd`

Run the single-parameter network helper (which writes `~/.config/holobrain/network.env`, updates `~/fastdds_inference_profile.xml`, `/etc/systemd/timesyncd.conf.d/robot-ntp.conf`, and `~/.ssh/config`, then restarts `systemd-timesyncd`):

```sh
./projects/holobrain/scripts/set_hc_tj_robot_ip.sh 192.168.8.7
```

Equivalent manual drop-in at `/etc/systemd/timesyncd.conf.d/robot-ntp.conf`:

```ini
[Time]
NTP=
NTP=192.168.8.7
FallbackNTP=
PollIntervalMinSec=16
PollIntervalMaxSec=32
ConnectionRetrySec=5
```

Replace `192.168.8.7` with the actual robot wired IPv4 if different. Stop the inference client and disable robot output before restarting time synchronization or stepping the clock.

## Startup & Manual Clock Check

`start_hc_tj_ros_local.sh` verifies `/etc/systemd/timesyncd.conf.d/robot-ntp.conf` alignment (unless `HC_TJ_SKIP_TIMESYNCD_CHECK=1`) and runs the read-only NTP checker twice: once before loading the model and again immediately before launching `hc_tj_async_client.py`.

Robot IP resolution order (highest to lowest):
1. CLI `--robot-ip` (or `--server` on `hc_tj_clock_check.py`)
2. `HC_TJ_ROBOT_IP` environment variable
3. `HC_TJ_NTP_SERVER` legacy environment variable
4. `HC_TJ_ROBOT_IP` in `~/.config/holobrain/network.env` (override path via `HC_TJ_NETWORK_ENV`)
5. Default `192.168.8.7`

The checker requires at least **3 consecutive valid samples spanning ≥ 2 seconds**, with `|offset| ≤ 10 ms` and `RTT ≤ 20 ms`, failing closed after `--timeout` (default and maximum `30 s`). It never modifies system time or authorizes motion.

Manual verification:

```sh
python projects/holobrain/scripts/hc_tj_clock_check.py --server 192.168.8.7
timedatectl timesync-status
```

## Runtime Safety Enforcement

Startup qualification does not replace runtime checks (`[motion-diag]` logs `feedback_timing` and `ownership_timing`):
- **Joint feedback**: requires local receive age `≤ state_timeout_s` (`0.6 s` default) and, when `--enable-control` is active, ROS source timestamp age within `[-50 ms, state_timeout_s]`.
- **Ownership**: `RobotControlGate` accepts `/status/control/ownership` only when source timestamp age is within `[-50 ms, 500 ms]`. After an `AUTO` grant in DAgger control mode, an ownership timing violation triggers the same pause lock as feedback timing faults.
- **Recovery**: ordinary heartbeats cannot reopen a timing pause. In DAgger mode, after joint feedback progresses cleanly (intervals `≤ 0.1 s`) for **1.0 second**, the operator must switch to `MANUAL` and then issue a new `AUTO` grant (`epoch` increment) to replan from fresh observations. Without DAgger, timing faults latch until restart.

Launching `hc_tj_async_client.py` directly skips the shell NTP preflight, while all runtime ROS timestamp checks remain active.
