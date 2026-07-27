# magnitui

A terminal TensorBoard for training metrics. Reads TensorBoard event files and
plots scalar curves in your terminal — no browser, no port forwarding.

Built for the case where the runs are on a headless box and you're on the other
end of an SSH session, and the only question you actually have is *"is
`eval/mean_reward` still climbing?"*

```
┌ rollout/ep_rew_mean · smoothing 0.6 ─────────────────────────────────────────────────────┐
│34.896│                                               ⢀                                ⢠  │
│      │    ⢀⡄  ⢀⠖⠲⡀ ⢀⡄⢠⠤⡄⣄⡄⡀⡴⡜⠉⠑⢄⠦⡀⣠⠋⢣⢀⠴⣀⢰⢣⣀⠔⢄⣄⠾⣠⡜⠢⠢⢆⣠⡜⡴⡠⠲⡰⢄⡠⣀⡠⠤⠲⡀⣄⣀⠦⣀⡀⢠⣀⡠⡆⡰⠢⡰⡰⡄⣄⡰⡰⠢⠒⢄⠜⠎⢇⠜│
│      │⠹⡀  ⡜⠘⠤⡰⠎  ⠈⠉⠁⠈⠃ ⠈ ⠈⠈      ⠈   ⠁ ⠈⠃    ⠈ ⠁     ⠁   ⠁      ⠙    ⠈⠁  ⢱⠃  ⠁⠈ ⠁        │
│24.133│ ⢣ ⡰⠁                                                                              │
│      │ ⠈⡞                                                                                │
│13.370│     ⢠⣄⡴⠲⠤⠲⠴⢦⠔⠦⠒⠖⢦⠲⣴⠲⠶⠲⠑⠛⠶⠦⠤⠓⠓⠛⠓⠔⠑⠾⠚⠔⠞⠚⠓⠚⠞⠙⠂                                       │
│      │   ⣀⠞⠃                                   ⢀                ⢀                        │
│      │   ⡇ ⡠⠴⡠⡄⣄⣀⢆⡰⠤⣀⡜⠒⠤⠔⢄⠤⠚⠤⠔⠑⠢⠢⠤⡰⠤⠚⢄ ⡖⠢⠊⠒⢆⠦⠤⠤⠊⠒⠢⠒⠒⢆⢠⢆⠷⡀⡜⠜⠒⠒⡄⢀⡠⠎⠞⢆⠎⠒⠢⡠⡠⡜⠒⠊⠒⠤⠤⠲⡰⠤⠔⠲⡠⠛⠤⡜⠣⡰│
│2.606 │ ⢀⡜⣀⠴⠁  ⠈                       ⠙              ⠁⠈ ⠈    ⠈⠁                ⠁         │
│-8.157│⠊                                                                                  │
│      └───────────────────────────────────────────────────────────────────────────────────│
│    16k                      2.51M           5.01M           7.51M                  10.01M│
└──────────────────────────────────────────────────────────────────────────────────────────┘
┌ 3 runs · 19461 points ───────────────────────────────────────────────────────────────────┐
│Run                                             Smoothed    Value      Step      Relative │
│ ● freeplay_warm_1                              31.644      33.120     10.01M    5.16h    │
│▸● freeplay_rs_1                                13.570      13.560     5.21M     2.23h    │
│ ● freeplay_wide_1                              6.919       7.450      10.01M    4.28h    │
└──────────────────────────────────────────────────────────────────────────────────────────┘
q quit  ↑↓ select  spc hide  o solo  s smooth  t tag  / filter  +- zoom  r reset
```

## Usage

```sh
magnitui --logdir runs/                        # plot a sensible default tag
magnitui --logdir runs/ --tag eval/mean_reward # pick the tag
magnitui --logdir runs/ --filter '^fp_'        # only runs matching a regex
magnitui --logdir runs/ --once                 # print a table and exit
magnitui --logdir runs/ --list-tags            # what's in here?
magnitui --logdir runs/ --snapshot 100x30      # one frame to stdout, for screenshots
```

Each directory containing `*.tfevents.*` files is one run, named by its path
relative to `--logdir` — the same convention TensorBoard uses. A run with
several event files (restarts) has all of them read, in order.

The log directory is re-scanned every `--interval` seconds (default 2). Only
bytes appended since the last poll are parsed, so tailing a large run is cheap.

### Keys

| Key | |
|---|---|
| `q` | quit |
| `↑` `↓` / `k` `j` | select a run |
| `space` | hide/show the selected run |
| `o` | solo the selected run (press again to restore) |
| `a` | show all runs |
| `s` | cycle smoothing — off, 0.3, 0.6, 0.9, 0.99 |
| `t` / `T` | next / previous tag |
| `/` | filter runs by regex |
| `+` `-` | zoom the step axis |
| `r` | reset zoom |

Smoothing is TensorBoard's debiased EMA, so a curve here matches the same curve
there at the same slider setting. It defaults to 0.6.

## Reading event files

Event files are TFRecord streams of protobuf `Event` messages, framed as:

```
u64 length (LE) | u32 masked-CRC32C(length) | length payload bytes | u32 masked-CRC32C(payload)
```

Both CRCs are skipped. This is a read-only viewer, so verifying every checksum
on every poll buys nothing.

The part worth knowing: a scalar lives in `Summary.Value` as **either**
`simple_value` (a float) **or** `tensor` (a `TensorProto`), and which one you get
depends entirely on the writer.

- Stable-Baselines3 and `torch.utils.tensorboard.SummaryWriter` default to
  `new_style=False` and emit **`simple_value`**.
- `tf.summary.scalar` and TensorBoard's own writers emit **`tensor`**, with the
  value in `tensor_content` or the repeated `float_val`.

Handling only one of the two is the most common reason a homemade event-file
reader draws an empty chart. magnitui reads both, plus the `float_val` /
`double_val` fallbacks.

A file whose framing is lost is dropped with a note in the status line rather
than taking the process down, and a partially-written trailing record is left
alone until the writer finishes it.

## Build

```sh
cargo build --release
cargo test
```

No `protoc` required — the handful of protobuf fields this needs are decoded by
hand, so there's no build-time dependency on the TensorFlow protos.

## Not in scope

Scalars only: no histograms, images, embeddings, graphs, or profiler data.
magnitui never writes to an event file.
