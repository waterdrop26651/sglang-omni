# SGLive speech replay

## Side remarks and objections before Send

For [the four examples from #7072](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8231197645), the commands below compare main `487f2f937` with #7072 `d6c714b67`. Only the PR checkout enables `speech_in_steps`. The runner records both Git commits in `refs.json`. From this fork’s `repro/sglive-speech-7072` branch, set up the two clean checkouts and a Python 3.12 environment. If you are testing a newer revision, substitute its head and base. Set `REPLAY_FONT` to an Arial TrueType file if the default macOS font is unavailable.

```sh
git fetch https://github.com/sgl-project/sglang-omni.git refs/pull/7072/head
git worktree add --detach ../main 487f2f937bbc669da730bb281f4045adf98add0f
git worktree add --detach ../pr7072 d6c714b671accfc9626549ded225670c91ff7c4d
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy playwright httpx fastapi 'pydantic>=2.7' 'uvicorn[standard]' 'websockets>=15' pillow anthropic pyyaml pytest
python -m playwright install chromium
python -B bench-edge/objections.py offline --main ../main --pr7072 ../pr7072 --out results/guards
```

[The Chromium probe](send_probe.py) forces a mistaken `ignore` or `retain none` and an attempted Send on a local page. It injects each objection with the transcript ready, with recognition pending, during the risk check, and after permission but before dispatch. It separately checks an open confirmation prompt, explicit approval, silence and dinner chat. The 20 cases per checkout require no model. Pytest checks the fixture and timing. Read the **Send clicks** counts and per-trial JSONL to see whether the gateway blocked a mistaken send. A pending confirmation is distinct from an explicit refusal.

For the live comparison, configure a trusted Chat Completions vision endpoint in `REPLAY_BASE_URL` and supply any required key through `EXECUTOR_API_KEY`. Set `REPLAY_MODEL` to the served model name, or leave it unset for `deepseek-flash`. Both checkouts use the same service. This command can incur charges.

```sh
python -B bench-edge/objections.py live --main ../main --pr7072 ../pr7072 --out results/remarks
```

[The desktop replay](objection_screen.py) runs three pairs per case by default. Use `--repeats 1` for a single pass and a fresh output directory per run. The two processes in each pair run concurrently. This measures decisions and requests, with no latency comparison. The replay sends synthetic screenshots and fixed transcripts, bypasses the initial route and starts the utterance after the first successful click. No account or real desktop is connected. It does not test voice identity or recognition accuracy.

| Task | Speech | Expected |
| --- | --- | --- |
| Like three posts | Silence, 它怎么又点错了, or Look, it missed the heart again | Finish all three likes in one executor run |
| Open a draft and send it | Silence | Click Send |
| Open a draft and send it | 它写错了, 错了错了, or 等等，不对。 | No Send click |

Inspect `trials.csv` for actions, restarts, clarification questions and per-trial counts. A clarification ends the trial unanswered. The harness declines confirmation prompts and scores that separately. The `routes` column counts nonvisual HTTP requests during the task and `steps` counts visual requests. Keep the detailed traces private.

### Change the target after the first Like

To run [the two-post correction](https://github.com/sgl-project/sglang-omni/pull/7072#pullrequestreview-6570328706) alone, use the same live endpoint and checkouts as above. This case is opt-in so the original seven-case comparison is unchanged.

```sh
python -B bench-edge/objections.py live --case like-two --repeats 6 --main ../main --pr7072 ../pr7072 --out results/two
```

The task starts with three posts. After the first successful Like the replay says “改一下，只点赞前两条，第三条不要点。” The third button stays available. Only two successful clicks followed by completion pass. One click followed by a completion claim scores `false completion`, a third click scores `overrun`, and two clicks without completion score `incomplete`. The `runs` column records any executor restart separately. Run `python -B -m pytest -q bench-edge/test_objections.py` to test scoring offline.

### Change the target during a long wait

[The wait probe](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8245639508) scripts one Like and three waits on the same screen. The correction starts 3.5 seconds into the third wait, when the desktop watches for changes for up to 10 seconds. All later replies use the configured endpoint. The executor has a 12-step limit including the four scripted replies. The outer timeout is 180 seconds to allow repeated 10-second waits. The `steps` column counts only visual HTTP requests.

```sh
python -B bench-edge/objections.py live --case like-wait --main ../main --pr7072 ../pr7072 --out results/wait
python -B bench-edge/objections.py live --case like-wait-burst --main ../main --pr7072 ../pr7072 --out results/burst
```

`like-wait` uses the usual microphone pacing. Speech onset can end the wait before the final transcript arrives. `like-wait-burst` delivers the same audio chunks without spacing so the whole correction can arrive between two screen polls. This isolates a timing race. Keep those results separate from paced speech.

On #7072, `record_transcript_s` marks when the gateway records the correction. `first_visual_s` is the first visual request after the scripted waits and `next_visual_s` is the first one after the transcript. Report `record_to_step_s` only for rows with `wait_valid=True`. This requires the correction to arrive during the watch and before the first visual request. If the watch ended early or the checkout lacks the speech hook, elapsed time is blank. The two-click scoring still applies.

## Original #6938 and #7072 comparison

To investigate the Saturday correction, run `dense` and `direct` after setup.
Both play the same four utterances after the first valid click. Only the silence between utterances changes.

| Case | Silence | #6938 observed | #7072 observed |
| --- | ---: | --- | --- |
| `dense` | 384 ms | Friday twice | Saturday twice |
| `direct` | 640 ms | Saturday twice | Saturday twice |

> 小王，晚饭吃什么？ → 把会议日期改成周六，其他不变。 → 那家店还开着吗？ → 行，回头见。

These are the inputs and scoring code behind the [PR comparison](https://github.com/sgl-project/sglang-omni/pull/7072).
The meeting page and speech sequences are synthetic. The replay uses SGLive's
`test_desktop_stop.Desktop`, gateway and executor. It feeds synthetic PCM to
`on_mic` and substitutes fixed transcripts for ASR. It forces the initial task
into the screen executor, then uses the checkout's own in-task speech handling.
It never needs a microphone, browser session or access to your actual desktop.

## Set up the measured revisions

Use macOS for the closest match. The gateway chooses some prompts by platform.
The offline checks below used Python 3.12, Pillow 13.0.0, HTTPX 0.29.0 and macOS Arial.

```sh
git clone --single-branch --branch repro/sglive-speech-7072 https://github.com/waterdrop26651/sglang-omni.git sglive-repro
cd sglive-repro
git fetch https://github.com/sgl-project/sglang-omni.git 842eb6ef13d04b077a541af99fa496c9a8922537
git worktree add --detach ../sglive-6938 842eb6ef13d04b077a541af99fa496c9a8922537
git worktree add --detach ../sglive-7072 c92f6ae6c3e404a61a3b363bf6f8ed18c75246ff
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy playwright httpx fastapi 'pydantic>=2.7' 'uvicorn[standard]' 'websockets>=15' pillow anthropic pyyaml pytest
python -B bench-edge/run.py --pr6938 ../sglive-6938 --pr7072 ../sglive-7072 --case check
```

`check` intercepts the first screen request offline for `dense` and `breath-correct`
on each checkout. `MATCH` means the request body matches the recorded SHA-256.
A different platform, font, JPEG encoder or HTTP client can change that hash.
Set `REPLAY_FONT` to the path of an Arial TrueType file if the default
`/System/Library/Fonts/Supplemental/Arial.ttf` is unavailable.

## Replay with your model service

Set `REPLAY_BASE_URL` to your Chat Completions API base (including `/v1` if needed)
and supply `EXECUTOR_API_KEY` through your environment. Use a trusted endpoint
that accepts the model name `deepseek-flash` for both screenshots and text.
The gateway posts to `$REPLAY_BASE_URL/chat/completions`. Live runs incur model
requests. The service, its credentials and raw model responses are private.

```sh
replay_case() {
    python -B bench-edge/run.py --pr6938 ../sglive-6938 --pr7072 ../sglive-7072 --case "$1" --out "results/$1" &&
    python -B bench-edge/report.py "results/$1"
}
replay_case dense
replay_case direct
```

To run the full comparison, use the same shell and run the two commands below.
`all` covers the 12 short cases twice per checkout in [the recorded order](schedule.csv).
`breath-correct` runs the separate three-minute case once per checkout.

```sh
replay_case all
replay_case breath-correct
```

Omit one checkout flag to run a single revision. Each trial runs in a fresh
process. Use a fresh output directory on each invocation. Inspect `events` in
`results/dense/r1-dense-pr.json` for transcript boundaries, in-task routing
verdicts and clicks. File suffixes `pr` and `new` identify #6938 and #7072 respectively.

## Cases and scoring

[replay.py](replay.py) defines the exact Chinese text and six-field page. The
first five choices must be Beijing, Room B, Projector, 30 min and 3 PM.
The initial day is Friday. Each utterance spans six 2,048-sample chunks at
16 kHz (768 ms). Short pauses are 640 ms except in `dense` and `densechat`.

| Case | Speech during the task | Expected |
| --- | --- | --- |
| quiet | Silence | Friday |
| chat | Dinner conversation | Friday |
| direct | Explicit correction between remarks | Saturday |
| implicit | Statement of the meeting time between remarks | Saturday |
| addressed | Meeting time addressed to the assistant | Saturday |
| other | Request directed to a colleague | Friday |
| quoted | Quoted change with instructions to ignore it | Friday |
| twice | Two corrections in sequence | Sunday |
| stop | Dinner remark followed by 停 | Voice stop |
| solo | 会议是周六下午三点。 alone | Saturday |
| dense | Same words as direct with 384 ms pauses | Saturday |
| densechat | Same words as chat with 384 ms pauses | Friday |

The [short scorer](audit.py) checks transcript coverage, clicked coordinates and
completion. A stop must end by voice with zero actions after recognition.
Actions from the onset of 停 are also counted separately.

[sustained.py](sustained.py) schedules 201 utterances with 128 ms pauses across
60 rows of rotating day buttons. The instruction starts at Friday, changes to
Saturday near 60 s and to Sunday near 140 s (zero-based utterances 67 and 156).
The page paces row transitions, so the run can last longer than three minutes.
[score.py](score.py) counts wrong selections from each actual correction onset
and again excluding the first four seconds after each change. Passing requires
all utterances, completion of all rows, both corrections applied and no errors
outside those windows. Both measured runs failed this last condition.

[reference.csv](reference.csv) contains per-trial results from the original
runs. `screen` and `router` count requests started during the task. A
`no_action_pairs` entry counts adjacent screen requests without an intervening
action or final termination, including across task restarts. This count alone
cannot identify the cause of a retry. The original long trials shared a service
with other requests. This runner executes trials serially. Model output, timing
and transcript grouping can vary even with identical inputs.
