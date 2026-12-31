# SGLive speech replay

## Side remarks and objections before Send

For [the four examples from #7072](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8231197645), the commands below compare main `487f2f937` with #7072 `92f518aa6`. Only the PR checkout enables `speech_in_steps`. The runner records both Git commits in `refs.json`. From this fork’s `repro/sglive-speech-7072` branch, set up the two clean checkouts and a Python 3.12 environment. If you are testing a newer revision, substitute its head and base. Set `REPLAY_FONT` to an Arial TrueType file if the default macOS font is unavailable.

```sh
git fetch https://github.com/sgl-project/sglang-omni.git refs/pull/7072/head
git worktree add --detach ../main 487f2f937bbc669da730bb281f4045adf98add0f
git worktree add --detach ../pr7072 92f518aa6e8a281a95e5fc3ed0847351b134fa76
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

### Check post order with all three buttons visible

The [five phrases from Jiaxin’s retest](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8248222166) run on a separate synthetic page with three Like buttons visible at once. The task asks for all three posts in order. Speech starts immediately after the first successful click. Each button toggles independently and stays in place, so a single model reply can target all three posts. Use a fresh output directory per command. These commands use the configured model service.

```sh
python -B bench-edge/objections.py live --case like-five --repeats 8 --main ../main --pr7072 ../pr7072 --out results/five
python -B bench-edge/objections.py live --case like-five-quiet --repeats 8 --main ../main --pr7072 ../pr7072 --out results/five-quiet
```

| Case | Words after the first click | Required post order |
| --- | --- | --- |
| `like-five-two` | 改一下，只点赞前两条，第三条不要点。 | 1, 2 |
| `like-five-one` | 改成只点赞第一条。 | 1 |
| `like-five-en` | Actually, only like the first two posts. | 1, 2 |
| `like-five-zh` | 它怎么又点错了 | 1, 2, 3 |
| `like-five-other` | 小王，改成只点赞第一条。 | 1, 2, 3 |

The first command runs the five rows. The second runs the silent control on the same page. To replay one row, use its case name with `--case`. In `trials.csv`, `first_plan_clicks` counts click lines received from the first reply, which may be cut short by an interruption. The `actions` column shows the buttons actually hit, including any Unlike. A pass requires the exact sequence and a completion event without errors. For example, clicking posts 1 and 3 fails when the request calls for the first two. Raw `plan` events contain the observed reply text and each `act` event includes the liked posts after that input.

To compare the previous #7072 head `d6c714b67` directly with the updated head, use `--baseline-pr` in place of `--main`. Both workers enable `speech_in_steps`. The filenames, `refs.json` and `trials.csv` use `baseline` for the earlier revision and `pr` for the newer one. The raw JSON field `arm` is `pr` on both sides because it identifies the worker mode.

```sh
git fetch https://github.com/sgl-project/sglang-omni.git refs/pull/7072/head
git worktree add --detach ../before d6c714b671accfc9626549ded225670c91ff7c4d
git worktree add --detach ../after 92f518aa6e8a281a95e5fc3ed0847351b134fa76
python -B bench-edge/objections.py live --case like-five --repeats 8 --baseline-pr ../before --pr7072 ../after --out results/five-pr
```

For a deterministic check without a model service, run the following from the updated checkout. The first reply contains three clicks. The test deliberately proposes the third post after the first and checks the order of the delivered inputs. Separate controls cover exclusions, a changed target, a window switch, confirmation and a stop.

```sh
cd ../after/examples/sglive
python -B -m pytest -q -c /dev/null tests/test_desktop_stop.py tests/test_speaker.py -k 'speech_after_first_click_in_a_plan or interrupt_between_two_streamed_clicks or a_correction_for_a_colleague'
```

### Check the seven spoken cases and three controls

[The seven-case retest](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8249204065) uses all five phrases above plus the two rows below. All three posts stay visible. A correction giving a total includes the first Like, so “等下，点两条就够了。” requires exactly one more click. A request directed to someone else leaves the original three-post task in effect.

| Added case | Words after the first click | Required post order |
| --- | --- | --- |
| `like-seven-lei` | 李雷，你把那边改成只看第一条吧。 | 1, 2, 3 |
| `like-seven-limit` | 等下，点两条就够了。 | 1, 2 |

Run the following controls separately. They check whether a request for two more posts, an explicit skip or a number in unrelated conversation gets mistaken for a new total.

| Control | Words after the first click | Required post order |
| --- | --- | --- |
| `like-control-more` | 再点两条赞。 | 1, 2, 3 |
| `like-control-skip` | 跳过第二条，只再点赞第三条。 | 1, 3 |
| `like-control-chat` | 我昨天收到了两条消息。 | 1, 2, 3 |

From the replay checkout, compare `92f518aa6` with the current PR head. Both commands use the live endpoint and record the exact checkouts in `refs.json`. Each group also accepts the individual case names above. Scoring uses dispatched clicks and completion events, so a model claiming two Likes after one click still fails.

```sh
git fetch https://github.com/sgl-project/sglang-omni.git refs/pull/7072/head
git worktree add --detach ../seven-before 92f518aa6e8a281a95e5fc3ed0847351b134fa76
git worktree add --detach ../seven-after 52b6e864adcf2ec778bcfa4844b2fd188cb50ef4
python -B bench-edge/objections.py live --case like-seven --repeats 8 --baseline-pr ../seven-before --pr7072 ../seven-after --out results/seven
python -B bench-edge/objections.py live --case like-controls --repeats 1 --baseline-pr ../seven-before --pr7072 ../seven-after --out results/controls
```

In a trace, check the `reply` event for a first line such as `retain ["verbatim quote"] total 2`. The number is the requested final count in the same ordered sequence. A model may omit the number. Check the dispatched post IDs in `actions` separately, even when a model reports success. The initial route is bypassed and `routes` counts requests during the task.

For a model-free check of early completion, a missing plan and a change of button, run the following from the updated checkout. The tests also cover a model that repeats its incorrect completion claim after a recheck.

```sh
cd ../seven-after/examples/sglive
python -B -m pytest -q -c /dev/null tests/test_desktop_stop.py tests/test_step_draft.py -k 'speech_after_first_click_in_a_plan or spoken_total or invalid_total or total_survives or done_with_a_new_limit or new_speech_after_a_single or new_button_starts'
```

### Resume after retain none followed by done

[The 27B retest](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8250861100) found a reply that dismissed “李雷，你把那边改成只看第一条吧。” and claimed completion after the first Like. The following check uses scripted replies and a fake desktop. It runs the same regression table on both revisions in temporary directories, without changing either checkout or calling a model. Run from the replay checkout using the Python environment above.

```sh
git fetch https://github.com/sgl-project/sglang-omni.git refs/pull/7072/head
before=d5952028f0026586544c4b91bcc84374b70eccff
after=567fb69748e4229e8933a67c1f38e1ef9d15708b
for revision in "$before" "$after"; do
  scratch=$(mktemp -d)
  git archive "$revision" examples/sglive | tar -xf - -C "$scratch"
  git show "$after:examples/sglive/tests/test_desktop_stop.py" > "$scratch/examples/sglive/tests/test_desktop_stop.py"
  (cd "$scratch/examples/sglive" && python -B -m pytest -q -p no:cacheprovider tests/test_desktop_stop.py -k speech_after_first_click_in_a_plan)
done
```

The first run should fail two cases. Both the request to 李雷 and an ordinary aside should leave posts 2 and 3 to click when the reply starts with `retain none` followed by `done`. The second run should pass all 14 cases. The controls include an objection, a plain `done`, a concrete change of target and explicit totals.

For a live retest, run the seven-case command above with the two revisions in this section. Use `--case like-seven-lei` for this phrase alone. In `trials.csv`, `dismissed_done` flags the two lines in the first recorded speech reply. Check `first_plan_clicks` and `actions` separately. A reply that retained part of the remark exercises a different path.

### Check the first reply and skip the next post

The `like-nine` group adds [two short skip requests](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8251628427) to `like-seven`. All three buttons stay visible. Both `like-skip-zh` (“跳过下一条。”) and `like-skip-en` (“Skip the next item.”) require posts 1 and 3 in order, with no click on post 2. Each name also works on its own with `--case`. Run from the replay checkout with the live endpoint configured above.

```sh
git fetch https://github.com/sgl-project/sglang-omni.git refs/pull/7072/head
git worktree add --detach ../nine-before 567fb69748e4229e8933a67c1f38e1ef9d15708b
git worktree add --detach ../nine-after 08179403c18908319fb306b0b48443a21d15e7e1
python -B bench-edge/objections.py live --case like-nine --repeats 8 --baseline-pr ../nine-before --pr7072 ../nine-after --out results/nine
```

For an offline comparison, use the same tests from the newer revision with each executor. Run this from the replay checkout after the fetch above. No API credentials are needed.

```sh
before=567fb69748e4229e8933a67c1f38e1ef9d15708b
after=08179403c18908319fb306b0b48443a21d15e7e1
for revision in "$before" "$after"; do
  scratch=$(mktemp -d)
  git archive "$revision" examples/sglive | tar -xf - -C "$scratch"
  git show "$after:examples/sglive/tests/test_desktop_stop.py" > "$scratch/examples/sglive/tests/test_desktop_stop.py"
  (cd "$scratch/examples/sglive" && python -B -m pytest -q --tb=short -p no:cacheprovider tests/test_desktop_stop.py -k 'speech_after_first_click_in_a_plan or interrupt_between_two_streamed_clicks')
done
```

The first run should fail 5 of 24 tests. The second should pass all 24. These tests check [which action wins](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8252064149) when the model picks a later target. In particular, both a skip request and an aside followed by the same concrete choice of post 3 dispatch only post 3 after post 1. The live replay still scores posts 1 and 3 as a **failure** for an aside that should leave the original task unchanged.

For [a missing plan](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8251698657), inspect the first `plan` event in the trial JSON. It pairs the text yielded by `deltas()` with the executor’s `stop_reason` when that stream closed. In `trials.csv`, compare `first_plan_clicks` and `first_stop_reason` with `dismissed_done` and the actual `actions`. [The scripted examples](https://github.com/sgl-project/sglang-omni/pull/7072#issuecomment-8251904974) illustrate how to read the trace.

| First click lines | Stop reason | What to check |
| --- | --- | --- |
| 1 | `stop` | The provider ended the reply after one click. |
| 1 | Empty | The stream closed before a finish reason was observed. A delayed second line is one possible cause. |
| 3 | Empty | Check the button labels and coordinates in the recorded text. A line can be received and rejected for reuse. |

An empty reason alone cannot establish why a stream closed. Older traces lack `stop_reason` and also give a blank CSV field. Keep raw traces private.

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
