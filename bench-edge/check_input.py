"""Offline check of the first screen request. No model or network is used."""

import argparse
import asyncio
import hashlib
import io
import json
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
import replay
import sustained

FIRST_REQUEST = {
    "dense": "5c8c3b478c8baeda4066eb861112182337208233deb6fdf1ed65d8efcc025fc5",
    "breath-correct": "e4eaa8f2ca454f826d11c3b1c2be17a4aef109ef73a5e11f6cb51d8b59ead06b",
}


class Captured(Exception):
    pass


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["pr", "new"])
    parser.add_argument(
        "case", choices=["dense", "breath-correct"], default="dense", nargs="?"
    )
    args = parser.parse_args()
    assert ("speech_in_steps" in replay.config.Settings.model_fields) == (
        args.arm == "new"
    )
    capture = []

    async def capture_request(client, request, *args, **kwargs):
        body = json.loads(request.content)
        assert isinstance(body["messages"][-1]["content"], list)
        capture.append(hashlib.sha256(request.content).hexdigest())
        raise Captured("offline fixture check")

    async def no_network(*args, **kwargs):
        raise RuntimeError("Network disabled for input validation")

    with (
        redirect_stdout(io.StringIO()),
        patch.object(httpx.AsyncClient, "send", capture_request),
        patch.object(httpx.AsyncHTTPTransport, "handle_async_request", no_network),
    ):
        try:
            if args.case == "dense":
                await asyncio.wait_for(replay.run("dense", args.arm), timeout=3)
            else:
                await asyncio.wait_for(
                    sustained.run("breath-correct", args.arm, 3, 60, True), timeout=3
                )
        except (Captured, TimeoutError):
            pass
    assert capture and len(set(capture)) == 1, capture
    matched = capture[0] == FIRST_REQUEST[args.case]
    print(args.arm, args.case, "MATCH" if matched else "DIFFERS", capture[0])
    if not matched:
        print(
            "First request differs from the recorded run. Check the checkout, font, Pillow and HTTP client versions."
        )


if __name__ == "__main__":
    asyncio.run(main())
