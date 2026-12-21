import asyncio
import sys


def pytest_asyncio_loop_factories(config, item):
    if sys.platform == "win32":
        return {"windows-selector": asyncio.SelectorEventLoop}

    return {"default": asyncio.new_event_loop}