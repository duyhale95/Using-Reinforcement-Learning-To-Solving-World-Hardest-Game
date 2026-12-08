import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def headless_cpu_session(tmp_path_factory):
    previous_threads = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as env:
        env.setenv("SDL_VIDEODRIVER", "dummy")
        env.setenv("SDL_AUDIODRIVER", "dummy")
        env.setenv("MPLCONFIGDIR", str(tmp_path_factory.mktemp("matplotlib")))
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(previous_threads)
