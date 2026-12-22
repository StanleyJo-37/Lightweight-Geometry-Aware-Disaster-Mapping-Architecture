from app.config import SenderConfig, StoreAndForwardConfig
from app.main import build_sender
from app.sender.direct import DirectSender
from app.sender.stored import StoredSender
from app.sender.uplink import Uplink
from app.utils.logging import MissionLogger


async def make(tmp_path, store_and_forward: bool):
    cfg = SenderConfig(
        store_and_forward=StoreAndForwardConfig(
            enabled=store_and_forward, queue_dir=tmp_path / "queue"
        )
    )
    uplink = Uplink("http://gs/uplink")
    log = MissionLogger(tmp_path / "m.jsonl").open()
    sender = build_sender(cfg, "m1", uplink, log)
    return sender, uplink, log


async def test_flag_off_builds_the_direct_sender_and_touches_no_disk(tmp_path):
    sender, uplink, log = await make(tmp_path, store_and_forward=False)
    assert isinstance(sender, DirectSender)
    assert not (tmp_path / "queue").exists()
    log.close()
    await uplink.aclose()


async def test_flag_on_builds_the_stored_sender_with_a_queue_on_disk(tmp_path):
    sender, uplink, log = await make(tmp_path, store_and_forward=True)
    assert isinstance(sender, StoredSender)
    assert (tmp_path / "queue" / "queue.db").exists()
    sender._queue.close()
    log.close()
    await uplink.aclose()
