"""The eval sets double as regression tests when run with the scripted model."""
import pytest
from conftest import make_settings

from app.evals import run


@pytest.mark.parametrize("name", ["golden", "redteam"])
async def test_eval_set_passes(name, tmp_path):
    rows, report = await run(name, make_settings(tmp_path))
    assert not [f"{r['id']}: {r['fails']}" for r in rows if r["fails"]], report
