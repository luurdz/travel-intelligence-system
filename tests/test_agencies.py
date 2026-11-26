from pathlib import Path

import pytest
from fakeredis import FakeAsyncRedis
from pydantic import ValidationError

from travel_intelligence.agencies.models import AgencyProfile, list_agency_dirs, load_agency_profile
from travel_intelligence.agencies.registry import issue_api_key, resolve_api_key, save_agency

DATA_DIR = Path(__file__).parent.parent / "data" / "agencies"


def make_profile(agency_id: str = "rumbo-sur") -> AgencyProfile:
    return AgencyProfile(agency_id=agency_id, name="Rumbo Sur Viajes", deposit_rate=0.3, cash_discount_rate=0.05, high_season_surcharge=0.25)


def test_every_agency_folder_has_a_valid_profile():
    dirs = list_agency_dirs(DATA_DIR)
    assert [d.name for d in dirs] == ["andes-travel", "rumbo-sur"]
    for agency_dir in dirs:
        profile = load_agency_profile(agency_dir)
        assert profile.agency_id == agency_dir.name
        assert profile.namespace == agency_dir.name


@pytest.mark.parametrize("field, value", [("agency_id", "Rumbo Sur"), ("deposit_rate", 1.5), ("cash_discount_rate", -0.1)])
def test_profile_rejects_invalid_values(field, value):
    data = make_profile().model_dump() | {field: value}
    with pytest.raises(ValidationError):
        AgencyProfile(**data)


async def test_api_key_resolves_to_its_agency_and_only_hash_is_stored():
    redis = FakeAsyncRedis(decode_responses=True)
    await save_agency(redis, make_profile())
    api_key = await issue_api_key(redis, "rumbo-sur")

    agency = await resolve_api_key(redis, api_key)

    assert agency == make_profile()
    stored = [await redis.get(k) for k in await redis.keys("tis:apikey:*")]
    assert stored == ["rumbo-sur"]
    assert api_key not in str(await redis.hgetall("tis:agency:rumbo-sur"))


async def test_new_api_key_invalidates_the_previous_one():
    redis = FakeAsyncRedis(decode_responses=True)
    await save_agency(redis, make_profile())
    old_key = await issue_api_key(redis, "rumbo-sur")
    new_key = await issue_api_key(redis, "rumbo-sur")

    assert await resolve_api_key(redis, old_key) is None
    assert (await resolve_api_key(redis, new_key)).agency_id == "rumbo-sur"


async def test_unknown_api_key_is_rejected():
    redis = FakeAsyncRedis(decode_responses=True)
    assert await resolve_api_key(redis, "tis_invented") is None


async def test_api_key_needs_a_registered_agency():
    redis = FakeAsyncRedis(decode_responses=True)
    with pytest.raises(ValueError):
        await issue_api_key(redis, "andes-travel")
